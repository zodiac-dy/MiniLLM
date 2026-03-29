from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

class MoEGate(nn.Module):
    def __init__(self, n_experts, k=1, routing='softmax_topk', noisy=False, group_size=None, sinkhorn_iters=0, device_groups=None, aux_loss_alpha=0.0, temperature=1.0):
        """MoE 路由器，支持多种专家选择策略。"""
        super().__init__()
        self.n_experts = n_experts
        self.k = k
        self.routing = routing
        self.noisy = noisy
        self.group_size = group_size
        self.sinkhorn_iters = sinkhorn_iters
        self.device_groups = device_groups
        self.aux_loss_alpha = aux_loss_alpha
        self.temperature = temperature
        self.gate = nn.Linear(128, n_experts)  # 假设输入维度128

    def forward(self, x):
        """输入 [B, S, H]，返回路由索引/权重、辅助损失和路由 mask。"""
        scores = self.gate(x)  # [B, S, n_experts]
        if self.temperature != 1.0:
            scores = scores / self.temperature
        if self.noisy:
            scores = scores + torch.randn_like(scores) * 0.1
        if self.routing == 'softmax_topk':
            probs = F.softmax(scores, dim=-1)
            topk_weight, topk_idx = torch.topk(probs, self.k, dim=-1)
            # Softmax Top-k: 按概率加权聚合
            mask = torch.zeros_like(probs)
            mask.scatter_(-1, topk_idx, topk_weight)
            aux_loss = self._aux_loss(probs, mask) if self.aux_loss_alpha > 0 else 0.0
            return topk_idx, topk_weight, aux_loss, probs
        elif self.routing == 'switch':
            # Switch: 只选最大分数专家
            top1_idx = scores.argmax(dim=-1, keepdim=True)
            mask = torch.zeros_like(scores)
            mask.scatter_(-1, top1_idx, 1.0)
            aux_loss = self._aux_loss(F.softmax(scores, dim=-1), mask) if self.aux_loss_alpha > 0 else 0.0
            return top1_idx, torch.ones_like(top1_idx, dtype=x.dtype), aux_loss, mask
        elif self.routing == 'sinkhorn':
            # Sinkhorn/OT: 近似全局均衡分配
            probs = F.softmax(scores, dim=-1)
            sinkhorn_out = self._sinkhorn(probs, self.sinkhorn_iters)
            topk_idx = sinkhorn_out.argmax(dim=-1, keepdim=True)
            mask = sinkhorn_out
            aux_loss = self._aux_loss(probs, mask) if self.aux_loss_alpha > 0 else 0.0
            return topk_idx, mask.gather(-1, topk_idx), aux_loss, mask
        elif self.routing == 'expert_choice':
            # Expert-Choice/Group-Limited: 先分组再选 top-k
            group_mask = self._group_mask(scores)
            scores_group = scores.masked_fill(~group_mask, float('-inf'))
            probs = F.softmax(scores_group, dim=-1)
            topk_weight, topk_idx = torch.topk(probs, self.k, dim=-1)
            mask = torch.zeros_like(probs)
            mask.scatter_(-1, topk_idx, topk_weight)
            aux_loss = self._aux_loss(probs, mask) if self.aux_loss_alpha > 0 else 0.0
            return topk_idx, topk_weight, aux_loss, mask
        else:
            raise ValueError(f'Unknown routing: {self.routing}')

    def _aux_loss(self, probs, mask):
        """均衡损失：鼓励专家使用频率更接近均匀分布。"""
        freq = mask.float().mean(dim=(0,1))  # [n_experts]
        target = torch.full_like(freq, 1.0 / self.n_experts)
        return F.mse_loss(freq, target) * self.aux_loss_alpha

    def _sinkhorn(self, probs, iters):
        """近似 Sinkhorn 归一化，获得更均衡的分配矩阵。"""
        x = probs
        for _ in range(iters):
            x = x / (x.sum(-1, keepdim=True) + 1e-6)
            x = x / (x.sum(-2, keepdim=True) + 1e-6)
        return x

    def _group_mask(self, scores):
        """按 group_size 或 device_groups 生成专家可选掩码。"""
        B, S, E = scores.shape
        mask = torch.zeros_like(scores, dtype=torch.bool)
        if self.device_groups is not None:
            # device_groups: List[List[expert_idx]]
            for group in self.device_groups:
                for idx in group:
                    mask[..., idx] = True
        elif self.group_size is not None:
            for i in range(0, E, self.group_size):
                mask[..., i:i+self.group_size] = True
        else:
            mask[..., :] = True
        return mask

class MoEModel(nn.Module):
    def __init__(self, n_experts=8, routing='softmax_topk', k=2, aux_loss_alpha=0.0, temperature=1.0, **kwargs):
        """最小可运行 MoE：共享输入，经路由后按专家输出加权聚合。"""
        super().__init__()
        self.gate = MoEGate(n_experts, k=k, routing=routing, aux_loss_alpha=aux_loss_alpha, temperature=temperature, **kwargs)
        self.experts = nn.ModuleList([nn.Linear(128, 128) for _ in range(n_experts)])

    def forward(self, x):
        """返回聚合输出、辅助损失与专家分配 mask。"""
        topk_idx, topk_weight, aux_loss, mask = self.gate(x)
        out = torch.zeros_like(x)
        for i in range(self.gate.n_experts):
            expert_out = self.experts[i](x)
            out += expert_out * mask[..., i:i+1]
        return out, aux_loss, mask


def selection_onehot(mask: torch.Tensor, routing: str, k: int) -> torch.Tensor:
    """把不同路由输出统一成 one-hot 计数格式，便于统计专家被选次数。"""
    if routing in {'switch', 'sinkhorn'}:
        top1_idx = mask.argmax(-1)
        return F.one_hot(top1_idx, num_classes=mask.size(-1)).float()
    if routing in {'softmax_topk', 'expert_choice'}:
        topk_idx = torch.topk(mask, k, dim=-1).indices
        onehot = torch.zeros_like(mask)
        onehot.scatter_(-1, topk_idx, 1.0)
        return onehot
    raise ValueError(f'Unknown routing: {routing}')
