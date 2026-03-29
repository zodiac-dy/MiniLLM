import math

import torch
import torch.nn.functional as F
from torch import nn

from ..LMConfig import LMConfig
from .ffn import FeedForward


class MoEGate(nn.Module):
    def __init__(self, config: LMConfig):
        """
        功能: __init__ 函数。
        输入数据形状:
        - `config`: 形状见类型注解或调用约定。
        输出数据形状:
        - 返回值: 形状见返回类型注解或调用约定。
        """
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts

        self.scoring_func = config.scoring_func
        self.alpha = config.aux_loss_alpha
        self.seq_aux = config.seq_aux

        self.norm_topk_prob = config.norm_topk_prob
        self.gating_dim = config.dim
        self.weight = nn.Parameter(torch.empty((self.n_routed_experts, self.gating_dim)))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """
        功能: reset_parameters 函数。
        输入数据形状:
        - 无。
        输出数据形状:
        - 返回值: 形状见返回类型注解或调用约定。
        """
        import torch.nn.init as init
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, hidden_states):
        # hidden_states形状: [batch_size, seq_len, hidden_dim]
        """
        功能: forward 函数。
        输入数据形状:
        - `hidden_states`: 形状见类型注解或调用约定。
        输出数据形状:
        - 返回值: 形状见返回类型注解或调用约定。
        """
        bsz, seq_len, h = hidden_states.shape
        
        # 【步骤1】形状变换：合并batch和序列维度用于并行处理单个token
        hidden_states = hidden_states.view(-1, h)  # new_shape: [batch_size*seq_len, hidden_dim]
        
        # 【步骤2】计算专家分数
        logits = F.linear(hidden_states, self.weight, None)  # [bs*seq_len, n_experts]
        
        # 【步骤3】应用评分函数
        if self.scoring_func == 'softmax':
            scores = logits.softmax(dim=-1)  # 使用softmax得到每个token的专家分布
        
        # 【步骤4】Top-k专家选择
        topk_weight, topk_idx = torch.topk(
            scores, 
            k=self.top_k,       # 每个token选择k个专家
            dim=-1,             # 专家维度
            sorted=False        # 不需要排序，提高效率
        )  # 形状均为[bs*seq_len, top_k]
    
        # 【步骤5】可选Top-k归一化（确保权重和为1）
        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20  # 防止除以零
            topk_weight = topk_weight / denominator
            
        # 【步骤6】辅助损失计算（训练时且需要平衡损失时）
        if self.training and self.alpha > 0.0:
            scores_for_aux = scores  # 原始分数用于辅助损失计算
            aux_topk = self.top_k
            
            # 转换topk_index到对应的形状
            topk_idx_for_aux_loss = topk_idx.view(bsz, -1)  # [bs, seq_len*topk]
    
            if self.seq_aux:
                """
                序列级辅助损失（缓解序列不同位置专家分布差异过大问题）
                计算流程：
                1. 将分数重塑为 [batch, seq_len, n_experts]
                2. 统计每个batch中专家被选择的比例(CE)
                3. 计算(平均分数*选择比例)的总和
                """
                # [batch_size, seq_len, n_experts]
                scores_for_seq_aux = scores_for_aux.view(bsz, seq_len, -1)
                
                ce = torch.zeros(
                    bsz, 
                    self.n_routed_experts, 
                    device=hidden_states.device
                )
                # 使用scatter_add统计每个batch的专家选择计数
                ce.scatter_add_(
                    dim=1,
                    index=topk_idx_for_aux_loss,
                    src=torch.ones(bsz, seq_len * aux_topk, device=hidden_states.device)
                ).div_(seq_len * aux_topk / self.n_routed_experts)  # 归一化
                
                # 计算辅助损失: 平均分数矩阵和选择比例的逐元素乘法
                aux_loss = (ce * scores_for_seq_aux.mean(dim=1)).sum(dim=1).mean() * self.alpha
            else:
                """
                Token级辅助损失（标准负载平衡机制）:
                计算流程：
                1. 统计所有token中的专家选择分布
                2. 约束专家选择分布与分数分布之间的差异
                """
                mask_ce = F.one_hot(
                    topk_idx_for_aux_loss.view(-1), 
                    num_classes=self.n_routed_experts
                )  # [bs*seq_len*topk, n_experts]
                
                ce = mask_ce.float().mean(0)      # 专家选择频率 [n_experts]
                Pi = scores_for_aux.mean(0)       # 平均专家分数 [n_experts]
                fi = ce * self.n_routed_experts   # 标准化频率
                aux_loss = (Pi * fi).sum() * self.alpha  # 目标使分数分布与选择频率一致
        else:
            # 推理模式或无辅助损失时
            aux_loss = 0
            
        # 返回结果：专家索引，门控权重，辅助损失
        return topk_idx, topk_weight, aux_loss



class MOEFeedForward(nn.Module):
    def __init__(self, config: LMConfig):
        """
        功能: __init__ 函数。
        输入数据形状:
        - `config`: 形状见类型注解或调用约定。
        输出数据形状:
        - 返回值: 形状见返回类型注解或调用约定。
        """
        super().__init__()
        self.config = config
        self.experts = nn.ModuleList([
            FeedForward(config)
            for _ in range(config.n_routed_experts)
        ])
        self.gate = MoEGate(config)
        if config.n_shared_experts is not None:
            self.shared_experts = FeedForward(config)

    def forward(self, x):
        """
        功能: forward 函数。
        输入数据形状:
        - `x`: 形状见类型注解或调用约定。
        输出数据形状:
        - 返回值: 形状见返回类型注解或调用约定。
        """
        identity = x
        orig_shape = x.shape
        bsz, seq_len, _ = x.shape
        # 使用门控机制选择专家
        topk_idx, topk_weight, aux_loss = self.gate(x)
        x = x.view(-1, x.shape[-1])
        flat_topk_idx = topk_idx.view(-1)
        if self.training:
            # 训练模式下，重复输入数据
            x = x.repeat_interleave(self.config.num_experts_per_tok, dim=0)
            y = torch.empty_like(x, dtype=torch.float16)
            for i, expert in enumerate(self.experts):
                y[flat_topk_idx == i] = expert(x[flat_topk_idx == i]).to(y.dtype)  # 确保类型一致
            y = (y.view(*topk_weight.shape, -1) * topk_weight.unsqueeze(-1)).sum(dim=1)
            y = y.view(*orig_shape)
        else:
            # 推理模式下，只选择最优专家
            y = self.moe_infer(x, flat_topk_idx, topk_weight.view(-1, 1)).view(*orig_shape)
        if self.config.n_shared_experts is not None:
            y = y + self.shared_experts(identity)
        self.aux_loss = aux_loss
        return y

    @torch.no_grad()
    def moe_infer(self, x, flat_expert_indices, flat_expert_weights):
        """
        功能: moe_infer 函数。
        输入数据形状:
        - `x`: 形状见类型注解或调用约定。
        - `flat_expert_indices`: 形状见类型注解或调用约定。
        - `flat_expert_weights`: 形状见类型注解或调用约定。
        输出数据形状:
        - 返回值: 形状见返回类型注解或调用约定。
        """
        expert_cache = torch.zeros_like(x)
        idxs = flat_expert_indices.argsort()
        tokens_per_expert = flat_expert_indices.bincount().cpu().numpy().cumsum(0)
        token_idxs = idxs // self.config.num_experts_per_tok
        # 例如当tokens_per_expert=[6, 15, 20, 26, 33, 38, 46, 52]
        # 当token_idxs=[3, 7, 19, 21, 24, 25,  4,  5,  6, 10, 11, 12...]
        # 意味着当token_idxs[:6] -> [3,  7, 19, 21, 24, 25,  4]位置的token都由专家0处理，token_idxs[6:15]位置的token都由专家1处理......
        for i, end_idx in enumerate(tokens_per_expert):
            start_idx = 0 if i == 0 else tokens_per_expert[i - 1]
            if start_idx == end_idx:
                continue
            expert = self.experts[i]
            exp_token_idx = token_idxs[start_idx:end_idx]
            expert_tokens = x[exp_token_idx]
            expert_out = expert(expert_tokens).to(expert_cache.dtype)
            expert_out.mul_(flat_expert_weights[idxs[start_idx:end_idx]])
            # 使用 scatter_add_ 进行 sum 操作
            expert_cache.scatter_add_(0, exp_token_idx.view(-1, 1).repeat(1, x.shape[-1]), expert_out)

        return expert_cache
