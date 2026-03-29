from typing import List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MoDRouter(nn.Module):
    """
    MoD Router per recursion step.
    - routing='expert_choice': per-step select top-k tokens by score (independent across steps) => tokens can pass steps 1 and 3 but skip 2.
    - routing='sigmoid_threshold': per-step sigmoid gate in [0,1], select tokens with gate>tau; optional capacity to enforce budget.

    Returns mask m_r in {0,1} for each step r (shape [B,S,1]) and optional aux loss for balance.
    """

    def __init__(
        self,
        hidden: int,
        nr: int,
        routing: str = 'expert_choice',
        k: Optional[int] = None,
        cap_ratio: Optional[List[float]] = None,
        tau: float = 0.5,
        temperature: float = 1.0,
        aux_loss_alpha: float = 0.0,
        use_step_embed: bool = True,
    ):
        """每个递归步的路由器，决定 token 在该步是否通过。"""
        super().__init__()
        assert routing in {'expert_choice', 'sigmoid_threshold'}
        self.hidden = hidden
        self.nr = nr
        self.routing = routing
        self.k = k
        self.cap_ratio = cap_ratio
        self.tau = tau
        self.temperature = temperature
        self.aux_loss_alpha = aux_loss_alpha
        self.use_step_embed = use_step_embed

        # lightweight gate net
        self.proj = nn.Linear(hidden, 1)
        if use_step_embed:
            self.step_embed = nn.Embedding(num_embeddings=nr, embedding_dim=1)
        else:
            self.register_parameter('step_embed', None)

    def _capacity_for_step(self, step: int, total_tokens: int) -> int:
        """计算当前 step 的容量上限（可通过 token 数量）。"""
        if self.cap_ratio is not None and step < len(self.cap_ratio):
            return max(1, int(round(total_tokens * float(self.cap_ratio[step]))))
        if self.k is not None:
            return min(self.k, total_tokens)
        # default: geometric like [1.0, 2/3, 1/3, ...] truncated
        # normalize so first step ~= total_tokens, later decrease
        ratios = [max(1.0/(i+1), 0.1) for i in range(self.nr)]
        r = ratios[step]
        return max(1, int(round(total_tokens * r)))

    def forward(self, x: torch.Tensor, step: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回连续门控 g、离散通过掩码 m，以及该步路由辅助损失。"""
        B, S, H = x.shape
        scores = self.proj(x).squeeze(-1)  # [B,S]
        if self.use_step_embed and self.step_embed is not None:
            scores = scores + self.step_embed.weight[step].view(1, 1)
        if self.temperature != 1.0:
            scores = scores / self.temperature

        aux_loss = x.new_zeros(() )
        total_tokens = B * S

        if self.routing == 'expert_choice':
            # select top-k tokens across (B*S) independently per step
            k = self._capacity_for_step(step, total_tokens)
            flat = scores.reshape(-1)  # [B*S]
            topk_vals, topk_idx = torch.topk(flat, k=k, dim=0)
            m = torch.zeros_like(flat, dtype=x.dtype)
            m[topk_idx] = 1.0
            m = m.view(B, S, 1)
            g = torch.sigmoid(scores).unsqueeze(-1)  # gate for info only
            # balance loss: encourage roughly cap ratio usage
            if self.aux_loss_alpha > 0:
                target = torch.tensor(k/total_tokens, dtype=x.dtype, device=x.device)
                used = m.mean()
                aux_loss = self.aux_loss_alpha * (used - target).pow(2)
            return g, m, aux_loss
        else:
            # sigmoid threshold + optional capacity enforcement
            g = torch.sigmoid(scores).unsqueeze(-1)  # [B,S,1]
            m = (g > self.tau).to(dtype=x.dtype)
            # capacity enforcement (keep highest gates)
            cap = self._capacity_for_step(step, total_tokens)
            if m.sum().item() > cap:
                flat_g = g.view(-1)
                topk_vals, topk_idx = torch.topk(flat_g, k=cap, dim=0)
                m = torch.zeros_like(flat_g, dtype=x.dtype)
                m[topk_idx] = 1.0
                m = m.view(B, S, 1)
            if self.aux_loss_alpha > 0:
                target = torch.tensor(cap/total_tokens, dtype=x.dtype, device=x.device)
                used = m.mean()
                aux_loss = self.aux_loss_alpha * (used - target).pow(2)
            return g, m, aux_loss


class RecursionBlock(nn.Module):
    """A tiny MLP block as f(x) for demonstration."""
    def __init__(self, hidden: int):
        """共享参数的递归变换块。"""
        super().__init__()
        self.ln = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden * 4)
        self.fc2 = nn.Linear(hidden * 4, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """标准 LN + MLP 前向。"""
        h = self.ln(x)
        h = F.gelu(self.fc1(h))
        h = self.fc2(h)
        return h


class MoRBlock(nn.Module):
    """
    Mixture of Recursions block with per-step router. Parameters of f are shared across steps (Middle-Cycle idea simplified).
    x_{r+1} = x_r + m_r * f(x_r), where m_r in {0,1} is decided independently per step, allowing tokens to visit step 1 and 3 but skip 2.
    """
    def __init__(
        self,
        hidden: int = 128,
        nr: int = 3,
        routing: str = 'expert_choice',
        k: Optional[int] = None,
        cap_ratio: Optional[List[float]] = None,
        tau: float = 0.5,
        temperature: float = 1.0,
        aux_loss_alpha: float = 0.0,
    ):
        """MoR 模块：多个递归步共享 f，并由路由器决定每步是否更新。"""
        super().__init__()
        self.hidden = hidden
        self.nr = nr
        self.f = RecursionBlock(hidden)
        self.router = MoDRouter(hidden, nr, routing=routing, k=k, cap_ratio=cap_ratio, tau=tau,
                                 temperature=temperature, aux_loss_alpha=aux_loss_alpha, use_step_embed=True)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回最终输出、所有 step 的掩码和总辅助损失。"""
        B, S, H = x.shape
        masks = []
        aux_total = x.new_zeros(())
        h = x
        for r in range(self.nr):
            g_r, m_r, aux = self.router(h, r)  # m_r: [B,S,1]
            y = self.f(h)
            h = h + m_r * y  # bypass when m_r=0
            masks.append(m_r)
            aux_total = aux_total + aux
        masks = torch.stack(masks, dim=1)  # [B, nr, S, 1]
        return h, masks, aux_total


def parse_ratio_list(s: Optional[str], nr: int) -> Optional[List[float]]:
    """把逗号分隔字符串解析为每个递归步的容量比例列表。"""
    if not s:
        return None
    parts = [p.strip() for p in s.split(',') if p.strip()]
    vals = [float(p) for p in parts]
    if len(vals) < nr:
        # pad with decreasing geometric-like values
        while len(vals) < nr:
            vals.append(max(0.1, vals[-1] * 0.66))
    return vals[:nr]
