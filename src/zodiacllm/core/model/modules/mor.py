import torch
import torch.nn.functional as F
from torch import nn

from ..LMConfig import LMConfig


class MoDRouter(nn.Module):
    """
    MoD (Mixture of Depths) Router per recursion step.
    Each step independently decides which tokens pass through (mask in {0,1}).
    Supports expert_choice (top-k per step) and sigmoid_threshold routing.
    """

    def __init__(self, config: LMConfig, nr_steps: int):
        """
        功能: __init__ 函数。
        输入数据形状:
        - `config`: 形状见类型注解或调用约定。
        - `nr_steps`: 形状见类型注解或调用约定。
        输出数据形状:
        - 返回值: 形状见返回类型注解或调用约定。
        """
        super().__init__()
        self.hidden = config.dim
        self.nr_steps = nr_steps
        self.routing = config.mor_routing
        self.cap_ratio = config.mor_cap_ratio
        self.tau = config.mor_tau
        self.temperature = config.mor_temperature
        self.aux_loss_alpha = config.mor_aux_loss_alpha

        # lightweight gate net
        self.proj = nn.Linear(self.hidden, 1)
        self.step_embed = nn.Embedding(num_embeddings=nr_steps, embedding_dim=1)

    def _capacity_for_step(self, step: int, total_tokens: int) -> int:
        """
        功能: _capacity_for_step 函数。
        输入数据形状:
        - `step`: 形状见类型注解或调用约定。
        - `total_tokens`: 形状见类型注解或调用约定。
        输出数据形状:
        - 返回值: 形状见返回类型注解或调用约定。
        """
        if self.cap_ratio is not None and step < len(self.cap_ratio):
            return max(1, int(round(total_tokens * float(self.cap_ratio[step]))))
        # default geometric decay: [1.0, 2/3, 1/3, ...]
        ratios = [max(1.0/(i+1), 0.1) for i in range(self.nr_steps)]
        r = ratios[step] if step < len(ratios) else 0.1
        return max(1, int(round(total_tokens * r)))

    def forward(self, x: torch.Tensor, step: int):
        """
        功能: forward 函数。
        输入数据形状:
        - `x`: 形状见类型注解或调用约定。
        - `step`: 形状见类型注解或调用约定。
        输出数据形状:
        - 返回值: 形状见返回类型注解或调用约定。
        """
        B, S, H = x.shape
        scores = self.proj(x).squeeze(-1)  # [B,S]
        scores = scores + self.step_embed.weight[step].view(1, 1)
        if self.temperature != 1.0:
            scores = scores / self.temperature

        aux_loss = x.new_zeros(())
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
            # balance loss
            if self.aux_loss_alpha > 0 and self.training:
                target = torch.tensor(k/total_tokens, dtype=x.dtype, device=x.device)
                used = m.mean()
                aux_loss = self.aux_loss_alpha * (used - target).pow(2)
            return g, m, aux_loss
        else:  # sigmoid_threshold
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
            if self.aux_loss_alpha > 0 and self.training:
                target = torch.tensor(cap/total_tokens, dtype=x.dtype, device=x.device)
                used = m.mean()
                aux_loss = self.aux_loss_alpha * (used - target).pow(2)
            return g, m, aux_loss



class MoRFeedForward(nn.Module):
    """
    MoR (Mixture of Recursions) FeedForward with shared parameters and per-step routing.
    Each token can independently choose which recursion steps to pass through.
    """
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
        self.nr_steps = config.nr_steps
        
        # Shared recursion block (Middle-Cycle: same parameters for all steps)
        if config.hidden_dim is None:
            hidden_dim = 4 * config.dim
            hidden_dim = int(2 * hidden_dim / 3)
            config.hidden_dim = config.multiple_of * ((hidden_dim + config.multiple_of - 1) // config.multiple_of)
        
        self.shared_ffn = nn.ModuleDict({
            'w1': nn.Linear(config.dim, config.hidden_dim, bias=False),
            'w2': nn.Linear(config.hidden_dim, config.dim, bias=False),
            'w3': nn.Linear(config.dim, config.hidden_dim, bias=False)
        })
        self.dropout = nn.Dropout(config.dropout)
        self.router = MoDRouter(config, self.nr_steps)
        self.aux_loss = 0.0

    def _ffn_forward(self, x):
        """
        功能: _ffn_forward 函数。
        输入数据形状:
        - `x`: 形状见类型注解或调用约定。
        输出数据形状:
        - 返回值: 形状见返回类型注解或调用约定。
        """
        return self.dropout(self.shared_ffn['w2'](F.silu(self.shared_ffn['w1'](x)) * self.shared_ffn['w3'](x)))

    def forward(self, x):
        """
        功能: forward 函数。
        输入数据形状:
        - `x`: 形状见类型注解或调用约定。
        输出数据形状:
        - 返回值: 形状见返回类型注解或调用约定。
        """
        h = x
        self.aux_loss = 0.0
        
        for step in range(self.nr_steps):
            g_step, m_step, aux_step = self.router(h, step)  # m_step: [B,S,1]
            y = self._ffn_forward(h)  # shared computation
            h = h + m_step * y  # h_{step+1} = h_{step} + m_{step} * f(h_{step})
            self.aux_loss = self.aux_loss + aux_step
            
        return h
