from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn

from .attention_utils import scaled_dot_product_attention
from .rotary import RotaryEmbedding


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        use_rope: bool = True,
    ):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        self.rope = RotaryEmbedding(self.head_dim) if use_rope else None

    def _shape(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        return x.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

    @staticmethod
    def _merge(x: torch.Tensor) -> torch.Tensor:
        bsz, n_heads, seq_len, head_dim = x.shape
        return x.transpose(1, 2).contiguous().view(bsz, seq_len, n_heads * head_dim)

    def forward(
        self,
        x_q: torch.Tensor,
        x_kv: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        seq_pos: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q = self._shape(self.w_q(x_q))
        k = self._shape(self.w_k(x_kv))
        v = self._shape(self.w_v(x_kv))

        if self.rope is not None:
            q = self.rope.apply_rotary(q, seq_pos)
            k = self.rope.apply_rotary(k, seq_pos if x_q is x_kv else None)

        out, attn = scaled_dot_product_attention(q, k, v, attn_mask, self.dropout, self.training)
        out = self._merge(out)
        out = self.w_o(out)
        return out, attn
