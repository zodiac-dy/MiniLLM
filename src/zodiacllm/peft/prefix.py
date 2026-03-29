from __future__ import annotations

import torch
import torch.nn as nn


class PrefixEmbedding(nn.Module):
    def __init__(self, d_model: int, prefix_len: int):
        super().__init__()
        self.prefix = nn.Parameter(torch.zeros(1, prefix_len, d_model))
        nn.init.normal_(self.prefix, std=0.02)

    def forward(self, B: int) -> torch.Tensor:
        return self.prefix.expand(B, -1, -1)


class PrefixKV(nn.Module):
    def __init__(self, n_heads: int, d_head: int, prefix_len: int):
        super().__init__()
        self.k = nn.Parameter(torch.zeros(1, n_heads, prefix_len, d_head))
        self.v = nn.Parameter(torch.zeros(1, n_heads, prefix_len, d_head))
        nn.init.normal_(self.k, std=0.02)
        nn.init.normal_(self.v, std=0.02)

    def forward(self, B: int):
        return self.k.expand(B, -1, -1, -1), self.v.expand(B, -1, -1, -1)