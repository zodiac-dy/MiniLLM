from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F


class Adapter(nn.Module):
    def __init__(self, d_model: int, r: int):
        super().__init__()
        self.down = nn.Linear(d_model, r)
        self.up = nn.Linear(r, d_model)

    def forward(self, x):
        return x + self.up(F.gelu(self.down(x)))