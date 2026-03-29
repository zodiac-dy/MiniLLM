from __future__ import annotations

import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float = 1.0, dropout: float = 0.0, qlora_bits: int | None = None):
        super().__init__()
        self.base = base
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / max(1, r)
        self.dropout = nn.Dropout(dropout)
        self.qlora_bits = qlora_bits
        self._verbose = False
        self._printed = False

        in_features = base.in_features
        out_features = base.out_features
        self.A = nn.Parameter(torch.zeros(out_features, r))
        self.B = nn.Parameter(torch.zeros(r, in_features))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)

        for p in self.base.parameters():
            p.requires_grad = False

    def fake_quant(self, x: torch.Tensor) -> torch.Tensor:
        if self.qlora_bits is None:
            return x
        qbits = self.qlora_bits
        levels = 2 ** qbits - 1
        maxv = x.abs().max().clamp(min=1e-8)
        scale = maxv / (levels / 2)
        xq = torch.round(x / scale).clamp(-levels / 2, levels / 2)
        return xq * scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        x2d = x.view(-1, x.size(-1))
        lora_delta = (x2d @ self.B.t()) @ self.A.t()
        lora_delta = lora_delta.view(*x.shape[:-1], self.base.out_features)
        lora_delta = self.fake_quant(lora_delta)
        if self._verbose and not self._printed:
            print(
                f"[LoRA] base_out_features={self.base.out_features} in_features={self.base.in_features} "
                f"r={self.r} alpha={self.alpha} scaling={self.scaling:.3f} qbits={self.qlora_bits}"
            )
            with torch.no_grad():
                fnorm = lora_delta.norm().item()
            print(f"[LoRA] lora_delta shape={tuple(lora_delta.shape)} frob_norm≈{fnorm:.4f}")
            self._printed = True
        return base_out + self.dropout(lora_delta) * self.scaling