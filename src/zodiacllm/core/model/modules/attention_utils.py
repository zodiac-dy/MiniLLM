from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    training: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute scaled dot-product attention.

    Shapes:
    - q, k, v: (B, H, L/S, D)
    - attn_mask: broadcastable to (B, H, L, S)
    - out: (B, H, L, D)
    - attn: (B, H, L, S)
    L query长度
    S key/value长度
    D 每个head的维度
    """
    _, _, _, d = q.shape
    scale = 1.0 / math.sqrt(d)
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale # 得到(B, H, L, S)
    if attn_mask is not None:
        scores = scores + attn_mask
    attn = scores.softmax(dim=-1)
    if dropout_p > 0:
        attn = F.dropout(attn, p=dropout_p, training=training)
    out = torch.matmul(attn, v)
    return out, attn
