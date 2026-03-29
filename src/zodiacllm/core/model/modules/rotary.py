from __future__ import annotations

from typing import Optional

import torch
from torch import nn


class RotaryEmbedding(nn.Module):
    """Compute and apply rotary positional embeddings to Q and K.

    Reference: RoFormer / GPT-NeoX style implementation.
    """

    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        assert dim % 2 == 0, "RoPE requires even head dimension"
        self.dim = dim # 头维度，每个head处理的维度数量
        self.base = base

        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self._seq_len_cached: int = 0
        # 加两个前导维度 (1,1) 是为了后面方便广播到 (B,H,L,D/2)
        self.register_buffer("cos_cached", torch.empty(0), persistent=False) # (1, 1, L, D/2)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False) # (1, 1, L, D/2)

    def _update_cache(self, x: torch.Tensor, seq_len: int) -> None:
        """为当前序列长度构建/更新 RoPE 的 cos/sin 缓存。

        输入:
        - `x`: 参考张量，仅用于确定 device（通常形状为 `(B, H, L, D)`）。
        - `seq_len`: 当前序列长度 `L`。

        缓存形状:
        - `cos_cached`: `(1, 1, L, D/2)`
        - `sin_cached`: `(1, 1, L, D/2)`

        说明:
        - 若缓存长度已覆盖当前 `seq_len` 且 device 一致，则直接复用缓存。
        """
        if seq_len <= self._seq_len_cached and self.cos_cached.device == x.device:
            return
        t = torch.arange(seq_len, dtype=self.inv_freq.dtype, device=x.device)
        freqs = torch.einsum("l,d->ld", t, self.inv_freq)
        self.cos_cached = freqs.cos().unsqueeze(0).unsqueeze(0)
        self.sin_cached = freqs.sin().unsqueeze(0).unsqueeze(0)
        self._seq_len_cached = seq_len

    def apply_rotary(self, x: torch.Tensor, seq_pos: Optional[torch.Tensor] = None) -> torch.Tensor:
        """对输入张量最后一维执行 RoPE 旋转。

        输入:
        - `x`: 形状 `(B, H, L, D)`，其中 `D` 必须为偶数。
          - `B`: batch size
          - `H`: head 数
          - `L`: 序列长度
          - `D`: 每个 head 的通道维（head_dim）
        - `seq_pos`: 预留参数，当前实现未使用（保持接口兼容）。

        输出:
        - `x_rot`: 形状与 `x` 完全相同 `(B, H, L, D)`。

        数学形式（按每对偶/奇通道）:
        - 令 `x_even = x[..., 0::2]`，`x_odd = x[..., 1::2]`，形状均为 `(B, H, L, D/2)`。
        - `y_even = x_even * cos - x_odd * sin`
        - `y_odd  = x_even * sin + x_odd * cos`
        - 将 `y_even/y_odd` 交错写回，得到旋转后的 `x_rot`。

        广播规则:
        - `cos/sin` 缓存形状为 `(1, 1, L, D/2)`，会在 `B` 和 `H` 维上自动广播。
        """
        B, H, L, D = x.shape
        self._update_cache(x, L)
        cos, sin = self.cos_cached, self.sin_cached

        # 拆分偶数/奇数维，分别对应二维旋转中的 x 与 y 分量
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        # 对每个位置、每个频率做旋转:
        # [x1, x2] -> [x1*cos - x2*sin, x1*sin + x2*cos]
        x_rot_even = x1 * cos - x2 * sin
        x_rot_odd = x1 * sin + x2 * cos
        # 将旋转后的偶/奇通道交错写回原始 D 维布局
        x_rot = torch.empty_like(x)
        x_rot[..., ::2] = x_rot_even
        x_rot[..., 1::2] = x_rot_odd
        return x_rot
