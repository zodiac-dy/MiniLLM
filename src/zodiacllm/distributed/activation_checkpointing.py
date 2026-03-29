"""
激活检查点（Activation Checkpointing）最小演示：对比无/有检查点时的显存峰值与用时。
提示：需要 CUDA 才能统计显存（CPU 下仅给出用时）。脚本为简化的 Transformer-FFN 堆叠，不含注意力与嵌入，旨在放大激活开销。
"""

import time
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.utils.checkpoint as cp


class FFNBlock(nn.Module):
    def __init__(self, hid: int, ff: int, dropout: float = 0.0):
        """两层前馈网络块：Linear(hid->ff) + GELU + Dropout + Linear(ff->hid)。"""
        super().__init__()
        self.fc1 = nn.Linear(hid, ff)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(ff, hid)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播并做残差连接，输入输出形状均为 [bs, seq, hid]。"""
        h = self.fc1(x)
        h = self.act(h)
        h = self.dropout(h)
        h = self.fc2(h)
        return x + h


class StackedFFN(nn.Module):
    def __init__(self, layers: int, hid: int, ff: int, use_ckpt: bool = False):
        """堆叠多个 FFNBlock；可选对每层启用 activation checkpointing。"""
        super().__init__()
        self.blocks = nn.ModuleList([FFNBlock(hid, ff) for _ in range(layers)])
        self.use_ckpt = use_ckpt

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """按层执行前向；开启检查点时以重算换取更低激活显存。"""
        for blk in self.blocks:
            if self.use_ckpt:
                x = cp.checkpoint(blk, x)
            else:
                x = blk(x)
        return x


def run_once(model: nn.Module, x: torch.Tensor) -> Tuple[float, Optional[float]]:
    """运行一次训练步并返回 (time_ms, peak_mem_mb)。CPU 下峰值显存为 None。"""
    device = x.device
    use_cuda = device.type == 'cuda'
    if use_cuda:
        # 统计本轮迭代的峰值分配显存。
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
    t0 = time.time()

    # 最小训练步：前向 + MSE loss + 反向。
    x = x.requires_grad_(True)
    y = model(x)
    loss = (y.float() ** 2).mean()
    loss.backward()

    if use_cuda:
        torch.cuda.synchronize()
    t1 = time.time()

    peak = None
    if use_cuda:
        peak = torch.cuda.max_memory_allocated(device) / (1024**2)
    return (t1 - t0) * 1000.0, peak
