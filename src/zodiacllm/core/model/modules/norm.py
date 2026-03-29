import torch
from torch import nn


class RMSNorm(torch.nn.Module):
    # Root Mean Square Normalization
    def __init__(self, dim: int, eps: float = 1e-8):
        """
        数学形式:
            y = w * (x / sqrt(mean(x^2, dim=-1, keepdim=True) + eps))

        参数说明:
        - `dim`:
          最后一维的特征维度大小（hidden size）。
          可学习参数 `weight` 的形状为 `(dim,)`，按最后一维做逐元素缩放。
        - `eps`:
          数值稳定项，防止分母接近 0 时出现除零或数值爆炸。

        备注:
        - RMSNorm 与 LayerNorm 的关键区别是: 这里只按均方根进行缩放，不减去均值（不做 centering）。
        """
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        """
        对输入张量 `x` 的最后一维执行 RMS 归一化，并施加可学习缩放。

        输入:
        - `x`: 形状为 `(..., dim)`，其中最后一维必须与初始化时的 `dim` 一致。
               前面的任意批次维/序列维会被保留。
        输出:
        - 与 `x` 形状相同: `(..., dim)`。
        """
        # Step 1: 计算 RMS（eps 保留在根号内，保持原实现逻辑）
        x_fp32 = x.float()
        mean_square = x.pow(2).mean(-1, keepdim=True)
        rms = torch.sqrt(mean_square + self.eps)

        # Step 2: 归一化
        normalized = x_fp32 / rms
        normalized = normalized.type_as(x)

        # Step 3: 线性缩放
        output = self.weight * normalized
        return output
