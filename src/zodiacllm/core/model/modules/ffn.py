import torch.nn.functional as F
from torch import nn

from ..LMConfig import LMConfig


class FeedForward(nn.Module):
    def __init__(self, config: LMConfig):
        """
        功能: __init__ 函数。
        输入数据形状:
        - `config`: 形状见类型注解或调用约定。
        输出数据形状:
        - 返回值: 形状见返回类型注解或调用约定。
        """
        super().__init__()
        if config.hidden_dim is None:
            hidden_dim = 4 * config.dim
            hidden_dim = int(2 * hidden_dim / 3)
            config.hidden_dim = config.multiple_of * ((hidden_dim + config.multiple_of - 1) // config.multiple_of)
        self.w1 = nn.Linear(config.dim, config.hidden_dim, bias=False)
        self.w2 = nn.Linear(config.hidden_dim, config.dim, bias=False)
        self.w3 = nn.Linear(config.dim, config.hidden_dim, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        """
        功能: forward 函数。
        输入数据形状:
        - `x`: 形状见类型注解或调用约定。
        输出数据形状:
        - 返回值: 形状见返回类型注解或调用约定。
        """
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))
