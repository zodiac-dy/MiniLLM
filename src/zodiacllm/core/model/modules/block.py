from torch import nn

from ..LMConfig import LMConfig
from .attention import Attention
from .ffn import FeedForward
from .moe import MOEFeedForward
from .mor import MoRFeedForward
from .norm import RMSNorm


class MiniLLMBlock(nn.Module):
    def __init__(self, layer_id: int, config: LMConfig):
        """
        功能: __init__ 函数。
        输入数据形状:
        - `layer_id`: 形状见类型注解或调用约定。
        - `config`: 形状见类型注解或调用约定。
        输出数据形状:
        - 返回值: 形状见返回类型注解或调用约定。
        """
        super().__init__()
        self.n_heads = config.n_heads
        self.dim = config.dim
        self.head_dim = config.dim // config.n_heads
        self.attention = Attention(config)

        self.layer_id = layer_id
        self.attention_norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.ffn_norm = RMSNorm(config.dim, eps=config.norm_eps)
        
        # Choose feedforward type: MoR, MoE, or standard
        if config.use_mor:
            self.feed_forward = MoRFeedForward(config)
        elif config.use_moe:
            self.feed_forward = MOEFeedForward(config)
        else:
            self.feed_forward = FeedForward(config)

    def forward(self, x, pos_cis, past_key_value=None, use_cache=False):
        """
        功能: forward 函数。
        输入数据形状:
        - `x`: 形状见类型注解或调用约定。
        - `pos_cis`: 形状见类型注解或调用约定。
        - `past_key_value`: 形状见类型注解或调用约定。
        - `use_cache`: 形状见类型注解或调用约定。
        输出数据形状:
        - 返回值: 形状见返回类型注解或调用约定。
        """
        h_attn, past_kv = self.attention(
            self.attention_norm(x),
            pos_cis,
            past_key_value=past_key_value,
            use_cache=use_cache
        )
        h = x + h_attn
        out = h + self.feed_forward(self.ffn_norm(h))
        return out, past_kv
