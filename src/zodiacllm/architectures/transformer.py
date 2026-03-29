"""
Includes:
- Scaled Dot-Product Attention with mask
- Multi-Head Attention (MHA)
- LayerNorm and RMSNorm (RMSNorm implemented; PyTorch LayerNorm available)
- Rotary Positional Embedding (RoPE)
- Feed Forward Network (FFN)
- EncoderLayer, DecoderLayer, Encoder, Decoder
- A minimal Transformer (Encoder-Decoder) wiring

Tensors use batch-first layout: (B, L, D).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from zodiacllm.core.model.modules import MultiHeadAttention, RMSNorm


class FeedForward(nn.Module):
    # FFN 对每个位置上的 token 向量，单独做两层全连接变换和非线性映射，增强表示能力。
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        """
        两层前馈网络（逐位置独立计算）。

        参数:
        - `d_model`: 输入/输出隐藏维度 `D`。
        - `d_ff`: 中间层维度 `D_ff`。
        - `dropout`: 隐藏层后的 dropout 概率。
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        参数:
        - `x`: 形状 `(B, L, D)`。

        返回:
        - 形状 `(B, L, D)`。
        """
        return self.net(x)


class EncoderLayer(nn.Module):
    """EncoderLayer with (Attention -> Norm&Add) -> (FFN -> Norm&Add).

    Note: This is post-norm per the lecture description.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.0,
        norm_type: str = "rmsnorm",  # or "layernorm"
        use_rope: bool = True,
    ):
        """
        初始化编码器层（Post-Norm）:
        自注意力 -> 残差+归一化 -> FFN -> 残差+归一化。

        参数:
        - `d_model`: 模型隐藏维度，也就是每个 token 的向量维度。
        - `num_heads`: 多头注意力里的 头数。
        - `d_ff`: 前馈网络隐藏层维度，也叫 FFN 中间层维度
        - `dropout`: dropout 概率。
        - `norm_type`: 归一化类型，`"rmsnorm"` 或 `"layernorm"`。
        - `use_rope`: 是否在注意力中启用 RoPE。
        """
        super().__init__()
        self.mha = MultiHeadAttention(d_model, num_heads, dropout=dropout, use_rope=use_rope)
        self.ffn = FeedForward(d_model, d_ff, dropout=dropout)

        if norm_type.lower() == "layernorm":
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
        else:
            self.norm1 = RMSNorm(d_model)
            self.norm2 = RMSNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None, seq_pos: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        参数:
        - `x`: 编码器隐藏状态，形状 `(B, L, D)`。
        - `attn_mask`: 加性注意力掩码，常见形状 `(B, 1, 1, L)`，
          或可广播到 `(B, H, L, L)`。
        - `seq_pos`: 位置索引，形状 `(B, L)`，用于 RoPE。

        返回:
        - 更新后的隐藏状态，形状 `(B, L, D)`。
        """
        # Self-attention
        attn_out, _ = self.mha(x, x, attn_mask=attn_mask, seq_pos=seq_pos)
        x = self.norm1(self.dropout(attn_out)) + x
        # FFN
        ff_out = self.ffn(x)
        x = self.norm2(self.dropout(ff_out)) + x
        return x


class DecoderLayer(nn.Module):
    """DecoderLayer with masked self-attn -> Norm&Add -> cross-attn -> Norm&Add -> FFN -> Norm&Add"""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.0,
        norm_type: str = "rmsnorm",
        use_rope: bool = True,
    ):
        """
        初始化解码器层:
        掩码自注意力 -> 残差+归一化 -> 交叉注意力 -> 残差+归一化 -> FFN -> 残差+归一化。

        参数:
        - `d_model`: 模型隐藏维度 `D`。
        - `num_heads`: 多头注意力头数 `H`。
        - `d_ff`: FFN 中间层维度。
        - `dropout`: dropout 概率。
        - `norm_type`: 归一化类型，`"rmsnorm"` 或 `"layernorm"`。
        - `use_rope`: 是否在自注意力/交叉注意力中启用 RoPE。
        """
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout, use_rope=use_rope)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout, use_rope=use_rope)
        self.ffn = FeedForward(d_model, d_ff, dropout=dropout)

        if norm_type.lower() == "layernorm":
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
            self.norm3 = nn.LayerNorm(d_model)
        else:
            self.norm1 = RMSNorm(d_model)
            self.norm2 = RMSNorm(d_model)
            self.norm3 = RMSNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        enc_out: torch.Tensor,
        self_attn_mask: Optional[torch.Tensor] = None,
        cross_attn_mask: Optional[torch.Tensor] = None,
        seq_pos: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        参数:
        - `x`: 解码端隐藏状态，形状 `(B, L_y, D)`。
        - `enc_out`: 编码器输出，形状 `(B, L_x, D)`。
        - `self_attn_mask`: 解码端自注意力掩码，常见形状 `(B, 1, L_y, L_y)`。
        - `cross_attn_mask`: 交叉注意力掩码，常见形状 `(B, 1, 1, L_x)`。
        - `seq_pos`: 位置索引，形状 `(B, L_y)`，用于 RoPE。

        返回:
        - 更新后的解码隐藏状态，形状 `(B, L_y, D)`。
        """
        # Masked self-attention
        sa_out, _ = self.self_attn(x, x, attn_mask=self_attn_mask, seq_pos=seq_pos)
        x = self.norm1(self.dropout(sa_out)) + x
        # Cross-attention
        ca_out, _ = self.cross_attn(x, enc_out, attn_mask=cross_attn_mask, seq_pos=None)
        x = self.norm2(self.dropout(ca_out)) + x
        # FFN
        ff_out = self.ffn(x)
        x = self.norm3(self.dropout(ff_out)) + x
        return x


# -----------------------------
# Encoder / Decoder Stacks
# -----------------------------

class Encoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        d_ff: int,
        dropout: float = 0.0,
        norm_type: str = "rmsnorm",
        use_rope: bool = True,
    ):
        """
        编码器堆叠初始化。

        参数:
        - `vocab_size`: 词表大小 `V`。
        - `d_model`: token 嵌入和隐藏状态维度 `D`。
        - `num_heads`: 注意力头数 `H`。
        - `num_layers`: 编码器层数 `N`。
        - `d_ff`: FFN 中间层维度。
        - `dropout`: dropout 概率。
        - `norm_type`: 归一化类型，`"rmsnorm"` 或 `"layernorm"`。
        - `use_rope`: 是否启用 RoPE。
        """
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [
                EncoderLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    norm_type=norm_type,
                    use_rope=use_rope,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model) if norm_type != "layernorm" else nn.LayerNorm(d_model)

    def forward(self, x_tokens: torch.Tensor, padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        参数:
        - `x_tokens`: token id，形状 `(B, L)`。
        - `padding_mask`: 形状 `(B, L)`，1 表示有效 token，0 表示 padding。

        返回:
        - 编码器输出，形状 `(B, L, D)`。
        """
        x = self.embed(x_tokens)
        attn_mask = None
        if padding_mask is not None:
            # padding_mask: (B, L) with 1 for keep, 0 for pad
            # convert to additive mask for scores: (B, 1, 1, L)
            mask = (1.0 - padding_mask.float()).unsqueeze(1).unsqueeze(1)
            attn_mask = mask * torch.finfo(x.dtype).min
        B, L, _ = x.shape
        seq_pos = torch.arange(L, device=x.device, dtype=torch.long).unsqueeze(0).expand(B, L)
        for layer in self.layers:
            x = layer(x, attn_mask=attn_mask, seq_pos=seq_pos)
        x = self.final_norm(x)
        return x


class Decoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        d_ff: int,
        dropout: float = 0.0,
        norm_type: str = "rmsnorm",
        use_rope: bool = True,
    ):
        """
        解码器堆叠初始化。

        参数:
        - `vocab_size`: 词表大小 `V`。
        - `d_model`: token 嵌入和隐藏状态维度 `D`。
        - `num_heads`: 注意力头数 `H`。
        - `num_layers`: 解码器层数 `N`。
        - `d_ff`: FFN 中间层维度。
        - `dropout`: dropout 概率。
        - `norm_type`: 归一化类型，`"rmsnorm"` 或 `"layernorm"`。
        - `use_rope`: 是否启用 RoPE。
        """
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [
                DecoderLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    norm_type=norm_type,
                    use_rope=use_rope,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model) if norm_type != "layernorm" else nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    @staticmethod
    def _causal_mask(L: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """
        构造解码端自回归掩码（上三角为 `-inf`，对角线及以下为 0）。

        参数:
        - `L`: 序列长度。
        - `device`: 掩码所在设备。
        - `dtype`: 掩码数据类型。

        返回:
        - 形状 `(1, 1, L, L)` 的加性 mask，可广播到 `(B, H, L, L)`。
        """
        mask = torch.full((L, L), fill_value=0.0, device=device, dtype=dtype)
        mask = mask.masked_fill(torch.triu(torch.ones(L, L, device=device), diagonal=1).bool(), float("-inf"))
        return mask.unsqueeze(0).unsqueeze(0)

    def forward(
        self,
        y_tokens: torch.Tensor,
        enc_out: torch.Tensor,
        y_padding_mask: Optional[torch.Tensor] = None,
        enc_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        参数:
        - `y_tokens`: 目标端 token id，形状 `(B, L_y)`。
        - `enc_out`: 编码器输出，形状 `(B, L_x, D)`。
        - `y_padding_mask`: 目标端 padding mask，形状 `(B, L_y)`，1 有效/0 padding。
        - `enc_padding_mask`: 源端 padding mask，形状 `(B, L_x)`，1 有效/0 padding。

        返回:
        - 词表 logits，形状 `(B, L_y, V)`。
        """
        x = self.embed(y_tokens)
        B, L_y, D = x.shape
        L_x = enc_out.size(1)

        # Build self-attention causal + padding mask
        causal = self._causal_mask(L_y, x.device, x.dtype)  # (1,1,L,L)
        self_mask = causal
        if y_padding_mask is not None:
            # (B,1,1,L)
            ypad = (1.0 - y_padding_mask.float()).unsqueeze(1).unsqueeze(1)
            self_mask = self_mask + ypad * torch.finfo(x.dtype).min

        # Cross attention padding mask: mask keys where encoder has pad
        cross_mask = None
        if enc_padding_mask is not None:
            xpad = (1.0 - enc_padding_mask.float()).unsqueeze(1).unsqueeze(1)  # (B,1,1,L_x)
            cross_mask = xpad * torch.finfo(x.dtype).min

        seq_pos = torch.arange(L_y, device=x.device, dtype=torch.long).unsqueeze(0).expand(B, L_y)
        for layer in self.layers:
            x = layer(
                x,
                enc_out,
                self_attn_mask=self_mask,
                cross_attn_mask=cross_mask,
                seq_pos=seq_pos,
            )
        x = self.final_norm(x)
        logits = self.lm_head(x)
        return logits


# -----------------------------
# Transformer
# -----------------------------

@dataclass
class TransformerConfig:
    vocab_size: int = 32000
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    d_ff: int = 1024
    dropout: float = 0.0
    norm_type: str = "rmsnorm"  # or "layernorm"
    use_rope: bool = True


class Transformer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        """
        编码器-解码器 Transformer 总模型。

        参数:
        - `cfg`: 模型超参数配置，字段见 `TransformerConfig`。
        """
        super().__init__()
        self.cfg = cfg
        self.encoder = Encoder(
            vocab_size=cfg.vocab_size,
            d_model=cfg.d_model,
            num_heads=cfg.n_heads,
            num_layers=cfg.n_layers,
            d_ff=cfg.d_ff,
            dropout=cfg.dropout,
            norm_type=cfg.norm_type,
            use_rope=cfg.use_rope,
        )
        self.decoder = Decoder(
            vocab_size=cfg.vocab_size,
            d_model=cfg.d_model,
            num_heads=cfg.n_heads,
            num_layers=cfg.n_layers,
            d_ff=cfg.d_ff,
            dropout=cfg.dropout,
            norm_type=cfg.norm_type,
            use_rope=cfg.use_rope,
        )

    def forward(
        self,
        src_tokens: torch.Tensor,
        tgt_tokens: torch.Tensor,
        src_padding_mask: Optional[torch.Tensor] = None,
        tgt_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        参数:
        - `src_tokens`: 源端 token id，形状 `(B, L_src)`。
        - `tgt_tokens`: 目标端 token id，形状 `(B, L_tgt)`。
        - `src_padding_mask`: 源端 padding mask，形状 `(B, L_src)`，1 有效/0 padding。
        - `tgt_padding_mask`: 目标端 padding mask，形状 `(B, L_tgt)`，1 有效/0 padding。

        返回:
        - 解码端词表 logits，形状 `(B, L_tgt, V)`。
        """
        enc_out = self.encoder(src_tokens, padding_mask=src_padding_mask)
        logits = self.decoder(
            tgt_tokens, enc_out, y_padding_mask=tgt_padding_mask, enc_padding_mask=src_padding_mask
        )
        return logits
