from __future__ import annotations

import itertools
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from zodiacllm.peft.adapter import Adapter
from zodiacllm.peft.lora import LoRALinear


class MultiheadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self._verbose = False
        self._printed = False

    def forward(self, x, prefix_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None):
        B, T, C = x.size()
        q = self.q_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        if prefix_kv is not None:
            pk, pv = prefix_kv
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)

        if self._verbose and not self._printed:
            print(f"[ATTN] B={B} H={self.n_heads} T={T} Dh={self.d_head}; K_len={k.shape[2]} V_len={v.shape[2]}")
            if prefix_kv is not None:
                print(f"[ATTN] prefix_kv added: prefix_len={prefix_kv[0].shape[2]}")
            self._printed = True

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(y)


class MLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.dropout(F.gelu(self.fc1(x))))


class TinyBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0, adapter_r: Optional[int] = None, lora_cfg: Optional[dict] = None):
        super().__init__()
        self.attn = MultiheadSelfAttention(d_model, n_heads, dropout)
        self.mlp = MLP(d_model, d_ff, dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.adapter = Adapter(d_model, adapter_r) if adapter_r is not None else None
        if lora_cfg is not None:
            r = lora_cfg.get("r", 0)
            alpha = lora_cfg.get("alpha", 1.0)
            dr = lora_cfg.get("dropout", 0.0)
            qbits = lora_cfg.get("qlora_bits", None)
            if r > 0:
                self.attn.q_proj = LoRALinear(self.attn.q_proj, r, alpha, dr, qbits)
                self.attn.k_proj = LoRALinear(self.attn.k_proj, r, alpha, dr, qbits)
                self.attn.v_proj = LoRALinear(self.attn.v_proj, r, alpha, dr, qbits)
                self.attn.o_proj = LoRALinear(self.attn.o_proj, r, alpha, dr, qbits)
                self.mlp.fc1 = LoRALinear(self.mlp.fc1, r, alpha, dr, qbits)
                self.mlp.fc2 = LoRALinear(self.mlp.fc2, r, alpha, dr, qbits)

    def forward(self, x, prefix_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None):
        y = self.ln1(x)
        y = self.attn(y, prefix_kv=prefix_kv)
        x = x + y
        y = self.ln2(x)
        y = self.mlp(y)
        if self.adapter is not None:
            y = self.adapter(y)
        return x + y


class TinyTransformer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 256, n_layers: int = 4, n_heads: int = 4, d_ff: int = 1024,
                 dropout: float = 0.0, adapter_r: Optional[int] = None, lora_cfg: Optional[dict] = None,
                 ptv2_prefix_len: int = 0):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(2048, d_model)
        self.blocks = nn.ModuleList([
            TinyBlock(d_model, n_heads, d_ff, dropout, adapter_r=adapter_r, lora_cfg=lora_cfg)
            for _ in range(n_layers)
        ])
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 2)
        self.ptv2_prefix_len = ptv2_prefix_len
        if ptv2_prefix_len > 0:
            self.ptv2_k = nn.ParameterList([
                nn.Parameter(torch.zeros(1, n_heads, ptv2_prefix_len, d_model // n_heads))
                for _ in range(n_layers)
            ])
            self.ptv2_v = nn.ParameterList([
                nn.Parameter(torch.zeros(1, n_heads, ptv2_prefix_len, d_model // n_heads))
                for _ in range(n_layers)
            ])
            for p in itertools.chain(self.ptv2_k, self.ptv2_v):
                nn.init.normal_(p, std=0.02)
        self._verbose = False
        self._printed_embed = False

    def forward(self, x, prefix_embed: Optional[torch.Tensor] = None, prefix_kv_first: Optional[Tuple[torch.Tensor, torch.Tensor]] = None):
        B, T = x.size()
        pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        h = self.tok_emb(x) + self.pos_emb(pos)

        if prefix_embed is not None:
            h = torch.cat([prefix_embed, h], dim=1)
            if self._verbose and not self._printed_embed:
                print(f"[PREFIX-EMBED] add m={prefix_embed.shape[1]} tokens -> seq_len {h.shape[1]}")

        for i, blk in enumerate(self.blocks):
            kv = None
            if prefix_kv_first is not None and i == 0:
                kv = prefix_kv_first
            if self.ptv2_prefix_len > 0:
                pk = self.ptv2_k[i].expand(h.size(0), -1, -1, -1)
                pv = self.ptv2_v[i].expand(h.size(0), -1, -1, -1)
                if kv is None:
                    kv = (pk, pv)
                else:
                    kv = (torch.cat([pk, kv[0]], dim=2), torch.cat([pv, kv[1]], dim=2))
            h = blk(h, prefix_kv=kv)
            if self._verbose and not self._printed_embed and (prefix_kv_first is not None or self.ptv2_prefix_len > 0):
                total_pref = 0
                if prefix_kv_first is not None and i == 0:
                    total_pref += prefix_kv_first[0].shape[2]
                if self.ptv2_prefix_len > 0:
                    total_pref += self.ptv2_prefix_len
                print(f"[PREFIX-KV] layer {i}: effective KV prefix_len={total_pref}")

        h = self.ln(h)
        out = h[:, -1, :]
        logits = self.head(out)
        if self._verbose and not self._printed_embed and (prefix_embed is not None or prefix_kv_first is not None or self.ptv2_prefix_len > 0):
            print(f"[HEAD] using last token representation, logits shape={tuple(logits.shape)}")
            self._printed_embed = True
        return logits