"""Backward-compatible exports for model components.

This module keeps historical import paths stable while implementation has been
split into ops/modules/modeling files.
"""

from .LMConfig import LMConfig
from .modeling_minillm import MiniLLMLM
from .modules import (
    Attention,
    FeedForward,
    MiniLLMBlock,
    MOEFeedForward,
    MoDRouter,
    MoEGate,
    MoRFeedForward,
    RMSNorm,
)
from .ops import apply_rotary_emb, precompute_pos_cis, repeat_kv

__all__ = [
    "LMConfig",
    "RMSNorm",
    "precompute_pos_cis",
    "apply_rotary_emb",
    "repeat_kv",
    "Attention",
    "FeedForward",
    "MoDRouter",
    "MoRFeedForward",
    "MoEGate",
    "MOEFeedForward",
    "MiniLLMBlock",
    "MiniLLMLM",
]
