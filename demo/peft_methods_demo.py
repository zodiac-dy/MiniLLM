#!/usr/bin/env python3

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from zodiacllm.peft.backbone import TinyTransformer
from zodiacllm.peft.common import ToySentimentDataset, maybe_device, set_seed
from zodiacllm.peft.prefix import PrefixEmbedding, PrefixKV


@dataclass
class TrainConfig:
    method: str
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 1024
    vocab_size: int = 2000
    seq_len: int = 64
    dropout: float = 0.1
    lr: float = 1e-3
    epochs: int = 1
    steps_per_epoch: int = 10
    batch_size: int = 16
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.05
    qlora_bits: Optional[int] = None
    adapter_r: Optional[int] = None
    prefix_len: int = 16
    prefix_mode: str = "embed"
    ptv2: bool = False
    seed: int = 42
    verbose: bool = True
    param_list_n: int = 8


def build_model(cfg: TrainConfig) -> Tuple[nn.Module, Optional[nn.Module], Optional[nn.Module]]:
    lora_cfg = None
    if cfg.method in ["lora", "qlora"]:
        lora_cfg = {
            "r": cfg.lora_rank,
            "alpha": cfg.lora_alpha,
            "dropout": cfg.lora_dropout,
            "qlora_bits": cfg.qlora_bits if cfg.method == "qlora" else None,
        }
    adapter_r = cfg.adapter_r if cfg.method == "adapter" else None
    ptv2_len = cfg.prefix_len if cfg.method == "ptv2" else 0
    model = TinyTransformer(
        cfg.vocab_size,
        cfg.d_model,
        cfg.n_layers,
        cfg.n_heads,
        cfg.d_ff,
        cfg.dropout,
        adapter_r=adapter_r,
        lora_cfg=lora_cfg,
        ptv2_prefix_len=ptv2_len,
    )

    prefix_embed = None
    prefix_kv = None
    if cfg.method == "prefix":
        if cfg.prefix_mode == "embed":
            prefix_embed = PrefixEmbedding(cfg.d_model, cfg.prefix_len)
        elif cfg.prefix_mode == "kv":
            prefix_kv = PrefixKV(cfg.n_heads, cfg.d_model // cfg.n_heads, cfg.prefix_len)
        else:
            raise ValueError("prefix_mode must be embed or kv")

    if cfg.verbose:
        def set_verbose(mod: nn.Module):
            for m in mod.modules():
                if hasattr(m, "_verbose"):
                    m._verbose = True

        set_verbose(model)
    return model, prefix_embed, prefix_kv


def freeze_backbone(model: nn.Module):
    for name, p in model.named_parameters():
        if not name.startswith("head") and "prefix" not in name:
            p.requires_grad = False


def train_one(cfg: TrainConfig):
    device = maybe_device()
    set_seed(cfg.seed)

    dataset = ToySentimentDataset(vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, size=2000)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True)

    model, prefix_embed_mod, prefix_kv_mod = build_model(cfg)
    model.to(device)

    if cfg.verbose:
        print("=== PEFT Demo Summary ===")
        print(f"Method: {cfg.method}")
        if cfg.method in ["lora", "qlora"]:
            print(f"LoRA: rank={cfg.lora_rank} alpha={cfg.lora_alpha} dropout={cfg.lora_dropout} qbits={cfg.qlora_bits}")
        if cfg.method == "adapter":
            print(f"Adapter: r={cfg.adapter_r}")
        if cfg.method == "prefix":
            print(f"Prefix: mode={cfg.prefix_mode} len={cfg.prefix_len}")
        if cfg.method == "ptv2":
            print(f"P-Tuning v2: per-layer prefix_len={cfg.prefix_len}")
        print(f"Backbone: d_model={cfg.d_model} n_layers={cfg.n_layers} n_heads={cfg.n_heads} d_ff={cfg.d_ff}")
        print(f"Dataset: vocab_size={cfg.vocab_size} seq_len={cfg.seq_len} batch_size={cfg.batch_size}")

    if cfg.method == "freeze":
        freeze_backbone(model)
        params = [p for _, p in model.named_parameters() if p.requires_grad]
    else:
        params = [p for p in model.parameters() if p.requires_grad]

    if prefix_embed_mod is not None:
        prefix_embed_mod.to(device)
        params += list(prefix_embed_mod.parameters())
    if prefix_kv_mod is not None:
        prefix_kv_mod.to(device)
        params += list(prefix_kv_mod.parameters())

    opt = torch.optim.AdamW(params, lr=cfg.lr)
    criterion = nn.CrossEntropyLoss()

    if cfg.verbose:
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Params: total={total:,} trainable={trainable:,} ({trainable/total*100:.2f}%)")
        if prefix_embed_mod is not None:
            print(f"Prefix-Embed params: {sum(p.numel() for p in prefix_embed_mod.parameters()):,}")
        if prefix_kv_mod is not None:
            print(f"Prefix-KV params: {sum(p.numel() for p in prefix_kv_mod.parameters()):,}")
        tn = []
        fn = []
        for n, p in model.named_parameters():
            if p.requires_grad and len(tn) < cfg.param_list_n:
                tn.append((n, tuple(p.shape)))
            if (not p.requires_grad) and len(fn) < cfg.param_list_n:
                fn.append((n, tuple(p.shape)))
            if len(tn) >= cfg.param_list_n and len(fn) >= cfg.param_list_n:
                break
        if tn:
            print("Trainable params (sample):")
            for n, s in tn:
                print(f"  - {n}: {s}")
        if fn:
            print("Frozen params (sample):")
            for n, s in fn:
                print(f"  - {n}: {s}")

    model.train()
    step = 0
    for epoch in range(cfg.epochs):
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            B = x.size(0)

            pe = prefix_embed_mod(B) if prefix_embed_mod is not None else None
            pkv = prefix_kv_mod(B) if prefix_kv_mod is not None else None

            logits = model(x, prefix_embed=pe, prefix_kv_first=pkv)
            loss = criterion(logits, y)

            opt.zero_grad()
            loss.backward()
            if cfg.verbose and step == 0:
                g_tn = []
                g_fn = []
                for n, p in model.named_parameters():
                    g = None if p.grad is None else p.grad.detach().norm().item()
                    if p.requires_grad and len(g_tn) < 5:
                        g_tn.append((n, g))
                    if (not p.requires_grad) and len(g_fn) < 5:
                        g_fn.append((n, g))
                    if len(g_tn) >= 5 and len(g_fn) >= 5:
                        break
                print("Grad norms (trainable sample):")
                for n, g in g_tn:
                    print(f"  - {n}: {'None' if g is None else f'{g:.4f}'}")
                print("Grad norms (frozen sample):")
                for n, g in g_fn:
                    print(f"  - {n}: {'None' if g is None else f'{g:.4f}'}")
            opt.step()

            step += 1
            if step % 5 == 0:
                with torch.no_grad():
                    pred = logits.argmax(dim=-1)
                    acc = (pred == y).float().mean().item()
                print(f"epoch {epoch} step {step} loss {loss.item():.4f} acc {acc:.3f}")
                if cfg.verbose and step == 5:
                    print("Sample preds vs labels:")
                    print("pred:", pred[:8].tolist())
                    print("true:", y[:8].tolist())
            if step >= cfg.steps_per_epoch:
                break


def build_argparser():
    p = argparse.ArgumentParser(description="PEFT demos")
    p.add_argument("--method", type=str, required=True, choices=["freeze", "lora", "qlora", "prefix", "adapter", "ptv2"])
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=1024)
    p.add_argument("--vocab-size", type=int, default=2000)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--steps-per-epoch", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--qlora-bits", type=int, default=None)
    p.add_argument("--adapter-r", type=int, default=16)
    p.add_argument("--prefix-len", type=int, default=16)
    p.add_argument("--prefix-mode", type=str, default="embed", choices=["embed", "kv"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--verbose", action="store_true", default=True, help="print shapes/param stats for teaching (default on)")
    p.add_argument("--param-list-n", type=int, default=8, help="how many params to list in each sample group")
    return p


def main():
    args = build_argparser().parse_args()
    cfg = TrainConfig(
        method=args.method,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        dropout=args.dropout,
        lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        batch_size=args.batch_size,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        qlora_bits=args.qlora_bits,
        adapter_r=args.adapter_r if args.method == "adapter" else None,
        prefix_len=args.prefix_len,
        prefix_mode=args.prefix_mode,
        ptv2=(args.method == "ptv2"),
        seed=args.seed,
        verbose=args.verbose,
        param_list_n=args.param_list_n,
    )
    train_one(cfg)


if __name__ == "__main__":
    main()
