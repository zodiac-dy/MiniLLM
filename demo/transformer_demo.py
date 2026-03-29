from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoTokenizer

from zodiacllm.architectures.transformer import Transformer, TransformerConfig

try:
    from zodiacllm.core.model.model import LMConfig, MiniLLMLM
except Exception:
    LMConfig = None  # type: ignore
    MiniLLMLM = None  # type: ignore


def count_parameters(module: nn.Module) -> int:
    """
    统计模块中可训练参数总数。

    参数:
    - `module`: 任意 `nn.Module`。

    返回:
    - 可训练参数数量（int）。
    """
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def demo_tokenize_and_shapes(text: str = "我今天要去上学", tokenizer_dir: Optional[str] = None) -> None:
    """
    演示分词并打印模型各阶段张量形状。

    参数:
    - `text`: 输入文本。
    - `tokenizer_dir`: tokenizer 目录路径；为 `None` 时使用项目内默认 tokenizer。

    返回:
    - 无返回值（打印中间形状信息）。
    """
    # 1) Load tokenizer
    if tokenizer_dir is None:
        tokenizer_dir = str(
            Path(__file__).resolve().parents[1]
            / "src"
            / "zodiacllm"
            / "core"
            / "model"
            / "minillm_tokenizer"
        )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)

    # 2) Tokenize
    encoded = tokenizer(text, return_tensors="pt", add_special_tokens=True)
    input_ids = encoded["input_ids"]  # (1, L)
    print("Text:", text)
    print("Tokens:", tokenizer.convert_ids_to_tokens(input_ids[0].tolist()))
    print("input_ids shape:", tuple(input_ids.shape))

    # 3) Build a small model with vocab size matching tokenizer
    if LMConfig is None or MiniLLMLM is None:
        raise RuntimeError("Failed to import MiniLLM model classes. Ensure repository root is on sys.path.")
    cfg = LMConfig(vocab_size=tokenizer.vocab_size, n_layers=2, n_heads=8, dim=512, flash_attn=True, dropout=0.0)
    model = MiniLLMLM(cfg)
    model.eval()

    # 4) Register hooks for shapes (first block)
    shapes: list[tuple[str, tuple[int, ...]]] = []

    def make_hook(name: str):
        def _hook(module, inputs, output):
            if isinstance(output, tuple):
                out = output[0]
            else:
                out = output
            if isinstance(out, torch.Tensor):
                shapes.append((name, tuple(out.shape)))

        return _hook

    h_emb = model.tok_embeddings.register_forward_hook(make_hook("embedding_out"))
    blk0 = model.layers[0]
    h_wq = blk0.attention.wq.register_forward_hook(make_hook("wq_out"))
    h_wk = blk0.attention.wk.register_forward_hook(make_hook("wk_out"))
    h_wv = blk0.attention.wv.register_forward_hook(make_hook("wv_out"))
    h_attn = blk0.attention.register_forward_hook(make_hook("self_attn_out"))
    h_ffn = blk0.feed_forward.register_forward_hook(make_hook("ffn_out"))
    h_logits = model.output.register_forward_hook(make_hook("logits"))

    # 5) Forward
    with torch.no_grad():
        model(input_ids)

    # 6) Print shapes
    print("\nShapes through stages (first block):")
    print("- input_ids:", tuple(input_ids.shape))
    for name, shp in shapes:
        print(f"- {name}: {shp}")

    # 7) Cleanup hooks
    for h in [h_emb, h_wq, h_wk, h_wv, h_attn, h_ffn, h_logits]:
        h.remove()


def main() -> None:
    # Minimal config and dry-run
    cfg = TransformerConfig(
        vocab_size=1000,
        d_model=128,
        n_heads=4,
        n_layers=2,
        d_ff=256,
        dropout=0.1,
        norm_type="rmsnorm",
        use_rope=True,
    )

    model = Transformer(cfg)
    print(model)
    print(f"Trainable parameters: {count_parameters(model):,}")

    # Tiny forward test
    bsz, l_src, l_tgt = 2, 6, 5
    src = torch.randint(0, cfg.vocab_size, (bsz, l_src))
    tgt = torch.randint(0, cfg.vocab_size, (bsz, l_tgt))
    src_mask = torch.ones(bsz, l_src)
    tgt_mask = torch.ones(bsz, l_tgt)

    with torch.no_grad():
        logits = model(src, tgt, src_padding_mask=src_mask, tgt_padding_mask=tgt_mask)
    print("Forward OK. Logits shape:", tuple(logits.shape))
    demo_tokenize_and_shapes(text="Hello, World")

    print(
        "\n注意: 这里的解码使用的是字节级别解码, "
        "中文输入可能出现乱码; 如需更友好显示可用 tokenizer.decode。"
    )


if __name__ == "__main__":
    main()
