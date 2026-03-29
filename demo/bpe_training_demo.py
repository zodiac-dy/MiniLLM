#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Minimal BPE training demo

Requirements:
  pip install tokenizers transformers

Quick start (no args needed):
  python demo/bpe_training_demo.py

Examples:
  # Train on the bundled demo text file (default behavior)
  python demo/bpe_training_demo.py

  # Train a GPT-2 style Byte-Level BPE on a folder of .txt files
  python demo/bpe_training_demo.py \
    --input /path/to/corpus_dir \
    --output_dir output \
    --vocab_size 8000 \
    --byte_level \
    --add_bos_eos

  # Train a whitespace-pretokenized BPE on a single file
  python demo/bpe_training_demo.py \
    --input /path/to/corpus.txt \
    --no-byte_level \
    --vocab_size 5000 \
    --min_frequency 2

Outputs:
  - tokenizer.json
  - special_tokens_map.json
  - tokenizer_config.json
  - (optional) merges.txt/vocab.json when --save_legacy_files is enabled
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List
from zodiacllm.tokenization.bpe_training import (
    educational_bpe_preview,
    iter_text_files,
    train_bpe,
)

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

DEFAULT_INPUT = PROJECT_ROOT / "data" / "bpe_sample_corpus.txt"
DEFAULT_OUTPUT = PROJECT_ROOT / "output"
DEFAULT_SPECIAL_TOKENS = '["<pad>", "<unk>", "<bos>", "<eos>", "<mask>"]'


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a BPE tokenizer")
    ap.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help=f"Path to a text file or a directory of text files (default: {DEFAULT_INPUT})",
    )
    ap.add_argument(
        "--output_dir",
        default=str(DEFAULT_OUTPUT),
        help=f"Directory to write tokenizer artifacts (default: {DEFAULT_OUTPUT})",
    )
    ap.add_argument("--vocab_size", type=int, default=8000, help="Target tokenizer vocabulary size")
    ap.add_argument("--min_frequency", type=int, default=2, help="Minimum token/pair frequency")
    ap.add_argument(
        "--byte_level",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use Byte-Level pretokenizer",
    )

    ap.add_argument(
        "--lowercase",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Lowercase text during normalization",
    )

    ap.add_argument(
        "--add_bos_eos",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Wrap sequences with BOS/EOS in post-processor",
    )
    ap.add_argument(
        "--special_tokens",
        type=str,
        default=DEFAULT_SPECIAL_TOKENS,
        help="JSON list of special tokens",
    )
    ap.add_argument(
        "--save_legacy_files",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also write merges.txt and vocab.json",
    )

    ap.add_argument(
        "--demo",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Ignore --input and use a built-in tiny corpus",
    )
    ap.add_argument("--preview_merges", type=int, default=0, help="Run toy BPE preview merges before training")
    ap.add_argument("--preview_every", type=int, default=5, help="Print preview status every N merges")
    ap.add_argument("--preview_lines", type=int, default=6, help="Number of lines to show in preview samples")
    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    files: List[Path]

    if args.demo:
        output_dir.mkdir(parents=True, exist_ok=True)
        demo_path = output_dir / "demo_corpus.txt"
        demo_text = "\n".join(
            [
                "To be, or not to be, that is the question.",
                "The quick brown fox jumps over the lazy dog.",
                "Pack my box with five dozen liquor jugs.",
                "Byte Pair Encoding merges frequent symbol pairs.",
                "Tokenization quality strongly affects language modeling.",
                "A practical tokenizer should handle numbers, punctuation, and spaces.",
            ]
        )
        with open(demo_path, "w", encoding="utf-8") as f:
            for _ in range(max(1, 5 // max(1, args.min_frequency))):
                f.write(demo_text + "\n")
        files = [demo_path]
        demo_lines = demo_text.splitlines()
    else:
        input_path = Path(args.input)
        if not input_path.exists():
            raise SystemExit(
                f"Input path not found: {input_path}. "
                f"Default sample file should be at: {DEFAULT_INPUT}"
            )
        files = list(iter_text_files(input_path))
        if not files:
            raise SystemExit(f"No text files found under: {input_path}")

        demo_lines = []
        if args.preview_merges > 0:
            try:
                with open(files[0], "r", encoding="utf-8", errors="ignore") as f:
                    for i, line in enumerate(f):
                        if i >= args.preview_lines:
                            break
                        demo_lines.append(line.rstrip("\n"))
            except Exception:
                pass

    try:
        special_tokens = json.loads(args.special_tokens)
    except json.JSONDecodeError as e:
        raise SystemExit(f"Invalid --special_tokens JSON: {e}") from e
    if not isinstance(special_tokens, list) or not all(isinstance(x, str) for x in special_tokens):
        raise SystemExit("--special_tokens must be a JSON string list, e.g. [\"<pad>\",\"<unk>\"]")

    if args.preview_merges > 0:
        sample_texts = demo_lines[: args.preview_lines]
        if sample_texts:
            educational_bpe_preview(
                sample_texts=sample_texts,
                max_merges=args.preview_merges,
                print_every=args.preview_every,
                sample_show=min(len(sample_texts), 3),
            )

    train_bpe(
        input_paths=files,
        output_dir=output_dir,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        byte_level=args.byte_level,
        lowercase=args.lowercase,
        add_bos_eos=args.add_bos_eos,
        save_legacy_files=args.save_legacy_files,
        special_tokens=special_tokens,
    )

    print(f"Saved tokenizer to: {output_dir}")


if __name__ == "__main__":
    main()
