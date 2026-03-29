#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Core BPE training utilities for zodiacllm tokenization demos and scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel, Whitespace
from tokenizers.normalizers import NFKC, Lowercase, Strip, Sequence
from tokenizers.processors import TemplateProcessing


def iter_text_files(root: Path) -> Iterable[Path]:
    """
    功能: 遍历指定路径 root，返回其中所有符合特定扩展名的文本文件路径。
    输入数据形状:
    - `root`: 一个文件或者目录
    输出数据形状:
    - 返回值: 返回一个生成器，迭代器每次产生一个符合条件的文本文件路径（Path 对象）。
     - 如果 `root` 是一个文件且存在，则直接返回该文件路径。
     - 如果 `root` 是一个目录，则递归查找该目录下所有扩展名为 .txt、.text、.md 或 .jsonl 的文件，并返回它们的路径。
    """
    if root.is_file():
        yield root
        return
    for ext in ("*.txt", "*.text", "*.md", "*.jsonl"):
        for p in root.rglob(ext):
            if p.is_file():
                yield p


def build_normalizer(lowercase: bool) -> Sequence:
    """
    功能: 构建一个文本标准化（normalization）处理流程，用于在文本处理/分词之前统一文本格式。
    输入数据形状:
    - `lowercase`: 是否启用小写化（lowercasing）步骤，布尔值。
    输出数据形状:
    - 返回值: 一个 Sequence 对象，包含一系列文本标准化步骤。具体步骤包括：
     - NFKC: Unicode 规范化形式 KC，统一字符表示。
     - Strip: 去除文本首尾的空白字符。
     - 可选的 Lowercase: 如果 `lowercase` 参数为 True，则添加一个 Lowercase 步骤，将文本转换为小写。
    """
    steps = [NFKC(), Strip()]
    if lowercase:
        steps.append(Lowercase())
    return Sequence(steps)


def _word_freqs_from_texts(texts: List[str]) -> dict[tuple[str, ...], int]:
    """
    功能: 将文本行列表转换为 BPE 初始词表频次字典。
    输入数据形状:
    - `texts`: `List[str]`，每个元素是一行原始文本。函数会按空白切分为单词。
    输出数据形状:
    - 返回值: `dict[tuple[str, ...], int]`。
      - key: 一个词的符号序列（按字符拆分，并在末尾附加 `"</w>"` 结束标记），例如 `("h", "e", "l", "l", "o", "</w>")`。
      - value: 该符号序列在语料中的出现次数。
    """
    import re
    freqs: dict[tuple[str, ...], int] = {}
    for line in texts:
        for w in re.findall(r"\S+", line.strip()):
            # basic per-char init with </w> end marker
            symbols = list(w) + ["</w>"]
            key = tuple(symbols)
            freqs[key] = freqs.get(key, 0) + 1
    return freqs


def _get_pair_stats(freqs: dict[tuple[str, ...], int]) -> dict[tuple[str, str], int]:
    """
    功能: 统计当前词表中所有相邻符号对（bigram）的加权频次。
    输入数据形状:
    - `freqs`: `dict[tuple[str, ...], int]`，由 `_word_freqs_from_texts` 或合并步骤得到。
      - key 为某个词的符号序列，value 为该词频次。
    输出数据形状:
    - 返回值: `dict[tuple[str, str], int]`。
      - key: 相邻符号对 `(sym_i, sym_{i+1})`。
      - value: 该符号对在全语料中的总出现次数（按词频加权）。
    """
    stats: dict[tuple[str, str], int] = {}
    for symbols, count in freqs.items():
        for i in range(len(symbols) - 1):
            pair = (symbols[i], symbols[i + 1])
            stats[pair] = stats.get(pair, 0) + count
    return stats


def _merge_pair_in_vocab(pair: tuple[str, str], freqs: dict[tuple[str, ...], int]) -> dict[tuple[str, ...], int]:
    """
    功能: 在整个词表中执行一次 BPE 合并，将指定符号对替换为新符号。
    输入数据形状:
    - `pair`: `tuple[str, str]`，待合并的相邻符号对 `(a, b)`。
    - `freqs`: `dict[tuple[str, ...], int]`，当前词表频次字典。
    输出数据形状:
    - 返回值: `dict[tuple[str, ...], int]`，合并后的新词表频次字典。
      - 序列中所有连续出现的 `a b` 会被替换成单个符号 `ab`。
      - 词频统计保持不变，仅符号序列结构发生变化。
    """
    a, b = pair
    merged = f"{a}{b}"
    new_freqs: dict[tuple[str, ...], int] = {}
    for symbols, count in freqs.items():
        new_symbols: list[str] = []
        i = 0
        while i < len(symbols):
            if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                new_symbols.append(merged)
                i += 2
            else:
                new_symbols.append(symbols[i])
                i += 1
        new_freqs[tuple(new_symbols)] = new_freqs.get(tuple(new_symbols), 0) + count
    return new_freqs


def _apply_merges_to_word(word: str, merges: list[tuple[str, str]]) -> list[str]:
    """
    功能: 按给定合并规则顺序，对单个词执行 BPE 分词（教学预览用）。
    输入数据形状:
    - `word`: `str`，单个词（不含空白）。
    - `merges`: `list[tuple[str, str]]`，按训练顺序得到的合并规则列表。
    输出数据形状:
    - 返回值: `list[str]`，该词应用所有合并后的符号序列。
      - 内部会先附加 `"</w>"` 结束标记参与合并。
      - 返回前会移除末尾 `"</w>"`，便于展示。
    """
    symbols = list(word) + ["</w>"]
    for (a, b) in merges:
        merged = f"{a}{b}"
        i = 0
        out: list[str] = []
        while i < len(symbols):
            if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                out.append(merged)
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        symbols = out
    # strip end marker for display
    if symbols and symbols[-1] == "</w>":
        symbols = symbols[:-1]
    return symbols


def educational_bpe_preview(sample_texts: List[str], max_merges: int = 20, print_every: int = 5, sample_show: int = 3):
    """
    功能: 在小样本文本上演示 BPE 的逐步合并过程，并打印中间结果。
    输入数据形状:
    - `sample_texts`: `List[str]`，用于演示的若干文本行。
    - `max_merges`: `int`，最多执行的合并轮数。
    - `print_every`: `int`，每进行多少轮合并打印一次状态。
    - `sample_show`: `int`，每次打印时展示前多少行样本文本的分词结果。
    输出数据形状:
    - 返回值: 无（`None`）。
      - 主要副作用是向标准输出打印：合并进度、最近若干合并对、样本分词效果。
    """
    print("\n=== Educational BPE preview (toy) ===")
    print(f"Corpus lines: {len(sample_texts)} | max_merges={max_merges} | print_every={print_every}")
    freqs = _word_freqs_from_texts(sample_texts)
    merges: list[tuple[str, str]] = []

    step = 0
    while step < max_merges:
        stats = _get_pair_stats(freqs)
        if not stats:
            break
        best = max(stats.items(), key=lambda kv: kv[1])[0]
        freqs = _merge_pair_in_vocab(best, freqs)
        merges.append(best)
        step += 1
        if step % print_every == 0 or step == 1 or step == max_merges:
            print(f"\n-- After {step} merges, top pairs so far: {merges[-min(len(merges), 5):]}")
            # show a few sample sentences tokenized by current merges
            for idx, line in enumerate(sample_texts[:sample_show]):
                tokens: list[str] = []
                for w in line.strip().split():
                    tokens.extend(_apply_merges_to_word(w, merges))
                print(f"[{idx}] {line}")
                print("    ->", tokens[:40])
    print("=== End of BPE preview ===\n")


def train_bpe(
    input_paths: List[Path],
    output_dir: Path,
    vocab_size: int = 32000,
    min_frequency: int = 2,
    byte_level: bool = True,
    lowercase: bool = False,
    add_bos_eos: bool = False,
    save_legacy_files: bool = False,
    special_tokens: List[str] | None = None,
):
    """
    功能: 使用 Hugging Face `tokenizers` 训练 BPE 分词器，并将产物保存到指定目录。
    输入数据形状:
    - `input_paths`: `List[Path]`，训练语料文件路径列表。
    - `output_dir`: `Path`，输出目录（不存在会自动创建）。
    - `vocab_size`: `int`，目标词表大小。
    - `min_frequency`: `int`，符号/子词被纳入词表的最小频次阈值。
    - `byte_level`: `bool`，是否使用 ByteLevel 预分词（GPT-2 风格）；否则使用空白切分。
    - `lowercase`: `bool`，是否在标准化阶段转为小写。
    - `add_bos_eos`: `bool`，是否在后处理阶段为序列包裹 BOS/EOS。
    - `save_legacy_files`: `bool`，是否额外导出 `merges.txt` 和 `vocab.json`。
    - `special_tokens`: `List[str] | None`，特殊 token 列表；为空时使用默认值。
    输出数据形状:
    - 返回值: 无（`None`）。
      - 主要副作用:
      - 训练并保存 `tokenizer.json`。
      - 尝试保存 Transformers 兼容文件（`tokenizer_config.json`、`special_tokens_map.json` 等）。
      - 可选保存 legacy 文件或错误日志文件。
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Special tokens
    if special_tokens is None:
        special_tokens = ["<pad>", "<unk>", "<bos>", "<eos>", "<mask>"]
    pad, unk, bos, eos, mask = special_tokens[:5]

    # Model + normalization + pre-tokenizer
    tokenizer = Tokenizer(BPE(unk_token=unk))
    tokenizer.normalizer = build_normalizer(lowercase)
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=True) if byte_level else Whitespace()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        show_progress=True,
    )

    files = [str(p) for p in input_paths]
    if len(files) == 0:
        raise FileNotFoundError("No training files found. Provide a file or a directory containing text files.")

    tokenizer.train(files=files, trainer=trainer)

    # Optional BOS/EOS wrapping like T5-style; GPT-2 typically omits this
    if add_bos_eos:
        # Make sure tokens exist in vocab
        bos_id = tokenizer.token_to_id(bos)
        eos_id = tokenizer.token_to_id(eos)
        if bos_id is None or eos_id is None:
            raise RuntimeError("BOS/EOS not in vocab; ensure they are in --special_tokens")
        tokenizer.post_processor = TemplateProcessing(
            single=f"{bos} $A {eos}",
            pair=f"{bos} $A {eos} {bos} $B {eos}",
            special_tokens=[(bos, bos_id), (eos, eos_id)],
        )

    # Save tokenizer.json (canonical)
    tok_json = output_dir / "tokenizer.json"
    tokenizer.save(str(tok_json))

    # Save a Transformers-compatible wrapper
    try:
        from transformers import PreTrainedTokenizerFast

        fast = PreTrainedTokenizerFast(
            tokenizer_file=str(tok_json),
            unk_token=unk,
            pad_token=pad,
            bos_token=bos if add_bos_eos else None,
            eos_token=eos if add_bos_eos else None,
            mask_token=mask,
        )
        fast.save_pretrained(str(output_dir))
    except Exception as e:
        # Still usable via tokenizers library even if transformers is absent
        with open(output_dir / "transformers_wrapper_error.txt", "w") as f:
            f.write(str(e))

    # Optionally also export legacy files (vocab.json/merges.txt)
    if save_legacy_files:
        # Re-train quickly using ByteLevelBPETokenizer API for legacy assets
        try:
            from tokenizers.implementations import ByteLevelBPETokenizer

            legacy_tok = ByteLevelBPETokenizer(lowercase=lowercase)
            legacy_tok.train(
                files=files,
                vocab_size=vocab_size,
                min_frequency=min_frequency,
                special_tokens=special_tokens,
                show_progress=True,
            )
            legacy_tok.save_model(str(output_dir))  # writes merges.txt & vocab.json
        except Exception as e:
            with open(output_dir / "legacy_export_error.txt", "w") as f:
                f.write(str(e))
