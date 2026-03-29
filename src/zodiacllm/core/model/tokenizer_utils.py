from __future__ import annotations

import os
from transformers import AutoTokenizer, PreTrainedTokenizerFast


def build_tokenizer(tokenizer_dir: str, use_fast: bool = True, trust_remote_code: bool = False):
    """
    功能: build_tokenizer 函数。
    输入数据形状:
    - `tokenizer_dir`: 形状见类型注解或调用约定。
    - `use_fast`: 形状见类型注解或调用约定。
    - `trust_remote_code`: 形状见类型注解或调用约定。
    输出数据形状:
    - 返回值: 形状见返回类型注解或调用约定。
    """
    tok = None
    # Prefer local, config-free loading to avoid requiring AutoConfig/model_type when offline
    if os.path.isdir(tokenizer_dir):
        tok_json = os.path.join(tokenizer_dir, 'tokenizer.json')
        try:
            if os.path.isfile(tok_json):
                # Load fast tokenizer directly from tokenizer.json without consulting model config
                tok = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir, tokenizer_file=tok_json, local_files_only=True)
        except Exception:
            tok = None
    if tok is None:
        # Fallback: generic AutoTokenizer; try local_files_only if path looks local
        try:
            local_only = os.path.isdir(tokenizer_dir)
            tok = AutoTokenizer.from_pretrained(
                tokenizer_dir,
                use_fast=use_fast,
                trust_remote_code=trust_remote_code,
                local_files_only=local_only,
            )
        except Exception:
            # Last resort: drop local_files_only
            tok = AutoTokenizer.from_pretrained(
                tokenizer_dir,
                use_fast=use_fast,
                trust_remote_code=True,
            )
    # mark whether tokenizer was loaded from a local dir
    try:
        is_local = os.path.isdir(tokenizer_dir)
    except Exception:
        is_local = False

    # attach flag to tokenizer so callers can make decisions
    try:
        tok._is_local = is_local
    except Exception:
        pass

    if tok.pad_token is None:
        # Prefer mapping to an existing special token to avoid increasing vocab size
        if tok.eos_token is not None:
            tok.pad_token = tok.eos_token
        elif getattr(tok, 'unk_token', None) is not None:
            tok.pad_token = tok.unk_token
        else:
            # As a last resort, try to map to token id 0 (commonly a valid token), without adding new tokens
            try:
                pad_tok = tok.convert_ids_to_tokens(0)
                if pad_tok is not None:
                    tok.pad_token = pad_tok
                else:
                    # If tokenizer is local, do NOT add new special tokens automatically
                    if not is_local:
                        # Fall back to adding a new pad token (may increase vocab); caller must resize embeddings accordingly
                        tok.add_special_tokens({'pad_token': '<pad>'})
                    else:
                        # local tokenizer: avoid changing vocab automatically; leave pad_token unset and let caller handle
                        pass
            except Exception:
                if not is_local:
                    tok.add_special_tokens({'pad_token': '<pad>'})
                else:
                    pass
    return tok
