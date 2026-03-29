"""多策略打分比较的可复用工具。"""

from typing import Dict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def seq_logp(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    text: str,
    device: str = "cpu",
    max_len: int = 256,
) -> float:
    """计算整段文本在模型下的总 log-prob。"""
    enc = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=max_len,
    )
    input_ids = enc["input_ids"].to(device)
    att = enc["attention_mask"].to(device)
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=att)
        logits = outputs.logits
        shifted_logits = logits[:, :-1, :]
        labels = input_ids[:, 1:]
        logp = torch.nn.functional.log_softmax(shifted_logits, dim=-1)
        token_logp = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        seq_logp_value = token_logp.sum(dim=1)
    return float(seq_logp_value.cpu().item())


def ensure_pad(tokenizer: AutoTokenizer) -> None:
    """保证 tokenizer 有 pad token，便于 batch 编码。"""
    if getattr(tokenizer, "pad_token", None) is None:
        if getattr(tokenizer, "eos_token", None) is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<pad>"})


def score_policies(
    policies: Dict[str, str],
    prompt: str,
    response_a: str,
    response_b: str,
    max_len: int = 256,
) -> Dict[str, Dict[str, float | str]]:
    """比较多个策略对两个候选回复的偏好。"""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    text_a = f"User: {prompt}\nAssistant: {response_a}"
    text_b = f"User: {prompt}\nAssistant: {response_b}"

    results: Dict[str, Dict[str, float | str]] = {}
    for name, path in policies.items():
        try:
            tokenizer = AutoTokenizer.from_pretrained(path)
            ensure_pad(tokenizer)
            model = AutoModelForCausalLM.from_pretrained(path).to(device)
        except Exception as exc:
            print(f"Policy {name} load failed at {path}: {exc}")
            continue

        la = seq_logp(model, tokenizer, text_a, device=device, max_len=max_len)
        lb = seq_logp(model, tokenizer, text_b, device=device, max_len=max_len)
        pref = "A" if la > lb else ("B" if lb > la else "equal")
        print(f"{name}: A={la:.6f} B={lb:.6f} => {pref}")
        results[name] = {"A": la, "B": lb, "pref": pref}

    return results
