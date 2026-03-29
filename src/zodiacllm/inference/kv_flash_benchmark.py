import time
from typing import Any, Dict, List, Optional, Tuple

import torch
try:
    # 新版 transformers 提供更可靠的检测接口
    from transformers.utils.import_utils import is_flash_attn_2_available as hf_flash2_available
except Exception:
    hf_flash2_available = None


def fmt_mib(x_bytes: float) -> float:
    """将字节数转换为 MiB 并保留两位小数。"""
    return round(x_bytes / (1024**2), 2)


def get_peak_reserved_mib_all() -> float:
    """统计所有可见 GPU 的峰值 reserved 显存总和（MiB）。"""
    if not torch.cuda.is_available():
        return 0.0
    total = 0
    for i in range(torch.cuda.device_count()):
        try:
            total += torch.cuda.max_memory_reserved(i)
        except TypeError:
            with torch.cuda.device(i):
                total += torch.cuda.max_memory_reserved()
    return fmt_mib(total)


def get_peak_allocated_mib_all() -> float:
    """统计所有可见 GPU 的峰值 allocated 显存总和（MiB）。"""
    if not torch.cuda.is_available():
        return 0.0
    total = 0
    for i in range(torch.cuda.device_count()):
        try:
            total += torch.cuda.max_memory_allocated(i)
        except TypeError:
            with torch.cuda.device(i):
                total += torch.cuda.max_memory_allocated()
    return fmt_mib(total)


def reset_cuda_peak_stats_all() -> None:
    """重置所有可见 GPU 的峰值显存统计计数器。"""
    if not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        try:
            torch.cuda.reset_peak_memory_stats(i)
        except TypeError:
            with torch.cuda.device(i):
                torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()


def detect_flash_attn_available() -> bool:
    """检测当前环境是否可用 FlashAttention2（HF 或 flash_attn 包）。"""
    try:
        if hf_flash2_available is not None:
            return bool(hf_flash2_available())
    except Exception:
        pass
    try:
        import flash_attn  # noqa: F401
        return True
    except Exception:
        return False


def set_attn_backend(model, backend: str) -> None:
    """为模型设置注意力实现后端（eager/sdpa/flash_attn）。"""
    backend = backend.lower()

    # transformers 近版本可通过 config 与 env 影响；这里尽量用 attrs
    if backend == "sdpa":
        try:
            model.config._attn_implementation = "sdpa"
        except Exception:
            pass
    elif backend == "flash_attn":
        if detect_flash_attn_available():
            try:
                model.config._attn_implementation = "flash_attention_2"
            except Exception:
                pass
        else:
            print("[warn] flash-attn not available; fallback to default")
            try:
                model.config._attn_implementation = "eager"
            except Exception:
                pass
    else:
        try:
            model.config._attn_implementation = "eager"
        except Exception:
            pass


def generate_once(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    use_kv_cache: bool,
    device: torch.device,
) -> Dict[str, Any]:
    """执行一次生成并返回吞吐与峰值显存指标。"""
    # 清理并准备峰值统计
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        reset_cuda_peak_stats_all()

    model.eval()
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = use_kv_cache

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    with torch.inference_mode():
        # transformers generate 在启用 kv cache 时默认使用 past_key_values
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=use_kv_cache,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.time()

    new_tokens = outputs[0].shape[-1] - inputs["input_ids"].shape[-1]
    elapsed = t1 - t0
    toks_per_sec = new_tokens / elapsed if elapsed > 0 else 0.0

    peak_reserved = get_peak_reserved_mib_all()
    peak_alloc = get_peak_allocated_mib_all()

    return {
        "new_tokens": int(new_tokens),
        "elapsed": round(elapsed, 4),
        "toks_per_sec": round(toks_per_sec, 2),
        "peak_reserved_mib": peak_reserved,
        "peak_allocated_mib": peak_alloc,
    }


def choose_dtype(user_dtype: str) -> torch.dtype:
    """根据用户输入与硬件能力选择加载模型使用的 dtype。"""
    user_dtype = (user_dtype or "auto").lower()
    if user_dtype == "bf16":
        return torch.bfloat16
    if user_dtype in ("fp16", "float16", "half"):
        return torch.float16
    if user_dtype in ("fp32", "float32"):
        return torch.float32
    # auto
    if torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def run_suite_with_model(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    warmup: int,
    runs: int,
    backend: str,
    use_kv_cache: bool,
    device: torch.device,
    baseline_mem: Tuple[float, float],
) -> Dict[str, Any]:
    """在单模型上运行预热与多次测试，聚合性能与显存结果。"""
    # 切换注意力后端（不重载模型）
    set_attn_backend(model, backend)
    # 预热
    for _ in range(warmup):
        _ = generate_once(model, tokenizer, prompt, max_new_tokens, use_kv_cache, device)
    # 正式多次运行统计
    records: List[Dict[str, Any]] = []
    for _ in range(runs):
        rec = generate_once(model, tokenizer, prompt, max_new_tokens, use_kv_cache, device)
        records.append(rec)

    avg_elapsed = sum(r["elapsed"] for r in records) / max(1, len(records))
    avg_tps = sum(r["toks_per_sec"] for r in records) / max(1, len(records))
    max_peak_reserved = max(r["peak_reserved_mib"] for r in records)
    max_peak_alloc = max(r["peak_allocated_mib"] for r in records)
    base_reserved, base_alloc = baseline_mem
    delta_reserved = round(max(0.0, max_peak_reserved - base_reserved), 2)
    delta_alloc = round(max(0.0, max_peak_alloc - base_alloc), 2)
    return {
        "backend": backend,
        "use_kv_cache": use_kv_cache,
        "avg_elapsed": round(avg_elapsed, 4),
        "avg_toks_per_sec": round(avg_tps, 2),
        "max_peak_reserved_mib": max_peak_reserved,
        "max_peak_allocated_mib": max_peak_alloc,
        "delta_reserved_mib": delta_reserved,
        "delta_allocated_mib": delta_alloc,
        "runs": records,
    }
