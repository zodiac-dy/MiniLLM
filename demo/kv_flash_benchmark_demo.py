import argparse
import csv
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from zodiacllm.inference.kv_flash_benchmark import (
    choose_dtype,
    generate_once,
    get_peak_allocated_mib_all,
    get_peak_reserved_mib_all,
    reset_cuda_peak_stats_all,
    run_suite_with_model,
    set_attn_backend,
)


def parse_args() -> argparse.Namespace:
    """解析命令行参数，返回 benchmark demo 运行配置。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="HF model id, e.g., facebook/opt-1.3b")
    parser.add_argument("--prompt", type=str, default="Hello, my name is")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out", type=str, default="output/kv_flash_benchmark")
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "bf16", "fp16", "fp32", "float16", "float32"],
        help="Model dtype. auto=> bf16 if supported else fp16 (GPU) else fp32",
    )
    parser.add_argument("--auto_recover_fp32", action="store_true", help="遇到浮点异常时自动切换到 fp32 重试（仍在 GPU 上）")
    parser.add_argument("--prompt_tokens", type=int, default=0, help="若>0，则生成一个近似此长度的合成长prompt，覆盖 --prompt")
    parser.add_argument("--only_backends", type=str, default="default,sdpa,flash_attn", help="逗号分隔，可选 default,sdpa,flash_attn")
    parser.add_argument("--tp", type=str, default="auto", choices=["auto", "none", "balanced", "greedy"], help="多GPU策略：auto/balanced 为权重分片；none 仅用 1 卡；greedy 表示每卡一整份模型以提升吞吐（高显存占用）")
    parser.add_argument("--gpu_mem_fraction", type=float, default=0.85, help="为每块GPU预留的内存占比上限，用于 device_map 分片时构造 max_memory")
    parser.add_argument("--concurrency", type=int, default=0, help="greedy 模式下的并发度（默认=GPU 数量）")
    return parser.parse_args()


def build_suites(only_backends: str) -> List[tuple[str, bool]]:
    """根据后端白名单构造待测试组合（后端, 是否启用 KV Cache）。"""
    allowed = {s.strip() for s in only_backends.split(",") if s.strip()}
    suites: List[tuple[str, bool]] = []
    if "default" in allowed:
        suites.append(("default", False))
        suites.append(("default", True))
    if "sdpa" in allowed:
        suites.append(("sdpa", True))
    if "flash_attn" in allowed:
        suites.append(("flash_attn", True))
    return suites


def build_prompt(prompt: str, prompt_tokens: int) -> str:
    """构建输入 prompt；可按目标 token 数生成近似长提示。"""
    if prompt_tokens <= 0:
        return prompt
    # 生成一个由简单词重复组成的长提示
    unit = "The quick brown fox jumps over the lazy dog. "
    text = (unit * ((prompt_tokens // 9) + 1))[: prompt_tokens * 2]
    return text


def load_models(args: argparse.Namespace, dtype: torch.dtype):
    """按参数加载 tokenizer 与模型（单卡/分片/多副本 greedy）。"""
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, trust_remote_code=True)
    model = None
    models = None

    if torch.cuda.is_available():
        n_gpus = torch.cuda.device_count()
        if args.tp == "greedy" and n_gpus > 1:
            models = []
            conc = args.concurrency if args.concurrency > 0 else n_gpus
            print(f"[info] Greedy DP mode: replicate model on {n_gpus} GPUs, concurrency={conc}")
            for i in range(n_gpus):
                print(f"  loading replica on cuda:{i} ...")
                m = AutoModelForCausalLM.from_pretrained(
                    args.model,
                    dtype=dtype,
                    device_map={"": i},
                    low_cpu_mem_usage=True,
                    trust_remote_code=True,
                )
                models.append(m)
        else:
            device_map = None
            max_memory = None
            if args.tp != "none" and n_gpus > 1:
                device_map = "auto" if args.tp == "auto" else "balanced"
                max_memory = {}
                for i in range(n_gpus):
                    props = torch.cuda.get_device_properties(i)
                    total = props.total_memory
                    allow = int(total * max(0.1, min(args.gpu_mem_fraction, 0.95)))
                    max_memory[i] = allow
                print(f"[info] Detected {n_gpus} GPUs; using tensor-parallel device_map={device_map}, gpu_mem_fraction={args.gpu_mem_fraction}")
            else:
                device_map = {"": 0}
                print("[info] Using single GPU (device 0). Set --tp auto/greedy to enable multi-GPU.")

            model = AutoModelForCausalLM.from_pretrained(
                args.model,
                dtype=dtype,
                device_map=device_map,
                max_memory=max_memory,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
            )
    else:
        print("[info] CUDA not available; running on CPU.")
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=dtype,
            device_map=None,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )

    return tokenizer, model, models


def run_dp_greedy(
    models_list,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    runs: int,
    baseline_mem,
    backend: str,
    use_kv: bool,
) -> Dict[str, Any]:
    """在 greedy 多副本模式下并发生成，汇总整体吞吐与显存统计。"""
    for m in models_list:
        set_attn_backend(m, backend)

    def run_one(m):
        """在单个模型副本上执行一次生成。"""
        dev = next(m.parameters()).device
        return generate_once(m, tokenizer, prompt, max_new_tokens, use_kv, dev)

    with ThreadPoolExecutor(max_workers=len(models_list)) as ex:
        _ = list(ex.map(run_one, models_list))

    records = []
    for _ in range(runs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=len(models_list)) as ex:
            outs = list(ex.map(run_one, models_list))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.time()

        total_tokens = sum(o["new_tokens"] for o in outs)
        elapsed = max(1e-6, t1 - t0)
        agg_tps = total_tokens / elapsed
        peak_reserved = get_peak_reserved_mib_all()
        peak_alloc = get_peak_allocated_mib_all()
        rec = {
            "new_tokens": int(total_tokens),
            "elapsed": round(elapsed, 4),
            "toks_per_sec": round(agg_tps, 2),
            "peak_reserved_mib": peak_reserved,
            "peak_allocated_mib": peak_alloc,
        }
        records.append(rec)

    avg_elapsed = sum(r["elapsed"] for r in records) / max(1, len(records))
    avg_tps = sum(r["toks_per_sec"] for r in records) / max(1, len(records))
    max_peak_reserved = max(r["peak_reserved_mib"] for r in records)
    max_peak_alloc = max(r["peak_allocated_mib"] for r in records)
    delta_reserved = round(max(0.0, max_peak_reserved - baseline_mem[0]), 2)
    delta_alloc = round(max(0.0, max_peak_alloc - baseline_mem[1]), 2)
    return {
        "backend": backend,
        "use_kv_cache": use_kv,
        "replicated": True,
        "avg_elapsed": round(avg_elapsed, 4),
        "avg_toks_per_sec": round(avg_tps, 2),
        "max_peak_reserved_mib": max_peak_reserved,
        "max_peak_allocated_mib": max_peak_alloc,
        "delta_reserved_mib": delta_reserved,
        "delta_allocated_mib": delta_alloc,
        "runs": records,
    }


def save_outputs(out_dir: str, all_results: List[Dict[str, Any]]) -> None:
    """将结果保存为 JSON/CSV，并尝试绘制对比图。"""
    os.makedirs(out_dir, exist_ok=True)

    json_path = os.path.join(out_dir, "results.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)

    csv_path = os.path.join(out_dir, "results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "backend",
            "use_kv_cache",
            "replicated",
            "avg_elapsed",
            "avg_toks_per_sec",
            "max_peak_reserved_mib",
            "max_peak_allocated_mib",
            "delta_reserved_mib",
            "delta_allocated_mib",
        ])
        for r in all_results:
            writer.writerow([
                r["backend"],
                r["use_kv_cache"],
                r.get("replicated", False),
                r["avg_elapsed"],
                r["avg_toks_per_sec"],
                r["max_peak_reserved_mib"],
                r["max_peak_allocated_mib"],
                r["delta_reserved_mib"],
                r["delta_allocated_mib"],
            ])

    try:
        import matplotlib.pyplot as plt

        labels = [f"{r['backend']}{' [DP]' if r.get('replicated', False) else ''}\nKV={r['use_kv_cache']}" for r in all_results]
        tps = [r["avg_toks_per_sec"] for r in all_results]
        mem = [r["delta_reserved_mib"] for r in all_results]

        fig, axs = plt.subplots(1, 2, figsize=(10, 4))
        axs[0].bar(labels, tps, color="tab:blue")
        axs[0].set_title("Tokens/sec (higher is better)")
        axs[0].set_ylabel("tok/s")
        axs[1].bar(labels, mem, color="tab:orange")
        axs[1].set_title("Extra reserved MiB over baseline (lower is better)")
        axs[1].set_ylabel("MiB")
        plt.tight_layout()
        fig_path = os.path.join(out_dir, "results.png")
        plt.savefig(fig_path)
        print(f"Saved plot to {fig_path}")
    except Exception as e:
        print(f"[warn] plotting failed: {e}")

    print(f"Saved json to {json_path}\\nSaved csv to {csv_path}")


def main() -> None:
    """程序入口：执行加载、测试、异常恢复与结果落盘全流程。"""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    suites = build_suites(args.only_backends)
    prompt = build_prompt(args.prompt, args.prompt_tokens)
    dtype = choose_dtype(args.dtype)

    tokenizer, model, models = load_models(args, dtype)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        reset_cuda_peak_stats_all()
        base_reserved = get_peak_reserved_mib_all()
        base_alloc = get_peak_allocated_mib_all()
    else:
        base_reserved = base_alloc = 0.0
    baseline_mem = (base_reserved, base_alloc)

    all_results: List[Dict[str, Any]] = []
    if models is not None:
        for backend, use_kv in suites:
            print(f"\\n=== Running [DP Greedy] backend={backend}, use_kv_cache={use_kv} ===")
            try:
                res = run_dp_greedy(models, tokenizer, prompt, args.max_new_tokens, args.runs, baseline_mem, backend, use_kv)
                all_results.append(res)
                print(json.dumps(res, indent=2))
            except Exception as e:
                print(f"[skip] DP greedy backend={backend} error: {e}")
    else:
        for backend, use_kv in suites:
            print(f"\\n=== Running backend={backend}, use_kv_cache={use_kv} ===")
            try:
                res = run_suite_with_model(
                    model,
                    tokenizer,
                    prompt,
                    args.max_new_tokens,
                    args.warmup,
                    args.runs,
                    backend,
                    use_kv,
                    device,
                    baseline_mem,
                )
                res["replicated"] = False
                all_results.append(res)
                print(json.dumps(res, indent=2))
            except RuntimeError as e:
                msg = str(e)
                print(f"[error] backend={backend} RuntimeError: {msg}")
                if args.auto_recover_fp32 and ("Floating point" in msg or "floating point" in msg) and torch.cuda.is_available():
                    try:
                        print("[recover] Switching model to fp32 and retrying on GPU...")
                        model.to(dtype=torch.float32)
                        res = run_suite_with_model(
                            model,
                            tokenizer,
                            prompt,
                            args.max_new_tokens,
                            args.warmup,
                            args.runs,
                            backend,
                            use_kv,
                            device,
                            baseline_mem,
                        )
                        res["replicated"] = False
                        all_results.append(res)
                        print(json.dumps(res, indent=2))
                        continue
                    except Exception as e2:
                        print(f"[recover-failed] {e2}")
                print(f"[skip] backend={backend} errored: {e}")
            except Exception as e:
                print(f"[skip] backend={backend} unexpected error: {e}")

    save_outputs(args.out, all_results)


if __name__ == "__main__":
    main()
