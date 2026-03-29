import argparse
import json
import os
import sys

from zodiacllm.rl.ppo_dpo import (
    DPOTrainConfig,
    GRPOTrainConfig,
    PPOTrainConfig,
    train_dpo,
    train_grpo,
    train_ppo,
)


def make_dummy_pref(path: str, n: int = 200) -> None:
    """生成偏好对示例数据。"""
    sample = []
    for i in range(n):
        prompt = f"请给出一句鼓励的话，场景编号 {i}。"
        chosen = f"你很棒，继续努力！ (示例 {i})"
        rejected = f"嗯，好吧。 (示例 {i})"
        sample.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in sample:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    """解析 PPO/DPO/GRPO 演示参数。"""
    p = argparse.ArgumentParser(description="PPO / DPO / GRPO demo")
    p.add_argument("--method", type=str, default="dpo", choices=["dpo", "grpo", "ppo"])
    p.add_argument("--data_path", type=str, default="./data/demo_pref.jsonl")
    p.add_argument("--base_model", type=str, default="distilgpt2")
    p.add_argument("--tokenizer", type=str, default="distilgpt2")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--alpha", type=float, default=0.0)
    p.add_argument("--rm_mode", type=str, default="toy", choices=["toy", "rm"])
    p.add_argument("--rm_backbone", type=str, default="gpt2")
    p.add_argument("--rm_head_path", type=str, default="./output/reward/reward_demo_head.pth")
    p.add_argument("--save_path", type=str, default="./output/policy_compare")
    p.add_argument("--max_seq_len", type=int, default=128)
    p.add_argument("--max_new_tokens", type=int, default=32)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--make_dummy", action="store_true")
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.make_dummy and not os.path.exists(args.data_path):
        print("Create dummy preference file ->", args.data_path)
        make_dummy_pref(args.data_path, n=200)

    if not os.path.exists(args.data_path):
        print("Data file not found:", args.data_path)
        print("Use --make_dummy to create a small demo dataset and retry")
        sys.exit(1)

    if args.method == "dpo":
        train_dpo(
            DPOTrainConfig(
                data_path=args.data_path,
                base_model=args.base_model,
                tokenizer=args.tokenizer,
                save_path=args.save_path,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                max_seq_len=args.max_seq_len,
                device=args.device,
                log_interval=args.log_interval,
                beta=args.beta,
            )
        )
        return

    if args.method == "grpo":
        train_grpo(
            GRPOTrainConfig(
                data_path=args.data_path,
                base_model=args.base_model,
                tokenizer=args.tokenizer,
                save_path=args.save_path,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                max_seq_len=args.max_seq_len,
                device=args.device,
                log_interval=args.log_interval,
                beta=args.beta,
                alpha=args.alpha,
                rm_mode=args.rm_mode,
                rm_backbone=args.rm_backbone,
                rm_head_path=args.rm_head_path,
            )
        )
        return

    train_ppo(
        PPOTrainConfig(
            data_path=args.data_path,
            base_model=args.base_model,
            tokenizer=args.tokenizer,
            save_path=args.save_path,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            max_seq_len=args.max_seq_len,
            device=args.device,
            log_interval=args.log_interval,
            beta=args.beta,
            max_new_tokens=args.max_new_tokens,
            clip_eps=args.clip_eps,
            max_grad_norm=args.max_grad_norm,
        )
    )


if __name__ == "__main__":
    main()
