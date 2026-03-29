import argparse
import json
import os
import sys

from zodiacllm.rl.rlhf import RLHFTrainConfig, train


def make_dummy_prompts(path: str, n: int = 100) -> None:
    """生成 RLHF 演示用 prompt 数据。"""
    samples = []
    for i in range(n):
        samples.append({"prompt": f"请给出一句鼓励的话，场景编号 {i}。"})
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    """解析 RLHF 演示参数。"""
    p = argparse.ArgumentParser(description="RLHF demo")
    p.add_argument("--data_path", type=str, default="./data/demo_prompts.jsonl")
    p.add_argument("--base_model", type=str, default="distilgpt2")
    p.add_argument("--tokenizer", type=str, default="distilgpt2")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_new_tokens", type=int, default=32)
    p.add_argument("--max_seq_len", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--beta", type=float, default=0.05)
    p.add_argument("--reward_mode", type=str, default="toy", choices=["toy", "rm"])
    p.add_argument("--rm_backbone", type=str, default="gpt2")
    p.add_argument("--rm_head_path", type=str, default="./output/reward/reward_demo_head.pth")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--save_path", type=str, default="./output/policy")
    p.add_argument("--use_is", action="store_true")
    p.add_argument("--clip_ratio", type=float, default=0.2)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--make_dummy", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.make_dummy and not os.path.exists(args.data_path):
        print("Create dummy prompt file ->", args.data_path)
        make_dummy_prompts(args.data_path, n=200)

    if not os.path.exists(args.data_path):
        print("Data file not found:", args.data_path)
        print("Use --make_dummy to create a small demo dataset and retry")
        sys.exit(1)

    train(
        RLHFTrainConfig(
            data_path=args.data_path,
            base_model=args.base_model,
            tokenizer=args.tokenizer,
            save_path=args.save_path,
            epochs=args.epochs,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            max_seq_len=args.max_seq_len,
            lr=args.lr,
            beta=args.beta,
            reward_mode=args.reward_mode,
            rm_backbone=args.rm_backbone,
            rm_head_path=args.rm_head_path,
            device=args.device,
            use_is=args.use_is,
            clip_ratio=args.clip_ratio,
            max_grad_norm=args.max_grad_norm,
        )
    )


if __name__ == "__main__":
    main()
