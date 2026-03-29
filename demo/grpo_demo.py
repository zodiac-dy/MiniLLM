import argparse
import json
import os
import sys

from zodiacllm.rl.grpo import GRPOConfig, train_grpo


def make_dummy_prompts(path: str, n: int = 50) -> None:
    """生成 GRPO 演示用 prompts。"""
    prompts = [
        "解释什么是机器学习",
        "如何学习Python编程",
        "介绍一下深度学习的基本概念",
        "什么是强化学习",
        "解释神经网络的工作原理",
        "如何优化模型性能",
        "什么是过拟合",
        "介绍一下Transformer架构",
        "解释注意力机制",
        "什么是迁移学习",
    ]

    samples = []
    for i in range(n):
        prompt = prompts[i % len(prompts)] + f" (示例 {i})"
        samples.append({"prompt": prompt})

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"Created {n} dummy prompts at {path}")


def parse_args() -> argparse.Namespace:
    """解析 GRPO 演示参数。"""
    p = argparse.ArgumentParser(description="GRPO demo")
    p.add_argument("--base_model", type=str, default="gpt2")
    p.add_argument("--tokenizer_dir", type=str, default="gpt2")
    p.add_argument("--reward_model_path", type=str, default=None)
    p.add_argument("--group_size", type=int, default=4)
    p.add_argument("--reward_mode", type=str, default="orm", choices=["orm", "prm"])
    p.add_argument("--data_path", type=str, default="./data/demo_prompts.jsonl")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--max_seq_len", type=int, default=128)
    p.add_argument("--max_gen_len", type=int, default=64)
    p.add_argument("--clip_epsilon", type=float, default=0.2)
    p.add_argument("--kl_coef", type=float, default=0.1)
    p.add_argument("--advantage_eps", type=float, default=1e-8)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--save_path", type=str, default="./output/grpo")
    p.add_argument("--log_interval", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--make_dummy", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.make_dummy and not os.path.exists(args.data_path):
        make_dummy_prompts(args.data_path, n=20)

    if not os.path.exists(args.data_path):
        print(f"Data file not found: {args.data_path}")
        print("Use --make_dummy to create demo data")
        sys.exit(1)

    config = GRPOConfig(
        base_model=args.base_model,
        tokenizer_dir=args.tokenizer_dir,
        reward_model_path=args.reward_model_path,
        group_size=args.group_size,
        reward_mode=args.reward_mode,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_seq_len=args.max_seq_len,
        max_gen_len=args.max_gen_len,
        clip_epsilon=args.clip_epsilon,
        kl_coef=args.kl_coef,
        advantage_eps=args.advantage_eps,
        device=args.device,
        save_path=args.save_path,
        log_interval=args.log_interval,
        seed=args.seed,
        data_path=args.data_path,
    )
    train_grpo(config)


if __name__ == "__main__":
    main()
