import argparse

from zodiacllm.rl.policy_compare import score_policies


def parse_args() -> argparse.Namespace:
    """解析策略对比演示参数。"""
    p = argparse.ArgumentParser(description="Compare policy preference on two responses")
    p.add_argument("--prompt", type=str, default="如何克服拖延症？")
    p.add_argument(
        "--response_a",
        type=str,
        default="首先，分析原因；然后制定计划并设定小目标，坚持每天打卡。",
    )
    p.add_argument("--response_b", type=str, default="我不知道。也许每天写日记吧。")
    p.add_argument("--dpo_path", type=str, default="./output/dpo")
    p.add_argument("--grpo_path", type=str, default="./output/grpo")
    p.add_argument("--ppo_path", type=str, default="./output/ppo")
    p.add_argument("--max_len", type=int, default=256)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    policies = {
        "DPO": args.dpo_path,
        "GRPO": args.grpo_path,
        "PPO": args.ppo_path,
    }
    score_policies(
        policies=policies,
        prompt=args.prompt,
        response_a=args.response_a,
        response_b=args.response_b,
        max_len=args.max_len,
    )


if __name__ == "__main__":
    main()
