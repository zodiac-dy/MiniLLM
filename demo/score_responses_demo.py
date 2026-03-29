import argparse
import os

import torch
from transformers import AutoModel, AutoTokenizer


def build_arg_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器，支持手动指定 reward head 文件。"""
    parser = argparse.ArgumentParser(
        description="Score two responses using saved reward head"
    )
    parser.add_argument(
        "--head_file",
        type=str,
        default=None,
        help=(
            "path to head checkpoint (.pth). If not provided, "
            "prefer reward_demo_head_best.pth then reward_demo_head.pth"
        ),
    )
    return parser


def resolve_head_path(head_file: str | None) -> str:
    """按优先级解析 reward head 路径，便于直接运行演示脚本。"""
    default_dir = "./output/reward"
    preferred_best = os.path.join(default_dir, "reward_demo_head_best.pth")
    preferred = os.path.join(default_dir, "reward_demo_head.pth")
    if head_file:
        return head_file
    if os.path.exists(preferred_best):
        return preferred_best
    return preferred


def create_scorer(head_path: str):
    """
    加载 tokenizer/backbone/reward head，返回可复用的打分函数。

    这里使用序列最后一个有效 token 的 hidden state 做回归打分，
    与训练 reward head 时常见的 EOS pooling 方式保持一致。
    """
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    fallback_backbone = "gpt2"
    max_seq_len = 256

    state = torch.load(head_path, map_location=device)
    backbone_name = state.get("backbone_name", fallback_backbone)
    print("Using reward backbone:", backbone_name)

    tokenizer = AutoTokenizer.from_pretrained(backbone_name)
    if tokenizer.pad_token is None:
        # 先复用 eos 作为 pad，避免因新增 token 导致 embedding resize。
        if getattr(tokenizer, "eos_token", None) is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<pad>"})

    backbone = AutoModel.from_pretrained(backbone_name).to(device)
    hidden_size = backbone.config.hidden_size

    head = torch.nn.Linear(hidden_size, 1).to(device)
    head.load_state_dict(state["head_state_dict"])
    head.eval()
    backbone.eval()

    def score(prompt: str, response: str) -> float:
        """对一组 prompt/response 计算 reward 分数。"""
        text = f"User: {prompt}\nAssistant: {response}"
        enc = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=max_seq_len,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        with torch.no_grad():
            out = backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
            )
            last_hidden = out.last_hidden_state
            lengths = attention_mask.sum(dim=1) - 1
            lengths = lengths.clamp(min=0)
            idx = torch.arange(input_ids.size(0), device=device)
            eos_h = last_hidden[idx, lengths, :]
            return head(eos_h).squeeze(-1).item()

    return score


def main() -> None:
    """演示 reward model 对两个候选回复的偏好比较。"""
    parser = build_arg_parser()
    args = parser.parse_args()
    head_path = resolve_head_path(args.head_file)
    score = create_scorer(head_path)

    prompt = "如何克服拖延症？"
    response_a = "首先，分析原因；然后制定计划并设定小目标，坚持每天打卡。"
    response_b = "我不知道。也许每天写日记吧。"

    score_a = score(prompt, response_a)
    score_b = score(prompt, response_b)

    print("Prompt:", prompt)
    print("Response A:", response_a)
    print("Score A:", score_a)
    print("Response B:", response_b)
    print("Score B:", score_b)

    if score_a > score_b:
        print("=> Reward model prefers Response A")
    elif score_b > score_a:
        print("=> Reward model prefers Response B")
    else:
        print("=> Scores equal")


if __name__ == "__main__":
    main()
