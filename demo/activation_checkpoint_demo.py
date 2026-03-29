"""
Activation Checkpoint demo 用法（项目根目录）:
  python -m demo.activation_checkpoint_demo --use_ckpt 0
  python -m demo.activation_checkpoint_demo --use_ckpt 1
注意：默认参数最大会申请16GB显存，确保你的GPU有足够空间。
可选参数示例（更大规模，对比更明显）:
  python -m demo.activation_checkpoint_demo --layers 64 --bs 4 --seq 1536 --hid 1024 --ff 4096 --use_ckpt 1
"""

import argparse
import torch
from zodiacllm.distributed.activation_checkpointing import StackedFFN, run_once


def main() -> None:
    ap = argparse.ArgumentParser()
    # 针对单张 3090 的重负载默认档位：用于放大时间与显存差异。
    ap.add_argument("--layers", type=int, default=64)
    ap.add_argument("--bs", type=int, default=4, help="batch size")
    ap.add_argument("--seq", type=int, default=1536, help="sequence length")
    ap.add_argument("--hid", type=int, default=1024, help="hidden size")
    ap.add_argument("--ff", type=int, default=4096, help="ffn inner size")
    ap.add_argument("--use_ckpt", type=int, default=0, help="0/1 是否启用激活检查点")
    args = ap.parse_args()

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0") if use_cuda else torch.device("cpu")

    # 构造输入：[bs, seq, hid]
    x = torch.randn(args.bs, args.seq, args.hid, device=device)

    model = StackedFFN(args.layers, args.hid, args.ff, use_ckpt=bool(args.use_ckpt)).to(device)
    # 预热
    with torch.no_grad():
        _ = model(x)
        if use_cuda:
            torch.cuda.synchronize()

    time_ms, peak_mb = run_once(model, x)
    print(f"device={device}, layers={args.layers}, bs={args.bs}, seq={args.seq}, hid={args.hid}, ff={args.ff}")
    print(f"use_ckpt={bool(args.use_ckpt)}")
    print(f"time  : {time_ms:.2f} ms")
    if peak_mb is not None:
        print(f"peak  : {peak_mb:.1f} MB (allocated)")
        print("注：启用检查点通常显著降低峰值显存，但会增加少量重算时间。")
    else:
        print("CPU 模式下不统计显存，仅作功能演示。")


if __name__ == "__main__":
    main()
