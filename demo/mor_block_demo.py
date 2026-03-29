"""MoR 模块演示：观察递归步路由对 token 通过路径的影响。"""

import argparse
import os

import numpy as np
import torch

from zodiacllm.moe.mor_block import MoRBlock, parse_ratio_list


def main() -> None:
    parser = argparse.ArgumentParser(description='MoR (Mixture of Recursions) demo with per-step router (tokens can skip steps).')
    parser.add_argument('--steps', type=int, default=200, help='training steps')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--seq', type=int, default=12)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--nr', type=int, default=3, help='number of recursion steps')
    parser.add_argument('--routing', type=str, default='expert_choice', choices=['expert_choice', 'sigmoid_threshold'])
    parser.add_argument('--k', type=int, default=None, help='capacity per step for expert_choice')
    parser.add_argument('--cap_ratio', type=str, default='', help='comma-separated ratios per step, e.g. 1.0,0.67,0.33')
    parser.add_argument('--tau', type=float, default=0.5, help='threshold for sigmoid routing')
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--aux', type=float, default=0.1, help='balance loss weight')
    parser.add_argument('--print_examples', type=int, default=4, help='print token step paths for first N tokens')
    parser.add_argument('--out', type=str, default='mor_token_step_heatmap.png')
    args = parser.parse_args()

    torch.manual_seed(123)
    bsz, seqlen, hidden, nr = args.batch, args.seq, args.hidden, args.nr
    x = torch.randn(bsz, seqlen, hidden)

    cap_ratio = parse_ratio_list(args.cap_ratio, nr)
    model = MoRBlock(
        hidden=hidden,
        nr=nr,
        routing=args.routing,
        k=args.k,
        cap_ratio=cap_ratio,
        tau=args.tau,
        temperature=args.temperature,
        aux_loss_alpha=args.aux,
    )
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    sel_counts = torch.zeros(nr, dtype=torch.long)

    for step in range(args.steps):
        y, masks, aux = model(x)
        loss = y.pow(2).mean() + aux
        opt.zero_grad()
        loss.backward()
        opt.step()

        with torch.no_grad():
            m = masks.squeeze(-1)  # [B, NR, S]
            sel_counts += m.sum(dim=(0, 2)).to(dtype=torch.long)

        if step < 5:
            print(f'step={step} loss={loss.item():.4f} aux={aux.item():.4f}')

    print('Per-step selected token counts:', sel_counts.tolist())

    with torch.no_grad():
        _, masks, _ = model(x)
        m = masks[0].squeeze(-1)  # [NR, S] for batch 0
        for t in range(min(args.print_examples, seqlen)):
            path = [int(m[r, t].item()) for r in range(nr)]
            print(f'token@pos{t}: passes steps -> {path} (1=pass,0=skip)')

    try:
        import matplotlib.pyplot as plt

        with torch.no_grad():
            _, masks, _ = model(x)
            m = masks.mean(dim=0).squeeze(-1)  # [NR, S]
        plt.figure(figsize=(8, 4))
        plt.imshow(m.cpu().numpy(), aspect='auto', cmap='Reds', interpolation='nearest')
        plt.colorbar(label='pass ratio')
        plt.yticks(ticks=np.arange(nr), labels=[f'step {i}' for i in range(nr)])
        plt.xlabel('token position')
        plt.title(f'MoR selection heatmap ({args.routing})')
        out_dir = os.path.dirname(__file__)
        out_path = os.path.join(out_dir, args.out)
        plt.tight_layout()
        plt.savefig(out_path)
        print(f'已保存 MoR 选择热图: {out_path}')
    except Exception as e:
        print(f'可视化失败（可忽略）：{e}')


if __name__ == '__main__':
    main()
