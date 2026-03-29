"""MoE 路由策略演示：比较不同 routing 与辅助损失下的专家分配均衡性。"""

import argparse
import os

import numpy as np
import torch

from zodiacllm.moe.moe_routing import MoEModel, selection_onehot


def imbalance_metrics(p: np.ndarray):
    """计算不均衡指标：Gini、HHI、最大最小比。"""
    n = len(p)
    diff_sum = 0.0
    for i in range(n):
        diff_sum += np.abs(p[i] - p).sum()
    gini = diff_sum / (2 * n * p.sum() + 1e-12)
    hhi = np.square(p).sum()
    max_min_ratio = (p.max() / (p.min() + 1e-12)) if p.min() > 0 else np.inf
    return gini, hhi, max_min_ratio


def main() -> None:
    parser = argparse.ArgumentParser(description='MoE routing demo with expert selection counts')
    parser.add_argument('--steps', type=int, default=500, help='训练步数')
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--seq', type=int, default=16)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--experts', type=int, default=8)
    parser.add_argument('--k', type=int, default=2, help='top-k 或 expert_choice 的 k')
    parser.add_argument('--out', type=str, default='moe_expert_balance_counts.png')
    parser.add_argument('--temperature', type=float, default=1.0, help='softmax 温度 (<1 更尖锐, >1 更平滑)')
    parser.add_argument('--gate_lr_scale', type=float, default=1.0, help='仅对 gating 参数的学习率放大倍数')
    parser.add_argument('--init_bias_boost', type=float, default=0.0, help='在无均衡损失(aux=0)时对第0号专家 bias 增强, 制造失衡种子')
    parser.add_argument('--print_first_steps', type=int, default=5, help='打印前若干步的分布以观察早期坍缩')
    args = parser.parse_args()

    torch.manual_seed(42)
    batch, seq, hidden = args.batch, args.seq, args.hidden
    n_experts = args.experts
    steps = args.steps
    k = args.k
    x = torch.randn(batch, seq, hidden)

    stats_summary = {}
    total_token_selections_per_step = {
        'softmax_topk': batch * seq * k,
        'expert_choice': batch * seq * k,
        'switch': batch * seq,
        'sinkhorn': batch * seq,
    }

    for routing in ['softmax_topk', 'switch', 'sinkhorn', 'expert_choice']:
        for aux in [0.0, 0.1]:
            model = MoEModel(n_experts=n_experts, routing=routing, k=k, aux_loss_alpha=aux, temperature=args.temperature)
            if aux == 0.0 and args.init_bias_boost != 0.0:
                with torch.no_grad():
                    model.gate.gate.bias.data[0] += args.init_bias_boost

            base_lr = 1e-3
            gate_params = list(model.gate.parameters())
            other_params = [p for n, p in model.named_parameters() if not n.startswith('gate.')]
            optimizer = torch.optim.Adam([
                {'params': other_params, 'lr': base_lr},
                {'params': gate_params, 'lr': base_lr * args.gate_lr_scale},
            ])

            freq_history = []
            cumulative_counts = np.zeros(n_experts, dtype=np.int64)

            for step in range(steps):
                out, aux_loss, mask = model(x)
                loss = out.pow(2).mean() + aux_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                onehot = selection_onehot(mask, routing=model.gate.routing, k=model.gate.k)
                counts = onehot.sum(dim=(0, 1)).to(dtype=torch.int64).cpu().numpy()
                cumulative_counts += counts

                total_sel = total_token_selections_per_step[routing]
                freq = counts / total_sel
                freq_history.append(freq)

            freq_history = np.stack(freq_history)
            final_freq = freq_history[-1]
            mean = final_freq.mean()
            std = final_freq.std()
            gini, hhi, mmr = imbalance_metrics(final_freq)
            stats_summary[(routing, aux)] = (final_freq, mean, std, cumulative_counts.copy(), gini, hhi, mmr)

            print(f'Routing={routing}, Aux={aux}:')
            print(f'  最后一步频率={final_freq}')
            print(f'  累计计数(cumulative)={cumulative_counts}')
            print(f'  每步token选择总数={total_token_selections_per_step[routing]} (用于频率归一化)')
            print(f'  均值={mean:.4f}, 方差={std:.4f}, min={final_freq.min():.4f}, max={final_freq.max():.4f}')
            print(f'  Gini={gini:.4f}, HHI={hhi:.4f}, Max/Min={mmr:.2f}')

            if args.print_first_steps > 0:
                preview = freq_history[:args.print_first_steps]
                print(f'前{args.print_first_steps}步频率片段:')
                for sidx, pf in enumerate(preview):
                    print(f'step{sidx}: {pf}')

    import matplotlib.pyplot as plt

    plt.figure(figsize=(14, 8))
    colors = {0.0: 'tab:blue', 0.1: 'tab:orange'}
    for i, routing in enumerate(['softmax_topk', 'switch', 'sinkhorn', 'expert_choice']):
        for j, aux in enumerate([0.0, 0.1]):
            final_freq, mean, std, cumulative_counts, gini, hhi, mmr = stats_summary[(routing, aux)]
            variance = std ** 2
            plt.subplot(4, 4, i * 4 + j + 1)
            plt.bar(np.arange(n_experts), final_freq, color=colors[aux], alpha=0.75)
            plt.title(f'{routing}\naux={aux} freq\nstd={std:.3f} var={variance:.4f}\nG={gini:.3f} H={hhi:.3f}')
            plt.ylim(0, 1)
            if i == 3:
                plt.xlabel('Expert')
            if j == 0:
                plt.ylabel('Freq (last step)')

            plt.subplot(4, 4, i * 4 + j + 3)
            plt.bar(np.arange(n_experts), cumulative_counts, color=colors[aux], alpha=0.75)
            total_sel_all_steps = total_token_selections_per_step[routing] * steps
            plt.title(f'{routing}\naux={aux} counts\nΣ={cumulative_counts.sum()}/{total_sel_all_steps}\nMax/Min={mmr:.1f}')
            if i == 3:
                plt.xlabel('Expert')
            if j == 0:
                plt.ylabel('Cumulative Count')

    plt.tight_layout()
    out_dir = os.path.dirname(__file__)
    out_path = os.path.join(out_dir, args.out)
    plt.savefig(out_path)
    print(f'已保存专家分布对比图(频率+累计计数): {out_path}')


if __name__ == '__main__':
    main()
