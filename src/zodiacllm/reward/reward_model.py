"""Reward Model 最小示例（成对偏好训练）。

本文件演示如何：
1. 从 JSONL 偏好数据构建 (chosen, rejected) 样本；
2. 基于 Hugging Face backbone + 线性头输出标量奖励；
3. 使用 pairwise ranking 目标训练奖励模型；
4. 进行简单验证并保存 reward head。

说明：该实现用于教学与快速实验，不针对大规模生产训练优化。
"""

import os
import sys
import json
import argparse
from typing import List, Dict

# 延迟导入 heavy ML 库（torch / transformers）到运行时
# 这样在未激活 conda 环境时仍可运行 `--help` 查看参数


class PreferenceDataset:
    """读取并标准化偏好数据。

    输入文件为 JSONL（每行一个样本），输出为文本对：
    - winner 文本（偏好更高的回复）
    - loser 文本（偏好更低的回复）

    支持两种常见格式：
    1) 三元组：{"prompt": "...", "chosen": "...", "rejected": "..."}
    2) 对话列表：{"chosen": [{"role":"...","content":"..."}], "rejected": [...]} 
    """

    def __init__(self, path: str, tokenizer, max_len: int = 512):
        """加载数据文件并生成 (winner_text, loser_text) 列表。

        参数：
        - path: 偏好数据 JSONL 路径
        - tokenizer: 为了接口统一保留（当前类内不直接使用）
        - max_len: 预留参数，供上层拼 batch 时使用
        """
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.items = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                j = json.loads(line)
                # 统一解析为 prompt/chosen/rejected 三元组
                if 'prompt' in j and 'chosen' in j and 'rejected' in j:
                    prompt = j['prompt']
                    chosen = j['chosen']
                    rejected = j['rejected']
                elif 'chosen' in j and 'rejected' in j:
                    # chosen/rejected 可能是对话列表，也可能是纯字符串
                    def flatten_conv(x):
                        """将对话结构压平为纯文本。

                        - list[dict|str] -> 按顺序拼接为多行文本
                        - str -> 原样返回
                        - 其他类型 -> 返回空串
                        """
                        if isinstance(x, list):
                            parts = []
                            for turn in x:
                                if isinstance(turn, dict) and 'content' in turn:
                                    parts.append(turn['content'])
                                elif isinstance(turn, str):
                                    parts.append(turn)
                            return '\n'.join(parts)
                        elif isinstance(x, str):
                            return x
                        return ''

                    chosen = flatten_conv(j['chosen'])
                    rejected = flatten_conv(j['rejected'])
                    prompt = j.get('prompt', '')
                else:
                    # 其他格式暂不处理，直接跳过无效样本
                    continue

                # 统一构造训练文本：User + Assistant
                def make_pair(p, a):
                    """将 prompt 与回答拼成单条模型输入文本。"""
                    if p:
                        return f"User: {p}\nAssistant: {a}"
                    else:
                        return f"Assistant: {a}"

                self.items.append((make_pair(prompt, chosen), make_pair(prompt, rejected)))

    def __len__(self):
        """返回样本数量。"""
        return len(self.items)

    def __getitem__(self, idx):
        """按索引返回一条 (winner_text, loser_text)。"""
        return self.items[idx]


def collate_fn(batch, tokenizer, max_len=512):
    """将样本列表编码为 winner/loser 两路张量批次。

    参数：
    - batch: [(winner_text, loser_text), ...]
    - tokenizer: Hugging Face tokenizer
    - max_len: 最大截断长度

    返回：
    - 包含 winner 与 loser 的 input_ids/attention_mask
    """
    winners, losers = zip(*batch)
    enc_w = tokenizer(list(winners), padding=True, truncation=True, max_length=max_len, return_tensors='pt')
    enc_l = tokenizer(list(losers), padding=True, truncation=True, max_length=max_len, return_tensors='pt')
    batch_out = {
        'w_input_ids': enc_w['input_ids'],
        'w_attention_mask': enc_w['attention_mask'],
        'l_input_ids': enc_l['input_ids'],
        'l_attention_mask': enc_l['attention_mask'],
    }
    return batch_out



def pairwise_loss(r_w, r_l, torch):
    """计算 pairwise ranking loss：-log(sigmoid(r_w - r_l))。"""
    return -torch.log(torch.sigmoid(r_w - r_l) + 1e-12).mean()


def train(args):
    """执行奖励模型训练、验证与 checkpoint 保存流程。"""
    # 延迟导入重量级库，保证仅查看 --help 时不依赖完整训练环境
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModel

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith('cuda') else 'cpu')

    # 初始化 tokenizer（优先使用传入目录/名称）
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir or 'distilgpt2')

    # 确保 tokenizer 有 pad_token，优先复用 eos_token 以减少额外改动
    pad_added = False
    if tokenizer.pad_token is None:
        if getattr(tokenizer, 'eos_token', None) is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            # 若新增 pad token，后续需要 resize 模型词表
            tokenizer.add_special_tokens({'pad_token': '<pad>'})
            pad_added = True

    ds = PreferenceDataset(args.data_path, tokenizer, max_len=args.max_seq_len)

    # 按比例切分训练/验证集
    total = len(ds)
    val_size = int(total * args.val_split) if args.val_split > 0 else 0
    indices = list(range(total))
    import random
    random.seed(args.seed)
    random.shuffle(indices)
    val_idx = set(indices[:val_size])
    train_idx = indices[val_size:]

    def make_subset(indices_list):
        """根据索引列表构造轻量子数据集视图。"""
        class SubsetDataset:
            """仅暴露指定索引的数据集包装器。"""

            def __init__(self, ds, idxs):
                """保存原始数据集及其子集索引。"""
                self.ds = ds
                self.idxs = idxs

            def __len__(self):
                """返回子集样本数。"""
                return len(self.idxs)

            def __getitem__(self, i):
                """返回子集中第 i 条样本。"""
                return self.ds[self.idxs[i]]

        return SubsetDataset(ds, indices_list)

    train_ds = make_subset(train_idx)
    val_ds = make_subset(list(val_idx)) if val_size > 0 else None

    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                        collate_fn=lambda b: collate_fn(b, tokenizer, args.max_seq_len), num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        collate_fn=lambda b: collate_fn(b, tokenizer, args.max_seq_len), num_workers=0) if val_ds is not None else None

    # 在 train 内定义局部模型，便于延迟导入与最小示例封装
    class RewardModelLocal(nn.Module):
        """奖励模型：backbone 编码 + 单层线性打分头。"""

        def __init__(self, backbone_name: str = 'gpt2'):
            """加载 backbone 并初始化 reward head。"""
            super().__init__()
            self.backbone = AutoModel.from_pretrained(backbone_name)
            hidden_size = self.backbone.config.hidden_size
            self.head = nn.Linear(hidden_size, 1)

        def forward(self, input_ids, attention_mask):
            """输出每条输入序列的标量奖励分数。"""
            outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
            last_hidden = outputs.last_hidden_state
            lengths = attention_mask.sum(dim=1) - 1
            lengths = lengths.clamp(min=0)
            batch_idx = torch.arange(input_ids.size(0), device=input_ids.device)
            eos_h = last_hidden[batch_idx, lengths, :]
            score = self.head(eos_h).squeeze(-1)
            return score

    model = RewardModelLocal(backbone_name=args.base_model)
    model.to(device)
    # 若 tokenizer 词表发生变化，需要同步调整 backbone 的 embedding 大小
    if pad_added:
        try:
            model.backbone.resize_token_embeddings(len(tokenizer))
        except Exception:
            # 部分模型未实现该接口：给出警告并继续（可能导致尺寸不匹配）
            print('Warning: could not resize token embeddings for backbone; you may see shape mismatch')

    # 仅训练 head 时冻结 backbone
    if not args.train_backbone:
        for p in model.backbone.parameters():
            p.requires_grad = False

    optim = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)

    best_val_acc = -1.0

    model.train()
    for epoch in range(args.epochs):
        total_loss = 0.0
        model.train()
        for step, batch in enumerate(loader):
            w_ids = batch['w_input_ids'].to(device)
            w_att = batch['w_attention_mask'].to(device)
            l_ids = batch['l_input_ids'].to(device)
            l_att = batch['l_attention_mask'].to(device)

            r_w = model(w_ids, w_att)
            r_l = model(l_ids, l_att)

            # 温度缩放后的 pairwise logistic loss
            diff = (r_w - r_l) / (args.temperature + 1e-12)
            loss_rank = - torch.log(torch.sigmoid(diff) + 1e-12).mean()
            # 可选 hinge loss，用于鼓励赢家分数与输家拉开 margin
            hinge = torch.relu(args.margin - diff).mean()
            # 仅对 head 做 L2 正则，帮助分数更稳定
            l2 = 0.0
            for p in model.head.parameters():
                l2 = l2 + (p ** 2).sum()
            l2 = l2 * (args.head_l2 / (sum(p.numel() for p in model.head.parameters()) + 1e-12))

            loss = loss_rank + args.hinge_w * hinge + l2

            optim.zero_grad()
            loss.backward()
            optim.step()

            total_loss += loss.item()
            if (step + 1) % args.log_interval == 0:
                print(f"Epoch {epoch} step {step+1}/{len(loader)} loss={total_loss/(step+1):.4f}")

        avg_loss = total_loss / max(1, len(loader))
        print(f"Epoch {epoch} finished, avg loss={avg_loss:.4f}")

        # 验证集评估：统计 chosen 分数高于 rejected 的比例
        if val_loader is not None:
            model.eval()
            correct = 0
            total_v = 0
            with torch.no_grad():
                for vb in val_loader:
                    w_ids = vb['w_input_ids'].to(device)
                    w_att = vb['w_attention_mask'].to(device)
                    l_ids = vb['l_input_ids'].to(device)
                    l_att = vb['l_attention_mask'].to(device)
                    r_w = model(w_ids, w_att)
                    r_l = model(l_ids, l_att)
                    correct += (r_w > r_l).sum().item()
                    total_v += r_w.size(0)
            val_acc = correct / max(1, total_v)
            print(f"Validation acc: {val_acc:.4f} ({correct}/{total_v})")
            # 按验证准确率保存当前最优 head
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                save_path = args.save_path
                os.makedirs(save_path, exist_ok=True)
                # 确保保存时 mean(chosen - rejected) 为正，便于分数语义一致
                try:
                    # 在验证集上估计平均分差
                    mean_diff = 0.0
                    cnt = 0
                    for vb in val_loader:
                        w_ids = vb['w_input_ids'].to(device)
                        w_att = vb['w_attention_mask'].to(device)
                        l_ids = vb['l_input_ids'].to(device)
                        l_att = vb['l_attention_mask'].to(device)
                        r_w = model(w_ids, w_att)
                        r_l = model(l_ids, l_att)
                        mean_diff += (r_w - r_l).sum().item()
                        cnt += r_w.size(0)
                    mean_diff = mean_diff / max(1, cnt)
                except Exception:
                    mean_diff = None

                # 若平均分差为负，翻转 head 参数符号
                flipped = False
                if mean_diff is not None and mean_diff < 0:
                    try:
                        with torch.no_grad():
                            for p in model.head.parameters():
                                p.mul_(-1)
                        flipped = True
                    except Exception:
                        flipped = False

                torch.save({'head_state_dict': model.head.state_dict(), 'backbone_name': args.base_model}, os.path.join(save_path, 'reward_demo_head_best.pth'))
                print(f"Saved best head (val acc={val_acc:.4f}) to {save_path}/reward_demo_head_best.pth")
                if mean_diff is not None:
                    print(f"  val mean (chosen - rejected) = {mean_diff:.6f} (flipped={flipped})")

    # 最终保存轻量 checkpoint（只保存 head 与配置，避免文件过大）
    save_path = args.save_path
    os.makedirs(save_path, exist_ok=True)
    # 最终保存前再做一次分差符号检查
    mean_diff = None
    try:
        if val_loader is not None:
            chk_loader = val_loader
        else:
            chk_loader = loader
        # 抽样少量 batch 估计 mean(chosen - rejected)
        tot = 0
        ssum = 0.0
        for i, vb in enumerate(chk_loader):
            if i >= 3:
                break
            w_ids = vb['w_input_ids'].to(device)
            w_att = vb['w_attention_mask'].to(device)
            l_ids = vb['l_input_ids'].to(device)
            l_att = vb['l_attention_mask'].to(device)
            r_w = model(w_ids, w_att)
            r_l = model(l_ids, l_att)
            ssum += (r_w - r_l).sum().item()
            tot += r_w.size(0)
        mean_diff = ssum / max(1, tot)
    except Exception:
        mean_diff = None

    flipped = False
    if mean_diff is not None and mean_diff < 0:
        try:
            with torch.no_grad():
                for p in model.head.parameters():
                    p.mul_(-1)
            flipped = True
        except Exception:
            flipped = False

    torch.save({'head_state_dict': model.head.state_dict(), 'backbone_name': args.base_model}, os.path.join(save_path, 'reward_demo_head.pth'))
    print(f"Saved reward demo head to {save_path}")
    if mean_diff is not None:
        print(f"  final mean (chosen - rejected) = {mean_diff:.6f} (flipped={flipped})")


def make_dummy_dataset(path: str, n: int = 100):
    """生成一个可直接训练的最小偏好数据集。

    用于快速验证训练流程是否能跑通。
    """
    sample = []
    for i in range(n):
        prompt = f"给出一句鼓励的话，场景编号 {i}。"
        chosen = f"你很棒，继续努力！ (示例 {i})"
        rejected = f"嗯，好吧。 (示例 {i})"
        sample.append({'prompt': prompt, 'chosen': chosen, 'rejected': rejected})
    with open(path, 'w', encoding='utf-8') as f:
        for s in sample:
            f.write(json.dumps(s, ensure_ascii=False) + '\n')


def parse_args():
    """定义并解析命令行参数。"""
    p = argparse.ArgumentParser(description='Reward Model demo (pairwise)')
    p.add_argument('--data_path', type=str, default='./data/demo_pref.jsonl', help='preference dataset jsonl')
    p.add_argument('--base_model', type=str, default='gpt2', help='backbone model name')
    p.add_argument('--tokenizer_dir', type=str, default='gpt2', help='tokenizer dir or HF name')
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--max_seq_len', type=int, default=128)
    p.add_argument('--device', type=str, default='cuda:0')
    p.add_argument('--save_path', type=str, default='./output/reward')
    p.add_argument('--log_interval', type=int, default=10)
    p.add_argument('--make_dummy', action='store_true', help='如果没有数据则创建一个小的 demo 数据集')
    # Additional training hyperparameters / options
    p.add_argument('--train_backbone', type=int, default=0, help='是否训练 backbone (1) 或只训练 head (0). 默认0 (只训练 head)')
    p.add_argument('--val_split', type=float, default=0.0, help='训练/验证拆分比例 (0.0 表示不使用验证集)')
    p.add_argument('--temperature', type=float, default=1.0, help='温度缩放系数, 应用于 r_w - r_l')
    p.add_argument('--margin', type=float, default=0.0, help='hinge margin, 当 diff < margin 时产生额外损失')
    p.add_argument('--hinge_w', type=float, default=0.0, help='hinge 损失权重')
    p.add_argument('--head_l2', type=float, default=0.0, help='对 head 权重的 L2 正则化系数 (缩放后应用)')
    p.add_argument('--seed', type=int, default=42, help='随机种子，用于 train/val 划分和 shuffle')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    if args.make_dummy and not os.path.exists(args.data_path):
        print('Create dummy preference dataset ->', args.data_path)
        make_dummy_dataset(args.data_path, n=200)

    if not os.path.exists(args.data_path):
        print('Data file not found:', args.data_path)
        print('Use --make_dummy to create a small demo dataset and retry')
        sys.exit(1)

    train(args)
