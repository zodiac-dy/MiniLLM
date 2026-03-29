"""蒸馏训练示例入口。"""

import argparse
import os

import torch
from contextlib import nullcontext
from torch import optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from zodiacllm.core.model.LMConfig import LMConfig
from zodiacllm.core.model.dataset import SFTDataset
from zodiacllm.core.model.tokenizer_utils import build_tokenizer
from zodiacllm.training import distillation as distill


def parse_args():
    parser = argparse.ArgumentParser(description='MiniLLM 蒸馏训练示例')
    parser.add_argument('--out_dir', type=str, default='output/distillation')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--learning_rate', type=float, default=5e-6)
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--dtype', type=str, default='float16')
    parser.add_argument('--use_wandb', action='store_true')
    parser.add_argument('--wandb_project', type=str, default='MiniLLM-Full-SFT')
    parser.add_argument('--num_workers', type=int, default=1)
    parser.add_argument('--ddp', action='store_true')
    parser.add_argument('--accumulation_steps', type=int, default=1)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--warmup_iters', type=int, default=0)
    parser.add_argument('--log_interval', type=int, default=50)
    parser.add_argument('--save_interval', type=int, default=200)
    parser.add_argument('--local_rank', type=int, default=-1)
    parser.add_argument('--data_path', type=str, default='./data/sft_data.jsonl')
    parser.add_argument('--tokenizer_dir', type=str, default='./src/zodiacllm/core/model/minillm_tokenizer')
    parser.add_argument('--trust_remote_code', action='store_true')
    parser.add_argument('--distillation_mode', type=str, default='logit', choices=['logit', 'response', 'feature', 'self'])
    parser.add_argument('--alpha', type=float, default=0.0)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--feature_layers', type=int, default=4)
    parser.add_argument('--ema_decay', type=float, default=0.999)
    parser.add_argument('--n_block', default=None, type=int)
    parser.add_argument('--repeat_layer', action='store_true')
    return parser.parse_args()


def init_distributed_mode():
    """初始化多卡训练所需的进程组状态。"""
    distill.init_distributed_mode()


def main() -> None:
    args = parse_args()
    distill.args = args

    distill.lm_config_student = LMConfig(dim=512, n_layers=8, n_block=args.n_block, max_seq_len=512, repeat_layer=args.repeat_layer)
    distill.lm_config_teacher = LMConfig(dim=768, n_layers=16, n_block=args.n_block, max_seq_len=512, repeat_layer=args.repeat_layer)
    max_seq_len = distill.lm_config_student.max_seq_len

    args.save_dir = os.path.join(args.out_dir)
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(1337)
    device_type = 'cuda' if 'cuda' in args.device else 'cpu'
    args.wandb_run_name = f'MiniLLM-Dist-SFT-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}'

    distill.ctx = nullcontext() if device_type == 'cpu' else torch.cuda.amp.autocast()
    distill.ddp = int(os.environ.get('RANK', -1)) != -1
    distill.ddp_local_rank, distill.DEVICE = 0, 'cuda:0'
    if distill.ddp:
        init_distributed_mode()
        args.device = torch.device(distill.DEVICE)

    if args.use_wandb and (not distill.ddp or distill.ddp_local_rank == 0):
        import wandb
        wandb.init(project=args.wandb_project, name=args.wandb_run_name)
    else:
        wandb = None

    tokenizer = build_tokenizer(args.tokenizer_dir, trust_remote_code=args.trust_remote_code)
    distill.lm_config_student.vocab_size = tokenizer.vocab_size
    distill.model = distill.init_student_model(distill.lm_config_student)
    distill.teacher_model = distill.init_teacher_model(distill.lm_config_teacher)

    train_ds = SFTDataset(args.data_path, tokenizer, max_length=max_seq_len)
    train_sampler = DistributedSampler(train_ds) if distill.ddp else None
    distill.train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        pin_memory=True,
        drop_last=False,
        shuffle=False,
        num_workers=args.num_workers,
        sampler=train_sampler,
    )

    distill.scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype in ['float16', 'bfloat16']))
    distill.optimizer = optim.AdamW(distill.model.parameters(), lr=args.learning_rate)

    if distill.ddp:
        distill.model._ddp_params_and_buffers_to_ignore = {'pos_cis'}
        distill.model = DistributedDataParallel(distill.model, device_ids=[distill.ddp_local_rank])

    distill.iter_per_epoch = len(distill.train_loader)
    for epoch in range(args.epochs):
        distill.train_epoch(epoch, wandb, alpha=args.alpha, temperature=args.temperature)


if __name__ == '__main__':
    main()
