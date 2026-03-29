import os
import time
import math
import warnings
from typing import List, Dict, Any

import torch
import torch.nn.functional as F
import torch.distributed as dist
from contextlib import nullcontext

from torch import nn
from torch.utils.data import DataLoader, DistributedSampler

from zodiacllm.core.model.model import MiniLLMLM

warnings.filterwarnings('ignore')

# 这些运行时对象由 demo 入口注入，方便训练逻辑保持可复用。
args = None
model = None
teacher_model = None
train_loader = None
optimizer = None
scaler = None
ctx = nullcontext()
ddp = False
ddp_local_rank = 0
DEVICE = 'cpu'
iter_per_epoch = 0
lm_config_student = None
lm_config_teacher = None


def kl_logit_distill(student_logits: torch.Tensor,
                     teacher_logits: torch.Tensor,
                     temperature: float = 1.0,
                     reduction: str = 'batchmean') -> torch.Tensor:
    """计算带温度系数的 KL 蒸馏损失。"""
    with torch.no_grad():
        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1).detach()
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    kl = F.kl_div(student_log_probs, teacher_probs, reduction=reduction)
    return (temperature ** 2) * kl


def hard_response_distill(student_logits: torch.Tensor,
                          teacher_logits: torch.Tensor,
                          reduction: str = 'mean') -> torch.Tensor:
    """使用教师模型的 argmax 结果作为硬标签进行蒸馏。"""
    with torch.no_grad():
        hard = teacher_logits.argmax(dim=-1)
    loss = F.cross_entropy(student_logits.transpose(1, 2), hard, reduction=reduction)
    return loss


class FeatureCollector:
    """在指定层上注册前向钩子，用于收集中间特征。"""
    def __init__(self, model: nn.Module, layer_indices: List[int]):
        self.model = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
        self.layer_indices = layer_indices
        self.outputs: Dict[int, torch.Tensor] = {}
        self._hooks: List[Any] = []
        layers = getattr(self.model, 'layers', None)
        assert layers is not None, '模型必须暴露 `.layers` 属性'
        for idx in layer_indices:
            assert 0 <= idx < len(layers), f'层索引 {idx} 超出范围'

            def make_hook(i):
                def hook(module, inp, out):
                    if isinstance(out, tuple):
                        self.outputs[i] = out[0].detach()
                    else:
                        self.outputs[i] = out.detach()
                return hook

            h = layers[idx].register_forward_hook(make_hook(idx))
            self._hooks.append(h)

    def clear(self):
        """清空已经缓存的中间激活值。"""
        self.outputs.clear()

    def close(self):
        """移除全部前向钩子。"""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


@torch.no_grad()
def update_ema_teacher(ema_model: nn.Module, student_model: nn.Module, decay: float) -> None:
    """根据当前学生参数更新 EMA 教师参数。"""
    sm = student_model.module if isinstance(student_model, torch.nn.parallel.DistributedDataParallel) else student_model
    for p_ema, p in zip(ema_model.parameters(), sm.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=(1.0 - decay))


def Logger(content):
    """仅在分布式训练的主进程打印日志。"""
    if not ddp or dist.get_rank() == 0:
        print(content)


def get_lr(current_step, total_steps, lr):
    """余弦学习率调度，并保留一个较小的下限。"""
    return lr / 10 + 0.5 * lr * (1 + math.cos(math.pi * current_step / total_steps))


def masked_mean(t: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """只对 mask 非零的位置求平均。"""
    mask = mask.float()
    while t.dim() > mask.dim():
        mask = mask.unsqueeze(-1)
    s = (t * mask).sum()
    d = mask.sum().clamp_min(1.0)
    return s / d


def train_epoch(epoch, wandb, alpha=0.0, temperature=1.0):
    """使用注入的全局状态完成一个训练轮次。"""
    start_time = time.time()

    if teacher_model is not None:
        teacher_model.eval()
        teacher_model.requires_grad_(False)

    for step, (X, Y, loss_mask) in enumerate(train_loader):
        X = X.to(args.device)
        Y = Y.to(args.device)
        loss_mask = loss_mask.to(args.device)
        lr = get_lr(epoch * iter_per_epoch + step, args.epochs * iter_per_epoch, args.learning_rate)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        with ctx:
            res = model(X)
            student_logits = res.logits

        teacher_logits = None
        if args.distillation_mode in {'logit', 'response', 'feature', 'self'} and teacher_model is not None:
            with torch.no_grad():
                tout = teacher_model(X)
                teacher_logits = tout.logits
                vocab_size_student = student_logits.size(-1)
                if teacher_logits.size(-1) != vocab_size_student:
                    teacher_logits = teacher_logits[..., :vocab_size_student]

        loss_mask_flat = loss_mask.view(-1)
        ce_loss = F.cross_entropy(
            student_logits.view(-1, student_logits.size(-1)),
            Y.view(-1),
            ignore_index=0,
            reduction='none'
        )
        ce_loss = torch.sum(ce_loss * loss_mask_flat) / loss_mask_flat.sum()
        if lm_config_student.use_moe:
            ce_loss += res.aux_loss

        distill_loss = torch.tensor(0.0, device=args.device)
        mode = args.distillation_mode
        if mode == 'logit' and teacher_logits is not None:
            v = min(student_logits.size(-1), teacher_logits.size(-1))
            st_flat = student_logits[..., :v].contiguous().view(-1, v)
            te_flat = teacher_logits[..., :v].contiguous().view(-1, v)
            m = (loss_mask_flat == 1)
            distill_loss = kl_logit_distill(st_flat[m], te_flat[m], temperature=temperature)
        elif mode == 'response' and teacher_logits is not None:
            v = min(student_logits.size(-1), teacher_logits.size(-1))
            with torch.no_grad():
                hard = teacher_logits[..., :v].argmax(dim=-1)
            token_ce = F.cross_entropy(
                student_logits[..., :v].contiguous().view(-1, v),
                hard.view(-1),
                reduction='none'
            )
            distill_loss = torch.sum(token_ce * loss_mask_flat) / loss_mask_flat.sum()
        elif mode in {'feature', 'self'}:
            layers = select_feat_layers(
                len_layers=len(getattr(model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model, 'layers')),
                k=args.feature_layers,
            )
            stu_fc = FeatureCollector(model, layers)
            tea_fc = FeatureCollector(teacher_model if teacher_model is not None else model, layers)
            with torch.no_grad():
                _ = teacher_model(X) if teacher_model is not None else model(X)
            _ = model(X)
            feat_loss = 0.0
            for li in layers:
                s = stu_fc.outputs[li]
                t = tea_fc.outputs[li]
                if s.size(-1) != t.size(-1):
                    t = feature_project(t, t.size(-1), s.size(-1))
                feat_loss = feat_loss + masked_mean(F.mse_loss(s, t, reduction='none'), loss_mask)
            distill_loss = feat_loss / max(1, len(layers))
            stu_fc.close()
            tea_fc.close()

        if teacher_model is None and mode != 'self':
            loss = ce_loss
        else:
            loss = alpha * ce_loss + (1 - alpha) * distill_loss

        scaler.scale(loss).backward()

        if (step + 1) % args.accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            if args.distillation_mode == 'self' and teacher_model is not None:
                update_ema_teacher(teacher_model, model, decay=args.ema_decay)

        if step % args.log_interval == 0:
            spend_time = time.time() - start_time
            Logger(
                'Epoch:[{}/{}]({}/{}) loss:{:.4f} lr:{:.12f} epoch_Time:{}min:'.format(
                    epoch,
                    args.epochs - 1,
                    step,
                    iter_per_epoch,
                    loss.item(),
                    optimizer.param_groups[-1]['lr'],
                    spend_time / (step + 1) * iter_per_epoch // 60 - spend_time // 60,
                )
            )

        if (wandb is not None) and (not ddp or dist.get_rank() == 0):
            wandb.log({
                'loss': loss.item(),
                'ce_loss': ce_loss.item(),
                'distill_loss': distill_loss.item() if (teacher_model is not None or args.distillation_mode == 'self') else 0.0,
                'lr': optimizer.param_groups[-1]['lr'],
                'last-time': spend_time / (step + 1) * iter_per_epoch // 60 - spend_time // 60,
            })

        if (step + 1) % args.save_interval == 0 and (not ddp or dist.get_rank() == 0):
            model.eval()
            moe_path = '_moe' if lm_config_student.use_moe else ''
            ckp = f'{args.save_dir}/full_dist_{lm_config_student.dim}{moe_path}.pth'
            state_dict = model.module.state_dict() if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model.state_dict()
            torch.save(state_dict, ckp)
            model.train()


def init_student_model(lm_config):
    """加载学生模型权重并移动到目标设备。"""
    model = MiniLLMLM(lm_config)
    moe_path = '_moe' if lm_config.use_moe else ''
    ckp = f'./output/full_sft_{lm_config.dim}{moe_path}.pth'
    state_dict = torch.load(ckp, map_location=args.device)
    model.load_state_dict(state_dict, strict=False)
    Logger(f'学生模型(LLM)总参数量：{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f} 百万')
    model = model.to(args.device)
    Logger(model)
    return model


def init_teacher_model(lm_config):
    """构造教师模型；自蒸馏时则从学生参数拷贝一份 EMA 教师。"""
    if args.distillation_mode == 'self':
        Logger('使用 EMA 自蒸馏教师（初始化为学生模型权重）')
        ema = MiniLLMLM(lm_config_student)
        sd = model.module.state_dict() if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model.state_dict()
        ema.load_state_dict(sd, strict=True)
        for p in ema.parameters():
            p.requires_grad_(False)
        ema.eval().to(args.device)
        return ema

    model_t = MiniLLMLM(lm_config)
    moe_path = '_moe' if lm_config.use_moe else ''
    ckp = f'./output/full_sft_{lm_config.dim}{moe_path}.pth'
    state_dict = torch.load(ckp, map_location=args.device)
    model_t.load_state_dict(state_dict, strict=False)
    Logger(f'教师模型(LLM)总参数量：{sum(p.numel() for p in model_t.parameters() if p.requires_grad) / 1e6:.3f} 百万')
    model_t = model_t.to(args.device)
    Logger(model_t)
    return model_t


def feature_project(x: torch.Tensor, in_dim: int, out_dim: int) -> torch.Tensor:
    """使用确定性的随机矩阵把特征投影到新维度。"""
    if in_dim == out_dim:
        return x
    device = x.device
    with torch.no_grad():
        torch.manual_seed(in_dim * 1000003 + out_dim)
        W = torch.randn(in_dim, out_dim, dtype=x.dtype, device=device)
        W = F.normalize(W, dim=0)
    return torch.matmul(x, W)


def select_feat_layers(len_layers: int, k: int) -> List[int]:
    """在整层网络中均匀挑选若干层做特征蒸馏。"""
    if k <= 0:
        return [len_layers - 1]
    if k >= len_layers:
        return list(range(len_layers))
    import numpy as np
    idx = np.linspace(0, len_layers - 1, num=k, dtype=int).tolist()
    return sorted(set(idx))


def init_distributed_mode():
    """初始化 NCCL 分布式训练状态。"""
    if not ddp:
        return
    global ddp_local_rank, DEVICE 

    dist.init_process_group(backend='nccl')
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    DEVICE = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(DEVICE)
