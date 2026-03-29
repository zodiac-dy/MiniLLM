"""GRPO 可复用训练实现（不包含 CLI 和默认超参入口）。"""

import os
import json
from typing import List, Optional
from dataclasses import dataclass


@dataclass
class GRPOConfig:
    """GRPO 训练配置。"""
    # 模型配置
    base_model: str = "gpt2"
    tokenizer_dir: str = "gpt2"
    reward_model_path: Optional[str] = None
    
    # GRPO特定参数
    group_size: int = 4  # 每个问题采样的输出数量 G
    reward_mode: str = "orm"  # "orm" 或 "prm"
    
    # 训练参数
    epochs: int = 1
    batch_size: int = 4  # 问题的batch size
    lr: float = 1e-5
    max_seq_len: int = 128
    max_gen_len: int = 64
    
    # PPO相关参数
    clip_epsilon: float = 0.2
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    kl_coef: float = 0.1  # KL散度惩罚系数
    
    # 优势函数归一化
    normalize_advantage: bool = True
    advantage_eps: float = 1e-8
    
    # 其他
    device: str = "cuda:0"
    save_path: str = "./output/grpo"
    log_interval: int = 10
    seed: int = 42
    
    # 数据路径
    data_path: str = "./data/demo_prompts.jsonl"


class PromptDataset:
    """读取 prompt 数据，兼容 prompt/question/text 字段。"""
    
    def __init__(self, path: str):
        self.prompts = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                j = json.loads(line)
                # 支持多种格式
                if 'prompt' in j:
                    self.prompts.append(j['prompt'])
                elif 'question' in j:
                    self.prompts.append(j['question'])
                elif 'text' in j:
                    self.prompts.append(j['text'])
    
    def __len__(self):
        return len(self.prompts)
    
    def __getitem__(self, idx):
        return self.prompts[idx]


def compute_orm_advantages(rewards: List[float], eps: float = 1e-8) -> List[float]:
    import torch
    r = torch.tensor(rewards, dtype=torch.float32)
    mean_r = r.mean()
    std_r = r.std()
    
    # 防止std太小导致优势值爆炸
    # 如果std太小，说明所有输出质量相近，优势值应该接近0
    if std_r < eps * 10:  # 如果标准差太小
        advantages = torch.zeros_like(r)  # 所有优势值设为0
    else:
        advantages = (r - mean_r) / (std_r + eps)
        # Clip优势值到合理范围，避免极端值
        advantages = torch.clamp(advantages, -10.0, 10.0)
    
    return advantages.tolist()



def compute_prm_advantages(
    step_rewards: List[List[float]], 
    eps: float = 1e-8
) -> List[List[float]]:
    import torch
    
    # 找到最大步数
    max_steps = max(len(rewards) for rewards in step_rewards)
    
    # 对每一步计算优势
    advantages = []
    for i, rewards in enumerate(step_rewards):
        adv_i = []
        for t, r_t in enumerate(rewards):
            # 收集所有输出在步骤t的奖励
            rewards_at_t = []
            for j, other_rewards in enumerate(step_rewards):
                if t < len(other_rewards):
                    rewards_at_t.append(other_rewards[t])
            
            # 归一化
            if len(rewards_at_t) > 1:
                r_tensor = torch.tensor(rewards_at_t, dtype=torch.float32)
                mean_r = r_tensor.mean()
                std_r = r_tensor.std()
                adv_t = (r_t - mean_r.item()) / (std_r.item() + eps)
            else:
                adv_t = 0.0
            
            adv_i.append(adv_t)
        advantages.append(adv_i)
    
    return advantages


def grpo_loss(
    log_probs: 'torch.Tensor',
    old_log_probs: 'torch.Tensor', 
    advantages: 'torch.Tensor',
    clip_epsilon: float = 0.2
) -> 'torch.Tensor':
    import torch
    
    # 计算重要性采样比率
    ratio = torch.exp(log_probs - old_log_probs)
    
    # Clipped surrogate objective
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantages
    
    # 取最小值（保守更新）
    policy_loss = -torch.min(surr1, surr2).mean()
    
    return policy_loss


def compute_kl_divergence(
    log_probs: 'torch.Tensor',
    old_log_probs: 'torch.Tensor'
) -> 'torch.Tensor':
    import torch
    kl = (torch.exp(old_log_probs) * (old_log_probs - log_probs)).mean()
    return kl


class RewardModelWrapper:
    """Reward Model包装器，支持ORM和PRM两种模式"""
    
    def __init__(self, model_path: Optional[str], mode: str = "orm", device: str = "cuda:0"):
        self.mode = mode
        self.device = device
        self.model = None
        
        if model_path and os.path.exists(model_path):
            self._load_model(model_path)
        else:
            print(f"⚠️ Reward model not found, using dummy rewards for demo")
    
    def _load_model(self, model_path: str):
        import torch
        from torch import nn
        from transformers import AutoModel
        
        # 加载checkpoint
        ckpt = torch.load(model_path, map_location='cpu')
        backbone_name = ckpt.get('backbone_name', 'gpt2')
        
        # 重建模型结构（与reward_model_demo.py一致）
        class RewardModelLocal(nn.Module):
            def __init__(self, backbone_name: str = 'gpt2'):
                super().__init__()
                self.backbone = AutoModel.from_pretrained(backbone_name)
                hidden_size = self.backbone.config.hidden_size
                self.head = nn.Linear(hidden_size, 1)
            
            def forward(self, input_ids, attention_mask):
                outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
                last_hidden = outputs.last_hidden_state
                lengths = attention_mask.sum(dim=1) - 1
                lengths = lengths.clamp(min=0)
                batch_idx = torch.arange(input_ids.size(0), device=input_ids.device)
                eos_h = last_hidden[batch_idx, lengths, :]
                score = self.head(eos_h).squeeze(-1)
                return score
        
        self.model = RewardModelLocal(backbone_name)
        self.model.head.load_state_dict(ckpt['head_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        print(f"✅ Loaded reward model from {model_path}")
    
    def get_rewards_orm(
        self, 
        input_ids: 'torch.Tensor', 
        attention_mask: 'torch.Tensor'
    ) -> List[float]:
        import torch
        import numpy as np
        
        if self.model is None:
            # Dummy rewards for demo - 使用更合理的范围和差异
            batch_size = input_ids.size(0)
            # 生成有明显差异的奖励值，范围在[-2, 2]之间
            np.random.seed(hash(input_ids.sum().item()) % 2**32)
            rewards = np.random.randn(batch_size) * 0.5  # 标准差0.5
            return rewards.tolist()
        
        with torch.no_grad():
            scores = self.model(input_ids, attention_mask)
            return scores.cpu().tolist()

    
    def get_rewards_prm(
        self,
        input_ids: 'torch.Tensor',
        attention_mask: 'torch.Tensor'
    ) -> List[List[float]]:
        import torch
        import numpy as np
        
        if self.model is None:
            # Dummy step rewards for demo - 使用更合理的值
            batch_size = input_ids.size(0)
            seq_len = input_ids.size(1)
            step_rewards = []
            np.random.seed(hash(input_ids.sum().item()) % 2**32)
            
            for i in range(batch_size):
                # 每个输出的有效长度
                valid_len = int(attention_mask[i].sum().item())
                # 生成有差异的过程奖励，范围在[-1, 1]之间
                base_reward = np.random.randn() * 0.3
                rewards_i = [base_reward + np.random.randn() * 0.1 
                            for t in range(valid_len)]
                step_rewards.append(rewards_i)
            return step_rewards

        
        # 真实PRM需要在每个token位置都计算奖励
        # 这里简化为使用最终奖励的累积
        with torch.no_grad():
            batch_size = input_ids.size(0)
            step_rewards = []
            
            for i in range(batch_size):
                valid_len = attention_mask[i].sum().item()
                # 对每个前缀计算奖励
                rewards_i = []
                for t in range(1, int(valid_len) + 1):
                    prefix_ids = input_ids[i:i+1, :t]
                    prefix_mask = attention_mask[i:i+1, :t]
                    score = self.model(prefix_ids, prefix_mask)
                    rewards_i.append(score.item())
                step_rewards.append(rewards_i)
            
            return step_rewards


def train_grpo(config: GRPOConfig):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForCausalLM
    
    # 设置随机种子
    torch.manual_seed(config.seed)
    
    device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
    print(f"🚀 Starting GRPO training with {config.reward_mode.upper()} mode")
    print(f"📊 Group size: {config.group_size}")
    print(f"🎯 Device: {device}")
    
    # 加载tokenizer和模型
    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 策略模型（要训练的模型）
    policy_model = AutoModelForCausalLM.from_pretrained(config.base_model)
    policy_model.to(device)
    
    # 参考模型（用于KL惩罚，冻结参数）
    ref_model = AutoModelForCausalLM.from_pretrained(config.base_model)
    ref_model.to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False
    
    # Reward Model
    reward_model = RewardModelWrapper(
        config.reward_model_path, 
        mode=config.reward_mode,
        device=device
    )
    
    # 优化器
    optimizer = torch.optim.AdamW(policy_model.parameters(), lr=config.lr)
    
    # 加载数据
    dataset = PromptDataset(config.data_path)
    print(f"📚 Loaded {len(dataset)} prompts")
    
    # 训练循环
    policy_model.train()
    
    for epoch in range(config.epochs):
        total_loss = 0.0
        total_policy_loss = 0.0
        total_kl = 0.0
        
        # 简单的批次迭代
        num_batches = (len(dataset) + config.batch_size - 1) // config.batch_size
        
        for batch_idx in range(num_batches):
            start_idx = batch_idx * config.batch_size
            end_idx = min(start_idx + config.batch_size, len(dataset))
            batch_prompts = [dataset[i] for i in range(start_idx, end_idx)]
            
            # ========== 第1步：组内采样 ==========
            # 对每个prompt生成G个输出
            all_outputs = []  # [(prompt, output, input_ids, attention_mask), ...]
            
            for prompt in batch_prompts:
                # 编码prompt
                prompt_text = f"User: {prompt}\nAssistant:"
                prompt_ids = tokenizer.encode(prompt_text, return_tensors='pt').to(device)
                
                # 生成G个输出
                for g in range(config.group_size):
                    with torch.no_grad():
                        output_ids = policy_model.generate(
                            prompt_ids,
                            max_new_tokens=config.max_gen_len,
                            do_sample=True,
                            temperature=0.9,
                            top_p=0.95,
                            pad_token_id=tokenizer.pad_token_id
                        )
                    
                    # 解码
                    output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
                    
                    # 准备attention mask
                    attention_mask = torch.ones_like(output_ids)
                    
                    all_outputs.append((prompt, output_text, output_ids, attention_mask))
            
            # ========== 第2步：计算奖励和优势函数 ==========
            # 按组组织输出
            groups = []
            for i in range(len(batch_prompts)):
                group_start = i * config.group_size
                group_end = group_start + config.group_size
                groups.append(all_outputs[group_start:group_end])
            
            all_advantages = []
            
            for group in groups:
                # 提取input_ids和attention_mask，需要padding到相同长度
                group_ids_list = [item[2] for item in group]
                group_masks_list = [item[3] for item in group]
                
                # 找到最大长度
                max_len = max(ids.shape[1] for ids in group_ids_list)
                
                # Padding到相同长度
                padded_ids = []
                padded_masks = []
                for ids, mask in zip(group_ids_list, group_masks_list):
                    pad_len = max_len - ids.shape[1]
                    if pad_len > 0:
                        # 右侧padding
                        ids = torch.cat([ids, torch.full((1, pad_len), tokenizer.pad_token_id, device=device)], dim=1)
                        mask = torch.cat([mask, torch.zeros((1, pad_len), device=device)], dim=1)
                    padded_ids.append(ids)
                    padded_masks.append(mask)
                
                group_ids = torch.cat(padded_ids, dim=0)
                group_masks = torch.cat(padded_masks, dim=0)
                
                if config.reward_mode == "orm":
                    # ORM模式：每个输出一个奖励
                    rewards = reward_model.get_rewards_orm(group_ids, group_masks)
                    advantages = compute_orm_advantages(rewards, config.advantage_eps)
                    # 每个输出的优势值相同（应用到所有token）
                    all_advantages.extend(advantages)
                
                else:  # PRM模式
                    # PRM模式：每个输出每步一个奖励
                    step_rewards = reward_model.get_rewards_prm(group_ids, group_masks)
                    step_advantages = compute_prm_advantages(step_rewards, config.advantage_eps)
                    all_advantages.extend(step_advantages)

            
            # ========== 第3步：计算策略损失 ==========
            policy_losses = []
            kl_divs = []
            
            for idx, (prompt, output_text, output_ids, attention_mask) in enumerate(all_outputs):
                # 当前策略的log概率
                with torch.no_grad():
                    policy_outputs = policy_model(output_ids, attention_mask=attention_mask)
                    logits = policy_outputs.logits[:, :-1, :]  # [1, seq_len-1, vocab]
                    labels = output_ids[:, 1:]  # [1, seq_len-1]
                    
                    log_probs = torch.log_softmax(logits, dim=-1)
                    token_log_probs = log_probs.gather(2, labels.unsqueeze(-1)).squeeze(-1)  # [1, seq_len-1]
                
                # 参考策略的log概率
                with torch.no_grad():
                    ref_outputs = ref_model(output_ids, attention_mask=attention_mask)
                    ref_logits = ref_outputs.logits[:, :-1, :]
                    ref_log_probs = torch.log_softmax(ref_logits, dim=-1)
                    ref_token_log_probs = ref_log_probs.gather(2, labels.unsqueeze(-1)).squeeze(-1)
                
                # 优势值
                if config.reward_mode == "orm":
                    # ORM: 所有token使用相同的优势值
                    adv = torch.tensor([all_advantages[idx]], device=device)
                    adv = adv.expand_as(token_log_probs)
                else:
                    # PRM: 每个token使用对应步骤的优势值
                    step_advs = all_advantages[idx]
                    adv = torch.tensor(step_advs, device=device).unsqueeze(0)
                    # 截断或填充到token_log_probs的长度
                    if adv.size(1) < token_log_probs.size(1):
                        pad_len = token_log_probs.size(1) - adv.size(1)
                        adv = torch.cat([adv, torch.zeros(1, pad_len, device=device)], dim=1)
                    else:
                        adv = adv[:, :token_log_probs.size(1)]
                
                # 计算GRPO损失（需要梯度）
                # 重新前向传播以获得可导的log_probs
                policy_outputs_grad = policy_model(output_ids, attention_mask=attention_mask)
                logits_grad = policy_outputs_grad.logits[:, :-1, :]
                log_probs_grad = torch.log_softmax(logits_grad, dim=-1)
                token_log_probs_grad = log_probs_grad.gather(2, labels.unsqueeze(-1)).squeeze(-1)
                
                # 创建mask：只计算非padding位置的损失
                # labels_mask: [1, seq_len-1]
                labels_mask = (labels != tokenizer.pad_token_id).float()
                
                # 应用mask
                masked_log_probs = token_log_probs_grad * labels_mask
                masked_ref_log_probs = ref_token_log_probs * labels_mask
                masked_adv = adv * labels_mask
                
                # 只选择有效位置（非padding）
                valid_positions = labels_mask.bool()
                if valid_positions.sum() > 0:
                    # GRPO loss - 只计算有效位置
                    loss = grpo_loss(
                        token_log_probs_grad[valid_positions],
                        ref_token_log_probs[valid_positions].detach(),
                        adv[valid_positions].detach(),
                        config.clip_epsilon
                    )
                    policy_losses.append(loss)
                    
                    # KL散度 - 只计算有效位置
                    kl = compute_kl_divergence(
                        token_log_probs_grad[valid_positions],
                        ref_token_log_probs[valid_positions]
                    )
                    kl_divs.append(kl)
                else:
                    # 如果没有有效位置，添加零损失
                    policy_losses.append(torch.tensor(0.0, device=device))
                    kl_divs.append(torch.tensor(0.0, device=device))

            
            # ========== 第4步：反向传播和优化 ==========
            total_policy_loss_batch = torch.stack(policy_losses).mean()
            total_kl_batch = torch.stack(kl_divs).mean()
            
            # 总损失 = 策略损失 + KL惩罚
            loss = total_policy_loss_batch + config.kl_coef * total_kl_batch
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_model.parameters(), 1.0)
            optimizer.step()
            
            # 统计
            total_loss += loss.item()
            total_policy_loss += total_policy_loss_batch.item()
            total_kl += total_kl_batch.item()
            
            # 日志
            if (batch_idx + 1) % config.log_interval == 0:
                avg_loss = total_loss / (batch_idx + 1)
                avg_policy_loss = total_policy_loss / (batch_idx + 1)
                avg_kl = total_kl / (batch_idx + 1)
                print(f"Epoch {epoch} Batch {batch_idx+1}/{num_batches} | "
                      f"Loss: {avg_loss:.4f} | "
                      f"Policy Loss: {avg_policy_loss:.4f} | "
                      f"KL: {avg_kl:.4f}")
        
        # Epoch结束
        avg_loss = total_loss / max(1, num_batches)
        avg_policy_loss = total_policy_loss / max(1, num_batches)
        avg_kl = total_kl / max(1, num_batches)
        print(f"✅ Epoch {epoch} finished | "
              f"Avg Loss: {avg_loss:.4f} | "
              f"Avg Policy Loss: {avg_policy_loss:.4f} | "
              f"Avg KL: {avg_kl:.4f}")
    
    # 保存模型
    os.makedirs(config.save_path, exist_ok=True)
    save_file = os.path.join(config.save_path, f'grpo_{config.reward_mode}_policy.pt')
    torch.save(policy_model.state_dict(), save_file)
    print(f"💾 Saved policy model to {save_file}")


