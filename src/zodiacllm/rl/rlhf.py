"""RLHF 教学实现的可复用核心函数。

本模块不包含 argparse 和默认超参，入口逻辑应放在 demo 脚本。
"""

from dataclasses import dataclass
import json
from typing import List, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class RLHFTrainConfig:
	data_path: str
	base_model: str
	tokenizer: str
	save_path: str
	epochs: int = 1
	batch_size: int = 8
	max_new_tokens: int = 32
	max_seq_len: int = 128
	lr: float = 2e-5
	beta: float = 0.05
	reward_mode: str = "toy"
	rm_backbone: str = "gpt2"
	rm_head_path: str = "./output/reward/reward_demo_head.pth"
	device: str = "cuda:0"
	use_is: bool = False
	clip_ratio: float = 0.2
	max_grad_norm: float = 1.0


def _select_device(device: str) -> torch.device:
	if torch.cuda.is_available() and device.startswith("cuda"):
		return torch.device(device)
	return torch.device("cpu")


def _ensure_pad(tokenizer: AutoTokenizer) -> None:
	if tokenizer.pad_token is None:
		tokenizer.pad_token = tokenizer.eos_token or "<pad>"


def load_prompts(path: str) -> List[str]:
	"""加载 prompt 列表，兼容 prompt/text 两种字段。"""
	prompts: List[str] = []
	with open(path, "r", encoding="utf-8") as f:
		for line in f:
			j = json.loads(line)
			prompts.append(j.get("prompt", j.get("text", "")))
	return prompts


def compute_logprobs(
	model: AutoModelForCausalLM,
	input_ids: torch.Tensor,
	attention_mask: torch.Tensor,
	device: torch.device,
	detach: bool = True,
) -> torch.Tensor:
	"""计算每条序列在模型下的总 log-prob。"""
	if detach:
		model.eval()
		with torch.no_grad():
			outputs = model(
				input_ids=input_ids.to(device),
				attention_mask=attention_mask.to(device),
			)
			logits = outputs.logits
	else:
		outputs = model(
			input_ids=input_ids.to(device),
			attention_mask=attention_mask.to(device),
		)
		logits = outputs.logits

	shifted_logits = logits[:, :-1, :]
	shifted_labels = input_ids[:, 1:].to(device)
	log_probs = torch.nn.functional.log_softmax(shifted_logits, dim=-1)
	token_logp = log_probs.gather(-1, shifted_labels.unsqueeze(-1)).squeeze(-1)
	return token_logp.sum(dim=1)


def generate_responses(
	model: AutoModelForCausalLM,
	tokenizer: AutoTokenizer,
	prompts: Sequence[str],
	device: torch.device,
	max_new_tokens: int = 32,
	do_sample: bool = True,
	top_k: int = 50,
) -> List[str]:
	"""从 prompts 采样生成文本，返回完整解码文本。"""
	enc = tokenizer(list(prompts), return_tensors="pt", padding=True, truncation=True)
	input_ids = enc["input_ids"].to(device)
	attention_mask = enc["attention_mask"].to(device)
	gen = model.generate(
		input_ids=input_ids,
		attention_mask=attention_mask,
		do_sample=do_sample,
		top_k=top_k,
		max_new_tokens=max_new_tokens,
		pad_token_id=tokenizer.eos_token_id,
	)
	return [tokenizer.decode(g, skip_special_tokens=True) for g in gen]


def _toy_rewards(generations: Sequence[str], device: torch.device) -> torch.Tensor:
	rewards = []
	for g in generations:
		r = len(g.split()) / 50.0
		if any(k in g for k in ["很好", "棒", "优秀", "赞"]):
			r += 0.5
		rewards.append(float(r))
	return torch.tensor(rewards, dtype=torch.float32, device=device)


def _rm_rewards(
	generations: Sequence[str],
	tokenizer_name: str,
	rm_backbone: str,
	rm_head_path: str,
	max_seq_len: int,
	device: torch.device,
) -> torch.Tensor:
	from torch import nn
	from transformers import AutoModel

	tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
	_ensure_pad(tokenizer)
	rm = AutoModel.from_pretrained(rm_backbone).to(device)

	state = torch.load(rm_head_path, map_location=device)
	head = nn.Linear(rm.config.hidden_size, 1).to(device)
	head.load_state_dict(state["head_state_dict"])

	enc = tokenizer(
		list(generations),
		return_tensors="pt",
		padding=True,
		truncation=True,
		max_length=max_seq_len,
	)
	input_ids = enc["input_ids"].to(device)
	attention_mask = enc["attention_mask"].to(device)
	with torch.no_grad():
		out = rm(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
		last_hidden = out.last_hidden_state
		lengths = attention_mask.sum(dim=1) - 1
		lengths = lengths.clamp(min=0)
		batch_idx = torch.arange(input_ids.size(0), device=device)
		eos_h = last_hidden[batch_idx, lengths, :]
		return head(eos_h).squeeze(-1)


def compute_rewards_batch(
	reward_mode: str,
	generations: Sequence[str],
	config: RLHFTrainConfig,
	device: torch.device,
) -> torch.Tensor:
	"""按配置选择 toy 或 RM 奖励。"""
	if reward_mode == "toy":
		return _toy_rewards(generations, device=device)
	if reward_mode == "rm":
		return _rm_rewards(
			generations,
			tokenizer_name=config.tokenizer,
			rm_backbone=config.rm_backbone,
			rm_head_path=config.rm_head_path,
			max_seq_len=config.max_seq_len,
			device=device,
		)
	raise ValueError(f"Unknown reward_mode: {reward_mode}")


def train(config: RLHFTrainConfig) -> None:
	"""训练一个教学版 RLHF policy。"""
	device = _select_device(config.device)

	tokenizer = AutoTokenizer.from_pretrained(config.tokenizer)
	_ensure_pad(tokenizer)

	policy = AutoModelForCausalLM.from_pretrained(config.base_model).to(device)
	ref_policy = AutoModelForCausalLM.from_pretrained(config.base_model).to(device)
	ref_policy.eval()

	prompts = load_prompts(config.data_path)

	def prompt_batches(items: Sequence[str], batch_size: int):
		for i in range(0, len(items), batch_size):
			yield items[i : i + batch_size]

	optimizer = torch.optim.AdamW(policy.parameters(), lr=config.lr)
	running_baseline = 0.0
	baseline_alpha = 0.9

	for epoch in range(config.epochs):
		for batch_prompts in prompt_batches(prompts, config.batch_size):
			texts = generate_responses(
				policy,
				tokenizer,
				batch_prompts,
				device,
				max_new_tokens=config.max_new_tokens,
				do_sample=True,
				top_k=50,
			)

			enc_full = tokenizer(
				texts,
				return_tensors="pt",
				padding=True,
				truncation=True,
				max_length=config.max_seq_len,
			)
			input_ids = enc_full["input_ids"]
			attention_mask = enc_full["attention_mask"]

			logp = compute_logprobs(
				policy,
				input_ids,
				attention_mask,
				device,
				detach=False,
			)
			logp_ref = compute_logprobs(
				ref_policy,
				input_ids,
				attention_mask,
				device,
				detach=True,
			)

			rewards = compute_rewards_batch(
				config.reward_mode,
				texts,
				config,
				device,
			)

			running_baseline = (
				baseline_alpha * running_baseline
				+ (1.0 - baseline_alpha) * rewards.mean().item()
			)
			advantages = rewards - running_baseline
			advantages = (advantages - advantages.mean()) / (
				advantages.std(unbiased=False) + 1e-8
			)

			if config.use_is:
				ratios = torch.exp(logp - logp_ref)
				if config.clip_ratio > 0:
					ratios = torch.clamp(
						ratios,
						1.0 - config.clip_ratio,
						1.0 + config.clip_ratio,
					)
				pg_loss = -(ratios * advantages).mean()
			else:
				pg_loss = -(logp * advantages).mean()

			kl = (logp - logp_ref).mean()
			loss = pg_loss + config.beta * kl

			optimizer.zero_grad()
			loss.backward()
			torch.nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
			optimizer.step()

			print(
				f"epoch={epoch} loss={loss.item():.4f} "
				f"pg={pg_loss.item():.4f} kl={kl.item():.4f} "
				f"mean_reward={rewards.mean().item():.4f}"
			)

	policy.save_pretrained(config.save_path)
	tokenizer.save_pretrained(config.save_path)
	print("Saved policy to", config.save_path)

