"""PPO / DPO / GRPO 可复用训练函数。

这个模块只保留算法实现，不包含 CLI、默认超参或示例数据生成逻辑。
"""

from dataclasses import dataclass
import json
from typing import List, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class BasePolicyTrainConfig:
	data_path: str
	base_model: str
	tokenizer: str
	save_path: str
	epochs: int = 1
	batch_size: int = 8
	lr: float = 2e-5
	max_seq_len: int = 128
	device: str = "cuda:0"
	log_interval: int = 10


@dataclass
class DPOTrainConfig(BasePolicyTrainConfig):
	beta: float = 1.0


@dataclass
class GRPOTrainConfig(BasePolicyTrainConfig):
	beta: float = 1.0
	alpha: float = 0.0
	rm_mode: str = "toy"
	rm_backbone: str = "gpt2"
	rm_head_path: str = "./output/reward/reward_demo_head.pth"


@dataclass
class PPOTrainConfig(BasePolicyTrainConfig):
	beta: float = 1.0
	max_new_tokens: int = 32
	clip_eps: float = 0.2
	max_grad_norm: float = 1.0


def load_pairwise(path: str) -> List[tuple[str, str, str]]:
	"""读取偏好数据，返回 (prompt, chosen, rejected)。"""
	items: List[tuple[str, str, str]] = []
	with open(path, "r", encoding="utf-8") as f:
		for line in f:
			j = json.loads(line)
			prompt = j.get("prompt", j.get("text", ""))
			chosen = j.get("chosen")
			rejected = j.get("rejected")
			if isinstance(chosen, list):
				chosen = "\n".join(
					[t.get("content", t) if isinstance(t, dict) else t for t in chosen]
				)
			if isinstance(rejected, list):
				rejected = "\n".join(
					[t.get("content", t) if isinstance(t, dict) else t for t in rejected]
				)
			if chosen is None or rejected is None:
				continue
			items.append((prompt, chosen, rejected))
	return items


def compute_seq_logp(
	model: AutoModelForCausalLM,
	input_ids: torch.Tensor,
	attention_mask: torch.Tensor,
	device: torch.device,
	detach: bool = True,
) -> torch.Tensor:
	"""计算每条序列的 token log-prob 求和。"""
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
	labels = input_ids[:, 1:].to(device)
	logp = torch.nn.functional.log_softmax(shifted_logits, dim=-1)
	token_logp = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
	return token_logp.sum(dim=1)


def _select_device(device: str) -> torch.device:
	if torch.cuda.is_available() and device.startswith("cuda"):
		return torch.device(device)
	return torch.device("cpu")


def _ensure_pad(tokenizer: AutoTokenizer) -> None:
	if tokenizer.pad_token is None:
		tokenizer.pad_token = tokenizer.eos_token or "<pad>"


def train_dpo(config: DPOTrainConfig) -> None:
	"""训练 DPO 策略并保存到 config.save_path。"""
	device = _select_device(config.device)

	tokenizer = AutoTokenizer.from_pretrained(config.tokenizer)
	_ensure_pad(tokenizer)

	policy = AutoModelForCausalLM.from_pretrained(config.base_model).to(device)
	ref = AutoModelForCausalLM.from_pretrained(config.base_model).to(device)
	ref.eval()

	dataset = load_pairwise(config.data_path)
	opt = torch.optim.AdamW(policy.parameters(), lr=config.lr)

	for epoch in range(config.epochs):
		total_loss = 0.0
		for i, (prompt, y_pos, y_neg) in enumerate(dataset):
			text_pos = f"User: {prompt}\\nAssistant: {y_pos}"
			text_neg = f"User: {prompt}\\nAssistant: {y_neg}"
			enc_pos = tokenizer(
				text_pos,
				return_tensors="pt",
				truncation=True,
				padding=True,
				max_length=config.max_seq_len,
			)
			enc_neg = tokenizer(
				text_neg,
				return_tensors="pt",
				truncation=True,
				padding=True,
				max_length=config.max_seq_len,
			)

			lp_pos = compute_seq_logp(
				policy,
				enc_pos["input_ids"],
				enc_pos["attention_mask"],
				device,
				detach=False,
			)
			lp_neg = compute_seq_logp(
				policy,
				enc_neg["input_ids"],
				enc_neg["attention_mask"],
				device,
				detach=False,
			)

			with torch.no_grad():
				lpr_pos = compute_seq_logp(
					ref,
					enc_pos["input_ids"],
					enc_pos["attention_mask"],
					device,
					detach=True,
				)
				lpr_neg = compute_seq_logp(
					ref,
					enc_neg["input_ids"],
					enc_neg["attention_mask"],
					device,
					detach=True,
				)

			diff = config.beta * ((lp_pos - lpr_pos) - (lp_neg - lpr_neg))
			loss = -torch.log(torch.sigmoid(diff) + 1e-12).mean()

			opt.zero_grad()
			loss.backward()
			opt.step()

			total_loss += loss.item()
			if (i + 1) % config.log_interval == 0:
				print(
					f"epoch={epoch} step={i + 1}/{len(dataset)} "
					f"loss={total_loss / (i + 1):.6f}"
				)

	policy.save_pretrained(config.save_path)
	tokenizer.save_pretrained(config.save_path)
	print("Saved policy (DPO) to", config.save_path)


def _toy_rewards(texts: Sequence[str], device: torch.device) -> torch.Tensor:
	rewards = []
	for t in texts:
		r = len(t.split()) / 50.0
		if any(k in t for k in ["很好", "棒", "优秀", "赞"]):
			r += 0.5
		rewards.append(r)
	return torch.tensor(rewards, dtype=torch.float32, device=device)


def _rm_rewards(
	texts: Sequence[str],
	rm_backbone: str,
	rm_head_path: str,
	max_seq_len: int,
	device: torch.device,
) -> torch.Tensor:
	from transformers import AutoModel

	rm_tok = AutoTokenizer.from_pretrained(rm_backbone)
	if getattr(rm_tok, "pad_token", None) is None:
		if getattr(rm_tok, "eos_token", None) is not None:
			rm_tok.pad_token = rm_tok.eos_token
		else:
			rm_tok.add_special_tokens({"pad_token": "<pad>"})

	rm = AutoModel.from_pretrained(rm_backbone).to(device)
	state = torch.load(rm_head_path, map_location=device)
	head = torch.nn.Linear(rm.config.hidden_size, 1).to(device)
	head.load_state_dict(state["head_state_dict"])

	enc = rm_tok(
		list(texts),
		return_tensors="pt",
		truncation=True,
		padding=True,
		max_length=max_seq_len,
	)
	out = rm(
		input_ids=enc["input_ids"].to(device),
		attention_mask=enc["attention_mask"].to(device),
		return_dict=True,
	)
	last = out.last_hidden_state
	lengths = enc["attention_mask"].sum(dim=1) - 1
	lengths = lengths.clamp(min=0)
	batch_idx = torch.arange(enc["input_ids"].size(0), device=device)
	eos_h = last[batch_idx, lengths, :]
	return head(eos_h).squeeze(-1)


def train_grpo(config: GRPOTrainConfig) -> None:
	"""训练简化版 GRPO（DPO 形式 + reward 项）。"""
	device = _select_device(config.device)

	tokenizer = AutoTokenizer.from_pretrained(config.tokenizer)
	_ensure_pad(tokenizer)

	policy = AutoModelForCausalLM.from_pretrained(config.base_model).to(device)
	ref = AutoModelForCausalLM.from_pretrained(config.base_model).to(device)
	ref.eval()

	dataset = load_pairwise(config.data_path)
	opt = torch.optim.AdamW(policy.parameters(), lr=config.lr)

	for epoch in range(config.epochs):
		total_loss = 0.0
		for i, (prompt, y_pos, y_neg) in enumerate(dataset):
			text_pos = f"User: {prompt}\\nAssistant: {y_pos}"
			text_neg = f"User: {prompt}\\nAssistant: {y_neg}"
			enc_pos = tokenizer(
				text_pos,
				return_tensors="pt",
				truncation=True,
				padding=True,
				max_length=config.max_seq_len,
			)
			enc_neg = tokenizer(
				text_neg,
				return_tensors="pt",
				truncation=True,
				padding=True,
				max_length=config.max_seq_len,
			)

			lp_pos = compute_seq_logp(
				policy,
				enc_pos["input_ids"],
				enc_pos["attention_mask"],
				device,
				detach=False,
			)
			lp_neg = compute_seq_logp(
				policy,
				enc_neg["input_ids"],
				enc_neg["attention_mask"],
				device,
				detach=False,
			)

			with torch.no_grad():
				lpr_pos = compute_seq_logp(
					ref,
					enc_pos["input_ids"],
					enc_pos["attention_mask"],
					device,
					detach=True,
				)
				lpr_neg = compute_seq_logp(
					ref,
					enc_neg["input_ids"],
					enc_neg["attention_mask"],
					device,
					detach=True,
				)

			if config.rm_mode == "rm" and config.rm_head_path:
				rewards = _rm_rewards(
					[text_pos, text_neg],
					rm_backbone=config.rm_backbone,
					rm_head_path=config.rm_head_path,
					max_seq_len=config.max_seq_len,
					device=device,
				)
			else:
				rewards = _toy_rewards([text_pos, text_neg], device=device)

			f_pos = lp_pos - lpr_pos + config.alpha * rewards[0]
			f_neg = lp_neg - lpr_neg + config.alpha * rewards[1]

			diff = config.beta * (f_pos - f_neg)
			loss = -torch.log(torch.sigmoid(diff) + 1e-12).mean()

			opt.zero_grad()
			loss.backward()
			opt.step()

			total_loss += loss.item()
			if (i + 1) % config.log_interval == 0:
				print(
					f"epoch={epoch} step={i + 1}/{len(dataset)} "
					f"loss={total_loss / (i + 1):.6f}"
				)

	policy.save_pretrained(config.save_path)
	tokenizer.save_pretrained(config.save_path)
	print("Saved policy (GRPO) to", config.save_path)


def train_ppo(config: PPOTrainConfig) -> None:
	"""训练教学版 PPO（采样 + clip + KL penalty）。"""
	device = _select_device(config.device)

	tokenizer = AutoTokenizer.from_pretrained(config.tokenizer)
	_ensure_pad(tokenizer)

	policy = AutoModelForCausalLM.from_pretrained(config.base_model).to(device)
	ref = AutoModelForCausalLM.from_pretrained(config.base_model).to(device)
	ref.eval()

	items = load_pairwise(config.data_path)
	prompts = [p for p, _, _ in items]

	opt = torch.optim.AdamW(policy.parameters(), lr=config.lr)

	import random

	for epoch in range(config.epochs):
		random.shuffle(prompts)
		for i in range(0, len(prompts), config.batch_size):
			batch_prompts = prompts[i : i + config.batch_size]
			enc = tokenizer(
				batch_prompts,
				return_tensors="pt",
				padding=True,
				truncation=True,
				max_length=config.max_seq_len,
			)
			input_ids = enc["input_ids"].to(device)
			att = enc["attention_mask"].to(device)
			gen = policy.generate(
				input_ids=input_ids,
				attention_mask=att,
				max_new_tokens=config.max_new_tokens,
				do_sample=True,
				top_k=50,
				pad_token_id=tokenizer.eos_token_id,
			)
			texts = [tokenizer.decode(g, skip_special_tokens=True) for g in gen]

			enc_full = tokenizer(
				texts,
				return_tensors="pt",
				padding=True,
				truncation=True,
				max_length=config.max_seq_len,
			)
			input_ids_full = enc_full["input_ids"]
			att_full = enc_full["attention_mask"]

			logp = compute_seq_logp(
				policy,
				input_ids_full,
				att_full,
				device,
				detach=False,
			)
			with torch.no_grad():
				logp_ref = compute_seq_logp(
					ref,
					input_ids_full,
					att_full,
					device,
					detach=True,
				)
				logp_old = logp.detach().clone()

			rewards = _toy_rewards(texts, device=device)
			advantages = rewards - rewards.mean()
			advantages = (advantages - advantages.mean()) / (
				advantages.std(unbiased=False) + 1e-8
			)

			ratios = torch.exp(logp - logp_old)
			surr1 = ratios * advantages
			surr2 = torch.clamp(
				ratios,
				1.0 - config.clip_eps,
				1.0 + config.clip_eps,
			) * advantages
			pg_loss = -torch.min(surr1, surr2).mean()

			kl = (logp - logp_ref).mean()
			loss = pg_loss + config.beta * kl

			opt.zero_grad()
			loss.backward()
			torch.nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
			opt.step()

			print(
				f"epoch={epoch} loss={loss.item():.4f} "
				f"pg={pg_loss.item():.4f} kl={kl.item():.4f} "
				f"mean_r={rewards.mean().item():.4f}"
			)

	policy.save_pretrained(config.save_path)
	tokenizer.save_pretrained(config.save_path)
	print("Saved policy (PPO) to", config.save_path)

