#!/usr/bin/env python3
"""Regression tests for GRPO stability fixes."""

import numpy as np
import torch

from zodiacllm.rl.grpo import RewardModelWrapper, compute_orm_advantages, grpo_loss


def test_advantage_computation_stability() -> None:
    """Check stable advantage behavior under low-variance rewards.

    输入数据形状:
    - rewards: List[float], shape=[G]
    输出数据形状:
    - advantages: List[float], shape=[G]
    """
    rewards = [0.1, 0.11, 0.12, 0.13]
    advantages = compute_orm_advantages(rewards)
    assert all(abs(a) < 0.1 for a in advantages)


def test_dummy_rewards_have_variance() -> None:
    """Check dummy rewards are non-degenerate.

    输入数据形状:
    - input_ids/attention_mask: torch.Tensor, shape=[B, T]
    输出数据形状:
    - rewards: List[float], shape=[B]
    """
    rm = RewardModelWrapper(model_path=None, mode="orm")
    input_ids = torch.randint(0, 1000, (4, 20))
    attention_mask = torch.ones(4, 20)
    rewards = rm.get_rewards_orm(input_ids, attention_mask)
    assert np.std(rewards) > 0.1


def test_loss_with_extreme_advantages_is_finite() -> None:
    """Check loss remains finite with extreme advantage values.

    输入数据形状:
    - log_probs/old_log_probs/advantages: torch.Tensor, shape=[N]
    输出数据形状:
    - loss: torch.Tensor, shape=[]
    """
    log_probs = torch.randn(100) * 0.1 - 2.0
    old_log_probs = log_probs + torch.randn(100) * 0.05
    advantages = torch.tensor([100.0, -100.0, 50.0, -50.0] * 25)
    loss = grpo_loss(log_probs, old_log_probs, advantages, clip_epsilon=0.2)
    assert torch.isfinite(loss)


def test_padding_mask_example() -> None:
    """Check padding mask filters invalid positions.

    输入数据形状:
    - labels: torch.Tensor, shape=[B, T]
    输出数据形状:
    - valid_positions: torch.Tensor(bool), shape=[B, T]
    """
    pad_token_id = 50256
    labels = torch.tensor(
        [[1, 2, 3, pad_token_id, pad_token_id, pad_token_id, pad_token_id, pad_token_id, pad_token_id, pad_token_id]]
    )
    valid_positions = (labels != pad_token_id)
    assert valid_positions.sum().item() == 3
