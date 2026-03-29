"""GRPO core unit tests."""

import torch

from zodiacllm.rl.grpo import (
    RewardModelWrapper,
    compute_kl_divergence,
    compute_orm_advantages,
    compute_prm_advantages,
    grpo_loss,
)


def test_orm_advantages_zero_mean() -> None:
    """Validate normalized ORM advantages.

    输入数据形状:
    - rewards: List[float], shape=[G]
    输出数据形状:
    - advantages: List[float], shape=[G]
    """
    rewards = [1.0, 2.0, 3.0, 4.0]
    advantages = compute_orm_advantages(rewards)
    mean_adv = sum(advantages) / len(advantages)
    assert abs(mean_adv) < 1e-6


def test_prm_advantages_stepwise_centering() -> None:
    """Validate PRM advantages are centered per-step.

    输入数据形状:
    - step_rewards: List[List[float]], shape=[G][T_i]
    输出数据形状:
    - advantages: List[List[float]], shape=[G][T_i]
    """
    step_rewards = [
        [1.0, 1.5, 2.0, 2.5],
        [0.5, 1.0, 1.5],
        [1.5, 2.0, 2.5, 3.0, 3.5],
    ]
    advantages = compute_prm_advantages(step_rewards)

    max_steps = max(len(x) for x in step_rewards)
    for t in range(max_steps):
        cur = [adv[t] for adv in advantages if t < len(adv)]
        if len(cur) > 1:
            assert abs(sum(cur) / len(cur)) < 0.1


def test_grpo_loss_scalar() -> None:
    """Validate GRPO loss returns a finite scalar.

    输入数据形状:
    - log_probs/old_log_probs/advantages: torch.Tensor, shape=[B, T]
    输出数据形状:
    - loss: torch.Tensor, shape=[]
    """
    log_probs = torch.randn(4, 10)
    old_log_probs = log_probs + torch.randn(4, 10) * 0.1
    advantages = torch.randn(4, 10)
    loss = grpo_loss(log_probs, old_log_probs, advantages, clip_epsilon=0.2)
    assert loss.dim() == 0
    assert torch.isfinite(loss)


def test_kl_divergence_non_negative() -> None:
    """Validate KL divergence remains non-negative.

    输入数据形状:
    - log_probs/new_log_probs: torch.Tensor, shape=[B, T]
    输出数据形状:
    - kl: torch.Tensor, shape=[]
    """
    log_probs_1 = torch.randn(10, 20)
    log_probs_2 = log_probs_1 + torch.randn(10, 20) * 0.5
    kl = compute_kl_divergence(log_probs_1, log_probs_2)
    assert kl.item() >= 0


def test_reward_model_wrapper_dummy_shapes() -> None:
    """Validate dummy reward outputs have expected shapes.

    输入数据形状:
    - input_ids/attention_mask: torch.Tensor, shape=[B, T]
    输出数据形状:
    - orm_rewards: List[float], shape=[B]
    - prm_rewards: List[List[float]], shape=[B][T_i]
    """
    batch_size = 4
    seq_len = 20
    input_ids = torch.randint(0, 1000, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len)

    rm_orm = RewardModelWrapper(model_path=None, mode="orm", device="cpu")
    orm_rewards = rm_orm.get_rewards_orm(input_ids, attention_mask)
    assert len(orm_rewards) == batch_size

    rm_prm = RewardModelWrapper(model_path=None, mode="prm", device="cpu")
    prm_rewards = rm_prm.get_rewards_prm(input_ids, attention_mask)
    assert len(prm_rewards) == batch_size
    assert all(len(x) > 0 for x in prm_rewards)
