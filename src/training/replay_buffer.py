"""Replay and rollout buffers for RL training."""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class RolloutSample:
    obs: np.ndarray
    action: int
    action_mask: np.ndarray
    reward: float
    value: float
    log_prob: float
    done: bool


class RolloutBuffer:
    """On-policy rollout buffer for PPO/GRPO."""

    def __init__(self, max_size: int = 4096):
        self.max_size = max_size
        self.buffer: list[RolloutSample] = []

    def add(self, sample: RolloutSample) -> None:
        self.buffer.append(sample)
        if len(self.buffer) > self.max_size:
            self.buffer.pop(0)

    def clear(self) -> None:
        self.buffer.clear()

    @property
    def size(self) -> int:
        return len(self.buffer)

    def compute_gae(
        self,
        gamma: float = 0.99,
        lam: float = 0.95,
        last_value: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute GAE advantages and returns."""
        n = len(self.buffer)
        advantages = np.zeros(n, dtype=np.float32)
        returns = np.zeros(n, dtype=np.float32)

        gae = 0.0
        next_value = last_value
        for t in reversed(range(n)):
            sample = self.buffer[t]
            if sample.done:
                next_value = 0.0
                gae = 0.0
            delta = sample.reward + gamma * next_value - sample.value
            gae = delta + gamma * lam * gae
            advantages[t] = gae
            returns[t] = gae + sample.value
            next_value = sample.value

        return advantages, returns

    def get_batches(
        self,
        batch_size: int = 64,
        gamma: float = 0.99,
        lam: float = 0.95,
    ) -> list[dict[str, torch.Tensor]]:
        """Get shuffled minibatches with computed GAE."""
        advantages, returns = self.compute_gae(gamma, lam)

        # Normalize advantages
        adv_mean = advantages.mean()
        adv_std = advantages.std() + 1e-8
        advantages = (advantages - adv_mean) / adv_std

        n = len(self.buffer)
        indices = np.random.permutation(n)
        batches = []

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            idx = indices[start:end]

            batch = {
                "obs": torch.FloatTensor(np.stack([self.buffer[i].obs for i in idx])),
                "actions": torch.LongTensor([self.buffer[i].action for i in idx]),
                "action_masks": torch.FloatTensor(np.stack([self.buffer[i].action_mask for i in idx])),
                "old_log_probs": torch.FloatTensor([self.buffer[i].log_prob for i in idx]),
                "advantages": torch.FloatTensor(advantages[idx]),
                "returns": torch.FloatTensor(returns[idx]),
            }
            batches.append(batch)

        return batches


class ReplayBuffer:
    """Off-policy experience replay buffer for SAC/DQN."""

    def __init__(self, capacity: int = 100000):
        self.capacity = capacity
        self.buffer: deque = deque(maxlen=capacity)

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        action_mask: np.ndarray,
        next_action_mask: np.ndarray,
    ) -> None:
        self.buffer.append((obs, action, reward, next_obs, done, action_mask, next_action_mask))

    @property
    def size(self) -> int:
        return len(self.buffer)

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]

        obs, actions, rewards, next_obs, dones, masks, next_masks = zip(*batch)

        return {
            "obs": torch.FloatTensor(np.stack(obs)),
            "actions": torch.LongTensor(actions),
            "rewards": torch.FloatTensor(rewards),
            "next_obs": torch.FloatTensor(np.stack(next_obs)),
            "dones": torch.FloatTensor(dones),
            "action_masks": torch.FloatTensor(np.stack(masks)),
            "next_action_masks": torch.FloatTensor(np.stack(next_masks)),
        }
