"""DREAM Agent - Deep Regret minimization with Advantage baselines and Model-free learning.

This is CFR-based (NOT Dreamer/world-model).
Uses neural networks to approximate cumulative regret and average strategy.
"""
from __future__ import annotations

from pathlib import Path
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.agents.base_agent import BaseAgent
from src.agents.networks import TransformerBackbone


class AdvantageNetwork(nn.Module):
    """Predicts cumulative regret for each action."""

    def __init__(self, obs_dim: int = 512, num_actions: int = 186, d_model: int = 256):
        super().__init__()
        self.backbone = TransformerBackbone(obs_dim=obs_dim, d_model=d_model)
        self.head = nn.Linear(d_model, num_actions)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        features = self.backbone(obs)
        return self.head(features)


class StrategyNetwork(nn.Module):
    """Tracks average strategy (cumulative policy)."""

    def __init__(self, obs_dim: int = 512, num_actions: int = 186, d_model: int = 256):
        super().__init__()
        self.backbone = TransformerBackbone(obs_dim=obs_dim, d_model=d_model)
        self.head = nn.Linear(d_model, num_actions)

    def forward(self, obs: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        features = self.backbone(obs)
        logits = self.head(features)
        mask_bool = action_mask.bool()
        logits = logits.masked_fill(~mask_bool, float("-inf"))
        # Safety: if all actions masked, fall back to uniform
        all_masked = ~mask_bool.any(dim=-1, keepdim=True)
        if all_masked.any():
            logits = torch.where(all_masked.expand_as(logits), torch.zeros_like(logits), logits)
        return F.softmax(logits, dim=-1)


class ReservoirBuffer:
    """Reservoir sampling buffer for training data."""

    def __init__(self, capacity: int = 100000):
        self.capacity = capacity
        self.buffer: list[dict] = []
        self._count = 0

    def add(self, sample: dict) -> None:
        self._count += 1
        if len(self.buffer) < self.capacity:
            self.buffer.append(sample)
        else:
            # Reservoir sampling
            idx = np.random.randint(0, self._count)
            if idx < self.capacity:
                self.buffer[idx] = sample

    @property
    def size(self) -> int:
        return len(self.buffer)

    def sample(self, n: int) -> list[dict]:
        indices = np.random.choice(len(self.buffer), min(n, len(self.buffer)), replace=False)
        return [self.buffer[i] for i in indices]


class DREAMAgent(BaseAgent):
    """Deep CFR / DREAM agent.

    Training:
    1. Sample game trajectories using current regret-matched strategy
    2. Compute counterfactual values and instantaneous regrets
    3. Train advantage network to predict cumulative regret
    4. Strategy = regret matching: sigma(a) = max(0, R(a)) / sum(max(0, R(a')))
    """

    def __init__(
        self,
        num_actions: int,
        obs_dim: int,
        agent_id: str = "dream",
        lr: float = 1e-3,
        buffer_capacity: int = 100000,
        batch_size: int = 64,
        min_buffer_size: int = 128,
        d_model: int = 256,
        device: str = "cpu",
    ):
        super().__init__(num_actions, obs_dim, agent_id)
        self.batch_size = batch_size
        self.min_buffer_size = min_buffer_size
        self.device = torch.device(device)

        self.advantage_net = AdvantageNetwork(obs_dim, num_actions, d_model).to(self.device)
        self.strategy_net = StrategyNetwork(obs_dim, num_actions, d_model).to(self.device)

        self.adv_optimizer = torch.optim.Adam(self.advantage_net.parameters(), lr=lr)
        self.strat_optimizer = torch.optim.Adam(self.strategy_net.parameters(), lr=lr)

        self.adv_buffer = ReservoirBuffer(buffer_capacity)
        self.strat_buffer = ReservoirBuffer(buffer_capacity)

        self._iteration = 0

    def select_action(self, obs: np.ndarray, action_mask: np.ndarray,
                       use_average_strategy: bool = False, **kwargs) -> int:
        """Use regret-matched or average strategy for action selection."""
        if action_mask.sum() == 0:
            return 0

        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            mask_t = torch.FloatTensor(action_mask).unsqueeze(0).to(self.device)
            legal_mask = mask_t.squeeze(0)

            if use_average_strategy and self.strat_buffer.size >= self.min_buffer_size:
                probs = self.strategy_net(obs_t, mask_t).squeeze(0)
            else:
                regrets = self.advantage_net(obs_t).squeeze(0)
                regrets = regrets * legal_mask

                if torch.isnan(regrets).any():
                    legal = np.where(action_mask > 0)[0]
                    return int(np.random.choice(legal))

                positive_regrets = torch.clamp(regrets, min=0)
                total = positive_regrets.sum()

                if total > 0:
                    probs = positive_regrets / total
                else:
                    probs = legal_mask / legal_mask.sum().clamp(min=1e-8)

            probs = probs * legal_mask
            probs = probs + 1e-8 * legal_mask
            probs = probs / probs.sum()

            if torch.isnan(probs).any() or probs.sum() < 1e-10:
                legal = np.where(action_mask > 0)[0]
                return int(np.random.choice(legal))

            dist = torch.distributions.Categorical(probs)
            action = dist.sample()

        return action.item()

    def update(self, **kwargs) -> dict[str, float]:
        episode_data = kwargs.get("episode_data")
        if episode_data:
            self._process_episode(episode_data)

        metrics = {}

        # Train advantage network
        if self.adv_buffer.size >= self.min_buffer_size:
            adv_loss = self._train_advantage_net()
            metrics["train/adv_loss"] = adv_loss

        # Train strategy network
        if self.strat_buffer.size >= self.min_buffer_size:
            strat_loss = self._train_strategy_net()
            metrics["train/strat_loss"] = strat_loss

        self._iteration += 1
        return metrics

    def _process_episode(self, episode_data: dict) -> None:
        """Process an episode to extract regrets and strategy data."""
        trajectory = episode_data.get("trajectory", [])
        winner = episode_data.get("winner")
        learner_steps = [s for s in trajectory if s["player_idx"] == 0]

        if not learner_steps:
            return

        # Compute returns for each step (backward)
        game_reward = 1.0 if winner == 0 else (-1.0 if winner is not None else 0.0)

        for i, step in enumerate(learner_steps):
            obs = step["obs"]
            action = step["action"]
            mask = step["action_mask"]

            # Instantaneous regret approximation:
            # For the taken action: reward - baseline
            # For other actions: 0 - baseline (we don't know their value)
            # Simplified: regret[a] = reward if a == taken_action else 0
            regrets = np.zeros(self.num_actions, dtype=np.float32)
            counterfactual_value = game_reward * (0.99 ** (len(learner_steps) - i - 1))

            # The action we took got the game reward
            # Other actions get 0 as counterfactual estimate
            regrets[action] = counterfactual_value
            # Baseline: average over legal actions
            legal_actions = np.where(mask)[0]
            if len(legal_actions) > 0:
                baseline = counterfactual_value / len(legal_actions)
                for a in legal_actions:
                    regrets[a] -= baseline

            self.adv_buffer.add({
                "obs": obs,
                "regrets": regrets,
                "mask": mask,
                "iteration": self._iteration,
            })

            # Strategy data: current policy at this info set
            self.strat_buffer.add({
                "obs": obs,
                "action": action,
                "mask": mask,
                "iteration": self._iteration,
            })

    def _train_advantage_net(self) -> float:
        samples = self.adv_buffer.sample(self.batch_size)
        obs = torch.FloatTensor(np.stack([s["obs"] for s in samples])).to(self.device)
        target_regrets = torch.FloatTensor(np.stack([s["regrets"] for s in samples])).to(self.device)
        masks = torch.FloatTensor(np.stack([s["mask"] for s in samples])).to(self.device)

        predicted = self.advantage_net(obs) * masks
        loss = F.mse_loss(predicted, target_regrets * masks)

        self.adv_optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.advantage_net.parameters(), 1.0)
        self.adv_optimizer.step()

        return loss.item()

    def _train_strategy_net(self) -> float:
        samples = self.strat_buffer.sample(self.batch_size)
        obs = torch.FloatTensor(np.stack([s["obs"] for s in samples])).to(self.device)
        masks = torch.FloatTensor(np.stack([s["mask"] for s in samples])).to(self.device)
        actions = torch.LongTensor([s["action"] for s in samples]).to(self.device)

        # Train to predict the action distribution
        probs = self.strategy_net(obs, masks)
        log_probs = (probs + 1e-8).log()
        action_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = -action_log_probs.mean()

        self.strat_optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.strategy_net.parameters(), 1.0)
        self.strat_optimizer.step()

        return loss.item()

    def save(self, path: Path | str) -> None:
        torch.save({
            "advantage_net": self.advantage_net.state_dict(),
            "strategy_net": self.strategy_net.state_dict(),
            "iteration": self._iteration,
        }, str(path))

    def load(self, path: Path | str) -> None:
        ckpt = torch.load(str(path), map_location=self.device, weights_only=True)
        self.advantage_net.load_state_dict(ckpt["advantage_net"])
        self.strategy_net.load_state_dict(ckpt["strategy_net"])
        self._iteration = ckpt.get("iteration", 0)
