"""Discrete SAC (Soft Actor-Critic) Agent.

Categorical policy, twin Q-networks, auto-tuned temperature.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.agents.base_agent import BaseAgent
from src.agents.networks import TransformerBackbone, MaskedPolicyHead
from src.training.replay_buffer import ReplayBuffer


class QNetwork(nn.Module):
    """Q-network: outputs Q-value for ALL actions simultaneously."""

    def __init__(self, obs_dim: int = 512, num_actions: int = 186, d_model: int = 256):
        super().__init__()
        self.backbone = TransformerBackbone(obs_dim=obs_dim, d_model=d_model)
        self.q_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, num_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        features = self.backbone(obs)
        return self.q_head(features)


class SACAgent(BaseAgent):
    """Discrete SAC with:
    - Categorical policy
    - Twin Q-networks + target networks
    - Auto-tuned entropy temperature alpha
    - Action masking in actor and critic
    """

    def __init__(
        self,
        num_actions: int,
        obs_dim: int,
        agent_id: str = "sac",
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        alpha_lr: float = 3e-4,
        buffer_capacity: int = 100000,
        batch_size: int = 64,
        min_buffer_size: int = 256,
        d_model: int = 256,
        device: str = "cpu",
    ):
        super().__init__(num_actions, obs_dim, agent_id)
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.min_buffer_size = min_buffer_size
        self.device = torch.device(device)

        # Actor (policy)
        self.actor_backbone = TransformerBackbone(obs_dim=obs_dim, d_model=d_model).to(self.device)
        self.actor_head = MaskedPolicyHead(d_model, num_actions).to(self.device)

        # Twin critics
        self.q1 = QNetwork(obs_dim, num_actions, d_model).to(self.device)
        self.q2 = QNetwork(obs_dim, num_actions, d_model).to(self.device)

        # Target networks
        self.q1_target = copy.deepcopy(self.q1)
        self.q2_target = copy.deepcopy(self.q2)
        self._freeze_target()

        # Auto-tuned temperature — target computed dynamically per batch from legal action counts
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)

        # Optimizers
        actor_params = list(self.actor_backbone.parameters()) + list(self.actor_head.parameters())
        self.actor_optimizer = torch.optim.Adam(actor_params, lr=lr)
        self.q1_optimizer = torch.optim.Adam(self.q1.parameters(), lr=lr)
        self.q2_optimizer = torch.optim.Adam(self.q2.parameters(), lr=lr)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=alpha_lr)

        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)
        self._last_obs = None
        self._last_action = None
        self._last_mask = None

    def _freeze_target(self):
        for p in self.q1_target.parameters():
            p.requires_grad = False
        for p in self.q2_target.parameters():
            p.requires_grad = False

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def select_action(self, obs: np.ndarray, action_mask: np.ndarray, **kwargs) -> int:
        # Safety: if no legal actions, return 0 (draw)
        if action_mask.sum() == 0:
            return 0

        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            mask_t = torch.FloatTensor(action_mask).unsqueeze(0).to(self.device)
            features = self.actor_backbone(obs_t)
            log_probs = self.actor_head(features, mask_t)
            probs = log_probs.exp() * mask_t  # Force illegal actions to exactly 0

            # NaN / zero guard — fall back to uniform over legal actions
            if torch.isnan(probs).any() or probs.sum() < 1e-10:
                legal = np.where(action_mask > 0)[0]
                action = int(np.random.choice(legal))
                self._last_obs = obs.copy()
                self._last_action = action
                self._last_mask = action_mask.copy()
                return action

            # Tiny epsilon only on legal actions, then renormalize
            probs = probs + 1e-8 * mask_t
            probs = probs / probs.sum(dim=-1, keepdim=True)

            dist = torch.distributions.Categorical(probs)
            action = dist.sample()

        self._last_obs = obs.copy()
        self._last_action = action.item()
        self._last_mask = action_mask.copy()
        return action.item()

    def store_transition(self, next_obs: np.ndarray, reward: float, done: bool,
                         next_mask: np.ndarray) -> None:
        if self._last_obs is not None:
            self.replay_buffer.add(
                self._last_obs, self._last_action, reward,
                next_obs, done, self._last_mask, next_mask,
            )

    def update(self, **kwargs) -> dict[str, float]:
        episode_data = kwargs.get("episode_data")
        if episode_data:
            self._store_episode(episode_data)

        if self.replay_buffer.size < self.min_buffer_size:
            return {}

        num_new = 1
        if episode_data:
            num_new = max(1, len([
                s for s in episode_data.get("trajectory", []) if s["player_idx"] == 0
            ]))

        metrics = {}
        for _ in range(num_new):
            batch = self.replay_buffer.sample(self.batch_size)
            metrics = self._update_step(batch)
        return metrics

    def _store_episode(self, episode_data: dict) -> None:
        trajectory = episode_data.get("trajectory", [])
        learner_steps = [s for s in trajectory if s["player_idx"] == 0]
        for i, step in enumerate(learner_steps):
            done = (i == len(learner_steps) - 1)
            next_step = learner_steps[i + 1] if i + 1 < len(learner_steps) else step
            self.replay_buffer.add(
                step["obs"], step["action"], step["reward"],
                next_step["obs"], done,
                step["action_mask"], next_step["action_mask"],
            )

    def _update_step(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        obs = batch["obs"].to(self.device)
        actions = batch["actions"].to(self.device)
        rewards = batch["rewards"].to(self.device)
        next_obs = batch["next_obs"].to(self.device)
        dones = batch["dones"].to(self.device)
        masks = batch["action_masks"].to(self.device)
        next_masks = batch["next_action_masks"].to(self.device)

        # Update critics
        with torch.no_grad():
            next_features = self.actor_backbone(next_obs)
            next_log_probs = self.actor_head(next_features, next_masks)
            next_probs = next_log_probs.exp().clamp(min=1e-8)
            safe_next_log_probs = torch.where(next_probs > 1e-8, next_log_probs, torch.zeros_like(next_log_probs))

            q1_next = self.q1_target(next_obs)
            q2_next = self.q2_target(next_obs)
            q_next = torch.min(q1_next, q2_next)

            # V(s') = sum_a pi(a|s') * (Q(s',a) - alpha * log(pi(a|s')))
            v_next = (next_probs * (q_next - self.alpha * safe_next_log_probs)).sum(dim=-1)
            target = rewards + self.gamma * (1 - dones) * v_next

        q1_vals = self.q1(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        q2_vals = self.q2(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        q1_loss = F.mse_loss(q1_vals, target)
        q2_loss = F.mse_loss(q2_vals, target)

        self.q1_optimizer.zero_grad()
        q1_loss.backward()
        self.q1_optimizer.step()

        self.q2_optimizer.zero_grad()
        q2_loss.backward()
        self.q2_optimizer.step()

        # Update actor
        features = self.actor_backbone(obs)
        log_probs = self.actor_head(features, masks)
        probs = log_probs.exp().clamp(min=1e-8)
        safe_log_probs = torch.where(probs > 1e-8, log_probs, torch.zeros_like(log_probs))

        with torch.no_grad():
            q1_pi = self.q1(obs)
            q2_pi = self.q2(obs)
            q_pi = torch.min(q1_pi, q2_pi)

        actor_loss = (probs * (self.alpha.detach() * safe_log_probs - q_pi)).sum(dim=-1).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Update alpha with dynamic target entropy based on actual legal actions
        with torch.no_grad():
            features_det = self.actor_backbone(obs)
            log_probs_det = self.actor_head(features_det, masks)
            probs_det = log_probs_det.exp().clamp(min=1e-8)
            safe_log_probs_det = torch.where(probs_det > 1e-8, log_probs_det, torch.zeros_like(log_probs_det))
            entropy = -(probs_det * safe_log_probs_det).sum(dim=-1).mean()

            num_legal = masks.sum(dim=-1)
            max_entropy_per_sample = torch.log(num_legal.clamp(min=1.0))
            target_entropy = (max_entropy_per_sample * 0.5).mean()

        alpha_loss = self.log_alpha * (entropy - target_entropy).detach()

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        # Soft target update
        self._soft_update(self.q1, self.q1_target)
        self._soft_update(self.q2, self.q2_target)

        return {
            "train/q1_loss": q1_loss.item(),
            "train/q2_loss": q2_loss.item(),
            "train/actor_loss": actor_loss.item(),
            "train/alpha": self.alpha.item(),
            "train/entropy": entropy.item(),
        }

    def _soft_update(self, source: nn.Module, target: nn.Module) -> None:
        for sp, tp in zip(source.parameters(), target.parameters()):
            tp.data.copy_(self.tau * sp.data + (1 - self.tau) * tp.data)

    def save(self, path: Path | str) -> None:
        torch.save({
            "actor_backbone": self.actor_backbone.state_dict(),
            "actor_head": self.actor_head.state_dict(),
            "q1": self.q1.state_dict(),
            "q2": self.q2.state_dict(),
            "log_alpha": self.log_alpha.data,
        }, str(path))

    def load(self, path: Path | str) -> None:
        ckpt = torch.load(str(path), map_location=self.device, weights_only=True)
        self.actor_backbone.load_state_dict(ckpt["actor_backbone"])
        self.actor_head.load_state_dict(ckpt["actor_head"])
        self.q1.load_state_dict(ckpt["q1"])
        self.q2.load_state_dict(ckpt["q2"])
        self.log_alpha.data = ckpt["log_alpha"]
        self.q1_target = copy.deepcopy(self.q1)
        self.q2_target = copy.deepcopy(self.q2)
