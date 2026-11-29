"""DPO (Direct Preference Optimization) Agent.

Adapts DPO to multi-agent game setting:
- Pre-train with behavioral cloning
- Generate preference pairs from game outcomes (winner > loser)
- DPO loss on trajectory-level preferences
"""
from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.agents.base_agent import BaseAgent
from src.agents.networks import TransformerBackbone, MaskedPolicyHead


class PreferenceBuffer:
    """Stores (winner_trajectory, loser_trajectory) pairs."""

    def __init__(self, capacity: int = 10000):
        self.capacity = capacity
        self.pairs: list[tuple[list[dict], list[dict]]] = []

    def add(self, winner_traj: list[dict], loser_traj: list[dict]) -> None:
        self.pairs.append((winner_traj, loser_traj))
        if len(self.pairs) > self.capacity:
            self.pairs.pop(0)

    @property
    def size(self) -> int:
        return len(self.pairs)

    def sample(self, n: int) -> list[tuple[list[dict], list[dict]]]:
        indices = np.random.choice(len(self.pairs), min(n, len(self.pairs)), replace=False)
        return [self.pairs[i] for i in indices]


class DPOAgent(BaseAgent):
    """DPO agent for Exploding Kittens.

    Training stages:
    1. Behavioral cloning pre-training (warm start)
    2. DPO with preference pairs from game outcomes
    """

    def __init__(
        self,
        num_actions: int,
        obs_dim: int,
        agent_id: str = "dpo",
        lr: float = 1e-4,
        beta: float = 0.1,
        ref_update_interval: int = 500,
        bc_epochs: int = 5,
        d_model: int = 256,
        batch_size: int = 32,
        device: str = "cpu",
    ):
        super().__init__(num_actions, obs_dim, agent_id)
        self.beta = beta
        self.ref_update_interval = ref_update_interval
        self.bc_epochs = bc_epochs
        self.batch_size = batch_size
        self.device = torch.device(device)

        self.backbone = TransformerBackbone(obs_dim=obs_dim, d_model=d_model).to(self.device)
        self.policy_head = MaskedPolicyHead(d_model, num_actions).to(self.device)

        # Reference policy
        self.ref_backbone = copy.deepcopy(self.backbone)
        self.ref_policy_head = copy.deepcopy(self.policy_head)
        self._freeze_ref()

        params = list(self.backbone.parameters()) + list(self.policy_head.parameters())
        self.optimizer = torch.optim.Adam(params, lr=lr)

        self.preference_buffer = PreferenceBuffer(capacity=10000)
        self._bc_buffer: list[dict] = []
        self._update_count = 0
        self._pretrained = False
        self._recent_wins: list[list[dict]] = []
        self._recent_losses: list[list[dict]] = []

    def _freeze_ref(self):
        for p in self.ref_backbone.parameters():
            p.requires_grad = False
        for p in self.ref_policy_head.parameters():
            p.requires_grad = False

    def select_action(self, obs: np.ndarray, action_mask: np.ndarray, **kwargs) -> int:
        # Safety: if no legal actions, return 0 (draw)
        if action_mask.sum() == 0:
            return 0

        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            mask_t = torch.FloatTensor(action_mask).unsqueeze(0).to(self.device)
            features = self.backbone(obs_t)
            log_probs = self.policy_head(features, mask_t)
            probs = log_probs.exp() * mask_t  # Force illegal actions to exactly 0

            # NaN / zero guard — fall back to uniform over legal actions
            if torch.isnan(probs).any() or probs.sum() < 1e-10:
                legal = np.where(action_mask > 0)[0]
                return int(np.random.choice(legal))

            # Tiny epsilon only on legal actions, then renormalize
            probs = probs + 1e-8 * mask_t
            probs = probs / probs.sum(dim=-1, keepdim=True)

            dist = torch.distributions.Categorical(probs)
            action = dist.sample()
        return action.item()

    def update(self, **kwargs) -> dict[str, float]:
        episode_data = kwargs.get("episode_data")
        if not episode_data:
            return {}

        trajectory = episode_data.get("trajectory", [])
        winner = episode_data.get("winner")

        # Collect BC data
        learner_steps = [s for s in trajectory if s["player_idx"] == 0]
        if learner_steps:
            self._bc_buffer.extend(learner_steps)
            if len(self._bc_buffer) > 10000:
                self._bc_buffer = self._bc_buffer[-10000:]

        # Pre-train with BC if not done
        if not self._pretrained and len(self._bc_buffer) >= self.batch_size * 10:
            self._behavioral_cloning()
            self._pretrained = True
            self.ref_backbone.load_state_dict(self.backbone.state_dict())
            self.ref_policy_head.load_state_dict(self.policy_head.state_dict())

        # Build preference pairs from learner's own trajectories only
        if winner is not None:
            p0_traj = [s for s in trajectory if s["player_idx"] == 0]
            if p0_traj:
                if winner == 0:
                    self._recent_wins.append(p0_traj)
                else:
                    self._recent_losses.append(p0_traj)

                if self._recent_wins and self._recent_losses:
                    win_traj = self._recent_wins.pop(0)
                    lose_traj = self._recent_losses.pop(0)
                    self.preference_buffer.add(win_traj, lose_traj)

                if len(self._recent_wins) > 500:
                    self._recent_wins = self._recent_wins[-500:]
                if len(self._recent_losses) > 500:
                    self._recent_losses = self._recent_losses[-500:]

        # DPO update
        if self._pretrained and self.preference_buffer.size >= self.batch_size:
            return self._dpo_update()

        return {}

    def _behavioral_cloning(self) -> None:
        """Pre-train policy with behavioral cloning."""
        for _ in range(self.bc_epochs):
            indices = np.random.permutation(len(self._bc_buffer))
            for start in range(0, len(indices), self.batch_size):
                end = min(start + self.batch_size, len(indices))
                batch_idx = indices[start:end]
                batch = [self._bc_buffer[i] for i in batch_idx]

                obs = torch.FloatTensor(np.stack([s["obs"] for s in batch])).to(self.device)
                masks = torch.FloatTensor(np.stack([s["action_mask"] for s in batch])).to(self.device)
                actions = torch.LongTensor([s["action"] for s in batch]).to(self.device)

                features = self.backbone(obs)
                log_probs = self.policy_head(features, masks)
                action_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
                bc_loss = -action_log_probs.mean()

                self.optimizer.zero_grad()
                bc_loss.backward()
                self.optimizer.step()

    def _dpo_update(self) -> dict[str, float]:
        """DPO loss: -log(sigmoid(beta * (log_ratio_winner - log_ratio_loser)))"""
        pairs = self.preference_buffer.sample(self.batch_size)

        total_loss = 0.0
        count = 0

        for winner_traj, loser_traj in pairs:
            if not winner_traj or not loser_traj:
                continue

            # Compute log ratios for winner
            w_log_ratio = self._compute_log_ratio(winner_traj)
            l_log_ratio = self._compute_log_ratio(loser_traj)

            if w_log_ratio is None or l_log_ratio is None:
                continue

            loss = -F.logsigmoid(self.beta * (w_log_ratio - l_log_ratio))
            total_loss += loss
            count += 1

        if count == 0:
            return {}

        avg_loss = total_loss / count
        self.optimizer.zero_grad()
        avg_loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.backbone.parameters()) + list(self.policy_head.parameters()), 0.5
        )
        self.optimizer.step()

        self._update_count += 1
        if self._update_count % self.ref_update_interval == 0:
            self.ref_backbone.load_state_dict(self.backbone.state_dict())
            self.ref_policy_head.load_state_dict(self.policy_head.state_dict())

        return {"train/dpo_loss": avg_loss.item()}

    def _compute_log_ratio(self, traj: list[dict]) -> torch.Tensor | None:
        """Compute sum of log(pi/pi_ref) over trajectory."""
        if not traj:
            return None

        steps = random.sample(traj, min(32, len(traj))) if len(traj) > 32 else traj
        obs = torch.FloatTensor(np.stack([s["obs"] for s in steps])).to(self.device)
        masks = torch.FloatTensor(np.stack([s["action_mask"] for s in steps])).to(self.device)
        actions = torch.LongTensor([s["action"] for s in steps]).to(self.device)

        # Current policy
        features = self.backbone(obs)
        log_probs = self.policy_head(features, masks)
        action_lp = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)

        # Reference policy
        with torch.no_grad():
            ref_features = self.ref_backbone(obs)
            ref_log_probs = self.ref_policy_head(ref_features, masks)
            ref_action_lp = ref_log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)

        log_ratio = (action_lp - ref_action_lp).sum()
        return log_ratio

    def save(self, path: Path | str) -> None:
        torch.save({
            "backbone": self.backbone.state_dict(),
            "policy_head": self.policy_head.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "pretrained": self._pretrained,
        }, str(path))

    def load(self, path: Path | str) -> None:
        ckpt = torch.load(str(path), map_location=self.device, weights_only=True)
        self.backbone.load_state_dict(ckpt["backbone"])
        self.policy_head.load_state_dict(ckpt["policy_head"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self._pretrained = ckpt.get("pretrained", False)
