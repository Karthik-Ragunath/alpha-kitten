"""GRPO (Group Relative Policy Optimization) Agent.

No value network - only policy head.
Group-relative advantages from trajectory groups.
KL penalty against reference policy.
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


class GRPOAgent(BaseAgent):
    """GRPO: Group Relative Policy Optimization.

    - No value network (policy-only)
    - Groups of G trajectories, group-relative advantages
    - Clipped surrogate loss
    - KL penalty against reference policy
    """

    def __init__(
        self,
        num_actions: int,
        obs_dim: int,
        agent_id: str = "grpo",
        lr: float = 3e-4,
        gamma: float = 0.99,
        clip_eps: float = 0.2,
        group_size: int = 16,
        kl_coeff: float = 0.01,
        kl_target: float = 0.01,
        ref_update_interval: int = 10,
        entropy_coeff: float = 0.01,
        d_model: int = 256,
        batch_size: int = 64,
        device: str = "cpu",
    ):
        super().__init__(num_actions, obs_dim, agent_id)
        self.gamma = gamma
        self.clip_eps = clip_eps
        self.group_size = group_size
        self.kl_coeff = kl_coeff
        self.kl_target = kl_target
        self.ref_update_interval = ref_update_interval
        self.entropy_coeff = entropy_coeff
        self.batch_size = batch_size
        self.device = torch.device(device)

        # Policy network only (no value head!)
        self.backbone = TransformerBackbone(obs_dim=obs_dim, d_model=d_model).to(self.device)
        self.policy_head = MaskedPolicyHead(d_model, num_actions).to(self.device)

        # Reference policy (frozen copy)
        self.ref_backbone = copy.deepcopy(self.backbone)
        self.ref_policy_head = copy.deepcopy(self.policy_head)
        self._freeze_ref()

        params = list(self.backbone.parameters()) + list(self.policy_head.parameters())
        self.optimizer = torch.optim.Adam(params, lr=lr, weight_decay=1e-5)

        self._trajectory_buffer: list[dict] = []
        self._update_count = 0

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
        if episode_data:
            self._trajectory_buffer.append(episode_data)

        if len(self._trajectory_buffer) < self.group_size:
            return {}

        # Compute returns for each trajectory
        returns = []
        for ep in self._trajectory_buffer[:self.group_size]:
            total_return = sum(
                s["reward"] for s in ep.get("trajectory", []) if s["player_idx"] == 0
            )
            returns.append(total_return)

        # Group-relative advantages
        returns = np.array(returns, dtype=np.float32)
        mean_r = returns.mean()
        std_r = returns.std() + 1e-8
        advantages = (returns - mean_r) / std_r

        # Collect all steps from group
        all_obs, all_masks, all_actions, all_advs = [], [], [], []
        for i, ep in enumerate(self._trajectory_buffer[:self.group_size]):
            for step in ep.get("trajectory", []):
                if step["player_idx"] == 0:
                    all_obs.append(step["obs"])
                    all_masks.append(step["action_mask"])
                    all_actions.append(step["action"])
                    all_advs.append(advantages[i])

        if not all_obs:
            self._trajectory_buffer = self._trajectory_buffer[self.group_size:]
            return {}

        obs_t = torch.FloatTensor(np.stack(all_obs)).to(self.device)
        masks_t = torch.FloatTensor(np.stack(all_masks)).to(self.device)
        actions_t = torch.LongTensor(all_actions).to(self.device)
        advs_t = torch.FloatTensor(all_advs).to(self.device)

        # Compute old log probs (before update)
        with torch.no_grad():
            old_features = self.backbone(obs_t)
            old_log_probs = self.policy_head(old_features, masks_t)
            old_action_log_probs = old_log_probs.gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # Update
        features = self.backbone(obs_t)
        log_probs = self.policy_head(features, masks_t)
        action_log_probs = log_probs.gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # Clipped surrogate
        ratio = (action_log_probs - old_action_log_probs.detach()).exp()
        surr1 = ratio * advs_t
        surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advs_t
        policy_loss = -torch.min(surr1, surr2).mean()

        # KL penalty against reference
        with torch.no_grad():
            ref_features = self.ref_backbone(obs_t)
            ref_log_probs = self.ref_policy_head(ref_features, masks_t)
        probs = log_probs.exp().clamp(min=1e-8)
        safe_log_probs = torch.where(probs > 1e-8, log_probs, torch.zeros_like(log_probs))
        safe_ref_log_probs = torch.where(probs > 1e-8, ref_log_probs, torch.zeros_like(ref_log_probs))
        kl = (probs * (safe_log_probs - safe_ref_log_probs)).sum(dim=-1).mean()

        # Entropy
        entropy = -(probs * safe_log_probs).sum(dim=-1).mean()

        loss = policy_loss + self.kl_coeff * kl - self.entropy_coeff * entropy

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.backbone.parameters()) + list(self.policy_head.parameters()), 0.5
        )
        self.optimizer.step()

        # Adaptive KL coefficient
        if kl.item() > self.kl_target * 1.5:
            self.kl_coeff *= 2.0
        elif kl.item() < self.kl_target / 1.5:
            self.kl_coeff *= 0.5
        self.kl_coeff = max(1e-5, min(1.0, self.kl_coeff))

        self._update_count += 1
        if self._update_count % self.ref_update_interval == 0:
            self.ref_backbone.load_state_dict(self.backbone.state_dict())
            self.ref_policy_head.load_state_dict(self.policy_head.state_dict())

        self._trajectory_buffer = self._trajectory_buffer[self.group_size:]

        return {
            "train/policy_loss": policy_loss.item(),
            "train/kl": kl.item(),
            "train/kl_coeff": self.kl_coeff,
            "train/entropy": entropy.item(),
        }

    def save(self, path: Path | str) -> None:
        torch.save({
            "backbone": self.backbone.state_dict(),
            "policy_head": self.policy_head.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }, str(path))

    def load(self, path: Path | str) -> None:
        ckpt = torch.load(str(path), map_location=self.device, weights_only=True)
        self.backbone.load_state_dict(ckpt["backbone"])
        self.policy_head.load_state_dict(ckpt["policy_head"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
