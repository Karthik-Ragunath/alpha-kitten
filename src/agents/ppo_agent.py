"""PPO Agent with TransformerBackbone."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.agents.base_agent import BaseAgent
from src.agents.networks import ActorCriticNetwork
from src.training.replay_buffer import RolloutBuffer, RolloutSample


class PPOAgent(BaseAgent):
    """Proximal Policy Optimization agent.

    - Clipped surrogate objective
    - GAE(lambda=0.95)
    - Entropy bonus
    - Action masking
    """

    def __init__(
        self,
        num_actions: int,
        obs_dim: int,
        agent_id: str = "ppo",
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        entropy_coeff: float = 0.01,
        value_coeff: float = 0.5,
        ppo_epochs: int = 4,
        batch_size: int = 64,
        max_grad_norm: float = 0.5,
        d_model: int = 256,
        device: str = "cpu",
    ):
        super().__init__(num_actions, obs_dim, agent_id)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.entropy_coeff = entropy_coeff
        self.value_coeff = value_coeff
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        self.max_grad_norm = max_grad_norm
        self.device = torch.device(device)

        self.network = ActorCriticNetwork(obs_dim, num_actions, d_model).to(self.device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=lr)
        estimated_updates = 100000 // 8
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(1, estimated_updates), eta_min=1e-5,
        )

        self.rollout_buffer = RolloutBuffer(max_size=4096)

    def select_action(self, obs: np.ndarray, action_mask: np.ndarray, **kwargs) -> int:
        # Safety: if no legal actions, return 0 (draw)
        if action_mask.sum() == 0:
            return 0

        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            mask_t = torch.FloatTensor(action_mask).unsqueeze(0).to(self.device)
            log_probs, value = self.network(obs_t, mask_t)
            probs = log_probs.exp() * mask_t  # Force illegal actions to exactly 0

            # NaN / zero guard — fall back to uniform over legal actions
            if torch.isnan(probs).any() or probs.sum() < 1e-10:
                legal = np.where(action_mask > 0)[0]
                action = int(np.random.choice(legal))
                self._last_log_prob = -float(np.log(len(legal)))
                self._last_value = 0.0
                return action

            # Tiny epsilon only on legal actions, then renormalize
            probs = probs + 1e-8 * mask_t
            probs = probs / probs.sum(dim=-1, keepdim=True)

            dist = torch.distributions.Categorical(probs)
            action = dist.sample()

            self._last_log_prob = log_probs[0, action.item()].item()
            self._last_value = value.item()

        return action.item()

    def store_transition(self, obs: np.ndarray, action: int, action_mask: np.ndarray,
                         reward: float, done: bool) -> None:
        """Store a transition in the rollout buffer."""
        self.rollout_buffer.add(RolloutSample(
            obs=obs,
            action=action,
            action_mask=action_mask,
            reward=reward,
            value=getattr(self, "_last_value", 0.0),
            log_prob=getattr(self, "_last_log_prob", 0.0),
            done=done,
        ))

    def update(self, **kwargs) -> dict[str, float]:
        """Run PPO update on collected rollouts.

        Optional kwargs:
            episode_data: dict with 'trajectory' key whose value is a list of
                per-step dicts. Learner steps (player_idx == 0) are added to
                the rollout buffer before the update.
            extra_loss_fn: callable returning a scalar tensor that gets added
                to the per-batch loss before backprop. Used to inject the EWC
                penalty.
        """
        episode_data = kwargs.get("episode_data")
        extra_loss_fn = kwargs.get("extra_loss_fn")
        if episode_data:
            self._store_episode(episode_data)

        if self.rollout_buffer.size < self.batch_size:
            return {}

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_extra_loss = 0.0
        num_updates = 0

        for _ in range(self.ppo_epochs):
            batches = self.rollout_buffer.get_batches(
                self.batch_size, self.gamma, self.gae_lambda,
            )
            for batch in batches:
                metrics = self._update_step(batch, extra_loss_fn=extra_loss_fn)
                total_policy_loss += metrics["policy_loss"]
                total_value_loss += metrics["value_loss"]
                total_entropy += metrics["entropy"]
                total_extra_loss += metrics.get("extra_loss", 0.0)
                num_updates += 1

        self.rollout_buffer.clear()
        self.scheduler.step()

        if num_updates == 0:
            return {}

        return {
            "train/policy_loss": total_policy_loss / num_updates,
            "train/value_loss": total_value_loss / num_updates,
            "train/entropy": total_entropy / num_updates,
            "train/extra_loss": total_extra_loss / num_updates,
            "train/lr": self.scheduler.get_last_lr()[0],
        }

    def _store_episode(self, episode_data: dict) -> None:
        """Store episode trajectory in rollout buffer with proper values and log_probs."""
        trajectory = episode_data.get("trajectory", [])
        learner_steps = [s for s in trajectory if s["player_idx"] == 0]
        if not learner_steps:
            return

        obs_batch = np.stack([s["obs"] for s in learner_steps])
        mask_batch = np.stack([s["action_mask"] for s in learner_steps])
        actions = [s["action"] for s in learner_steps]

        with torch.no_grad():
            obs_t = torch.FloatTensor(obs_batch).to(self.device)
            mask_t = torch.FloatTensor(mask_batch).to(self.device)
            log_probs, values = self.network(obs_t, mask_t)

        for i, step in enumerate(learner_steps):
            self.rollout_buffer.add(RolloutSample(
                obs=step["obs"],
                action=step["action"],
                action_mask=step["action_mask"],
                reward=step["reward"],
                value=values[i].item(),
                log_prob=log_probs[i, actions[i]].item(),
                done=(i == len(learner_steps) - 1),
            ))

    def _update_step(
        self,
        batch: dict[str, torch.Tensor],
        extra_loss_fn=None,
    ) -> dict[str, float]:
        obs = batch["obs"].to(self.device)
        actions = batch["actions"].to(self.device)
        masks = batch["action_masks"].to(self.device)
        old_log_probs = batch["old_log_probs"].to(self.device)
        advantages = batch["advantages"].to(self.device)
        returns = batch["returns"].to(self.device)

        # Forward pass
        log_probs, values = self.network(obs, masks)
        action_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)

        # PPO clipped objective
        ratio = (action_log_probs - old_log_probs).exp()
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()

        # Value loss
        value_loss = F.mse_loss(values, returns)

        # Entropy bonus (clamp for numerical safety)
        probs = log_probs.exp().clamp(min=1e-8)
        safe_log_probs = torch.where(probs > 1e-8, log_probs, torch.zeros_like(log_probs))
        entropy = -(probs * safe_log_probs).sum(dim=-1).mean()

        # Total loss
        loss = policy_loss + self.value_coeff * value_loss - self.entropy_coeff * entropy

        extra_loss_value = 0.0
        if extra_loss_fn is not None:
            extra_loss = extra_loss_fn()
            if extra_loss is not None and torch.is_tensor(extra_loss):
                loss = loss + extra_loss
                extra_loss_value = float(extra_loss.detach().cpu().item())

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
        self.optimizer.step()

        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.item(),
            "extra_loss": extra_loss_value,
        }

    def save(self, path: Path | str) -> None:
        torch.save({
            "network": self.network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }, str(path))

    def load(self, path: Path | str) -> None:
        checkpoint = torch.load(str(path), map_location=self.device, weights_only=True)
        self.network.load_state_dict(checkpoint["network"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
