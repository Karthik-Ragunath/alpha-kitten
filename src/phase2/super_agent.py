"""MoE Super-Agent: Mixture of Experts architecture with gating network."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.agents.base_agent import BaseAgent
from src.agents.networks import TransformerBackbone, ValueHead
from src.training.replay_buffer import RolloutBuffer, RolloutSample


class GatingNetwork(nn.Module):
    """Top-2 sparse gating network."""

    def __init__(self, input_dim: int = 256, num_experts: int = 5, top_k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(input_dim, num_experts)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (gate_weights, load_balance_loss).

        gate_weights: (batch, num_experts) - sparse, top-k only
        """
        logits = self.gate(features)
        top_k_logits, top_k_indices = torch.topk(logits, self.top_k, dim=-1)
        top_k_weights = F.softmax(top_k_logits, dim=-1)

        weights = torch.zeros_like(logits)
        weights.scatter_(1, top_k_indices, top_k_weights)

        # Load balancing: encourage uniform expert usage. Min = 1 (uniform), max = N (collapse).
        avg_weights = weights.mean(dim=0)
        load_balance_loss = self.num_experts * (avg_weights * avg_weights).sum()

        return weights, load_balance_loss


class MoEPolicyHead(nn.Module):
    """Mixture of Experts policy head."""

    def __init__(
        self,
        feature_dim: int = 256,
        num_actions: int = 186,
        num_experts: int = 5,
        top_k: int = 2,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.experts = nn.ModuleList([
            nn.Linear(feature_dim, num_actions) for _ in range(num_experts)
        ])
        self.gating = GatingNetwork(feature_dim, num_experts, top_k)

    def forward(
        self,
        features: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (log_probs, load_balance_loss)."""
        gate_weights, lb_loss = self.gating(features)

        expert_outputs = torch.stack([expert(features) for expert in self.experts], dim=1)
        # (batch, num_experts, num_actions)

        combined = (gate_weights.unsqueeze(-1) * expert_outputs).sum(dim=1)
        # (batch, num_actions)

        mask_bool = action_mask.bool()
        combined = combined.masked_fill(~mask_bool, float("-inf"))

        # Safety: if a row has no legal actions, fall back to uniform to avoid NaN.
        all_masked = ~mask_bool.any(dim=-1, keepdim=True)
        if all_masked.any():
            combined = torch.where(
                all_masked.expand_as(combined), torch.zeros_like(combined), combined
            )

        log_probs = F.log_softmax(combined, dim=-1)
        return log_probs, lb_loss


class PolicyModule(nn.Module):
    """Backbone + MoE policy bundled into a single ``nn.Module``.

    EWC tracks parameters via ``self.model.named_parameters()`` and calls
    ``self.model(obs, masks)`` expecting logits or log-probs back; this wrapper
    gives it exactly that surface, exposing both backbone and MoE-head weights
    in one place. The value head deliberately stays out: Fisher is
    ``E[(∇ log π(a|s))^2]`` and only depends on policy parameters.
    """

    def __init__(self, backbone: TransformerBackbone, moe_policy: MoEPolicyHead):
        super().__init__()
        self.backbone = backbone
        self.moe_policy = moe_policy

    def forward(self, obs: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        features = self.backbone(obs)
        log_probs, _ = self.moe_policy(features, action_mask)
        return log_probs


class SuperAgent(BaseAgent):
    """MoE Super-Agent combining Phase 1 expert knowledge.

    Architecture (Part-3 spec):
    - Shared TransformerBackbone (random init; learned during training)
    - 5 expert policy heads (warm-started from Phase 1 MaskedPolicyHead.fc weights)
    - Top-2 sparse gating network with load-balancing loss
    - Value head for PPO

    Training is PPO with GAE; EWC penalty rides along as ``extra_loss_fn``.
    """

    def __init__(
        self,
        num_actions: int,
        obs_dim: int,
        agent_id: str = "super_agent",
        num_experts: int = 5,
        top_k: int = 2,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        entropy_coeff: float = 0.01,
        value_coeff: float = 0.5,
        lb_coeff: float = 0.01,
        ppo_epochs: int = 4,
        batch_size: int = 64,
        max_grad_norm: float = 0.5,
        rollout_capacity: int = 4096,
        d_model: int = 256,
        device: str = "cpu",
        algo: str = "ppo",
        group_size: int = 32,
        kl_coeff: float = 0.01,
        kl_target: float = 0.01,
        ref_update_interval: int = 10,
        drift_ceiling: float = 2.0,
        ppo_burst_mode: bool = False,
    ):
        super().__init__(num_actions, obs_dim, agent_id)
        if algo not in ("ppo", "grpo"):
            raise ValueError(f"algo must be 'ppo' or 'grpo', got {algo!r}")
        self.algo = algo
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.entropy_coeff = entropy_coeff
        self.value_coeff = value_coeff
        self.lb_coeff = lb_coeff
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        self.max_grad_norm = max_grad_norm
        self.device = torch.device(device)

        # GRPO-specific hyperparameters (unused in PPO mode).
        self.group_size = group_size
        self.kl_coeff = kl_coeff
        self.kl_target = kl_target
        self.ref_update_interval = ref_update_interval

        # Collapse guards, v2 (post-mortems: game-242k catastrophic update in
        # the original run; then the 2026-09-29 full-scale failures where (a)
        # a NaN update slipped past `kl > threshold` because NaN compares
        # False to everything, and (b) a smoke-calibrated 10x-kl_target
        # tripwire rejected 53% of NORMAL full-scale GRPO updates and froze
        # the reference forever).
        # 1) Gradient gate: a non-finite loss or gradient norm skips the
        #    optimizer step entirely (NaN must never reach Adam's moments).
        # 2) Drift ceiling (GRPO): measured PER-UPDATE drift vs the policy
        #    that collected the block; non-finite or > drift_ceiling snaps
        #    back to the pre-update snapshot. Calibrated at full scale.
        # 3) Reference refresh is scheduled-with-veto: every
        #    ref_update_interval updates unless the latest update was
        #    rejected (a veto delays one cycle, it can never freeze).
        # 4) If entropy falls below entropy_floor, the entropy bonus is
        #    temporarily boosted to keep exploration alive late in training.
        self.drift_ceiling = drift_ceiling
        self.kl_guard_mult = 10.0        # PPO snap-back: 10x kl_target
        self.entropy_floor = 0.15
        self.entropy_boost = 4.0
        self._guard_rejections = 0
        self._last_update_rejected = False
        # PPO-only: standard early stopping. Once the approx KL to the
        # rollout policy passes ppo_early_stop_mult x target, stop taking
        # further epochs/batches but KEEP the progress so far. The snap-back
        # guard above stays as the catastrophic backstop (10x target); without
        # early stopping, ordinary 4-epoch drift trips it constantly (the
        # 2026-09-22 smoke rejected 347/706 PPO updates).
        self.ppo_early_stop_mult = 3.0
        # Burst mode (widened collector): update(episode_data) only STORES;
        # the trainer calls ppo_update_burst() once per collected burst so the
        # whole burst becomes one classical PPO rollout (play-time old_logp,
        # GAE over all steps, 4 epochs of minibatches).
        self.ppo_burst_mode = ppo_burst_mode

        self.backbone = TransformerBackbone(obs_dim=obs_dim, d_model=d_model).to(self.device)
        self.moe_policy = MoEPolicyHead(
            d_model, num_actions, num_experts=num_experts, top_k=top_k
        ).to(self.device)
        self.value_head = ValueHead(d_model).to(self.device)

        # Single nn.Module surface for EWC (backbone + MoE policy only; value
        # head is excluded since Fisher is a property of the policy).
        self.policy_module = PolicyModule(self.backbone, self.moe_policy)

        self.optimizer = torch.optim.Adam(self._all_params(), lr=lr)
        self.rollout_buffer = RolloutBuffer(max_size=rollout_capacity)

        # GRPO state: episode group buffer + frozen reference policy.
        # The reference nets are created lazily on the first GRPO update (and
        # after load()) so PPO-mode agents pay no memory cost.
        self._episode_buffer: list[dict] = []
        self._grpo_update_count = 0
        self.ref_backbone: TransformerBackbone | None = None
        self.ref_moe_policy: MoEPolicyHead | None = None

    def _all_params(self):
        return (
            list(self.backbone.parameters())
            + list(self.moe_policy.parameters())
            + list(self.value_head.parameters())
        )

    def select_action(self, obs: np.ndarray, action_mask: np.ndarray, **kwargs) -> int:
        if action_mask.sum() == 0:
            return 0

        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            mask_t = torch.FloatTensor(action_mask).unsqueeze(0).to(self.device)
            features = self.backbone(obs_t)
            log_probs, _ = self.moe_policy(features, mask_t)
            value = self.value_head(features)

            probs = log_probs.exp() * mask_t
            if torch.isnan(probs).any() or probs.sum() < 1e-10:
                legal = np.where(action_mask > 0)[0]
                action = int(np.random.choice(legal))
                self._last_log_prob = -float(np.log(len(legal)))
                self._last_value = 0.0
                return action

            probs = probs + 1e-8 * mask_t
            probs = probs / probs.sum(dim=-1, keepdim=True)

            dist = torch.distributions.Categorical(probs)
            action = dist.sample()

            self._last_log_prob = log_probs[0, action.item()].item()
            self._last_value = value.item()

        return action.item()

    def select_actions_batch(
        self, obs_batch: np.ndarray, mask_batch: np.ndarray
    ) -> list[int]:
        """Sample actions for a batch of observations in ONE forward pass.

        Used by the vectorized collector: K concurrent games awaiting the
        learner become a single (K, obs_dim) forward instead of K batch-1
        forwards. Semantics match select_action (Categorical sampling over
        masked probabilities with the same epsilon/renormalization).
        """
        with torch.no_grad():
            obs_t = torch.FloatTensor(obs_batch).to(self.device)
            mask_t = torch.FloatTensor(mask_batch).to(self.device)
            features = self.backbone(obs_t)
            log_probs, _ = self.moe_policy(features, mask_t)

            probs = log_probs.exp() * mask_t
            probs = probs + 1e-8 * mask_t
            row_sums = probs.sum(dim=-1, keepdim=True)

        actions: list[int] = []
        for i in range(obs_batch.shape[0]):
            row = probs[i]
            if torch.isnan(row).any() or row_sums[i].item() < 1e-10:
                legal = np.where(mask_batch[i] > 0)[0]
                actions.append(int(np.random.choice(legal)) if len(legal) else 0)
                continue
            dist = torch.distributions.Categorical(row / row_sums[i])
            actions.append(int(dist.sample().item()))
        return actions

    def select_actions_batch_info(
        self, obs_batch: np.ndarray, mask_batch: np.ndarray
    ) -> tuple[list[int], list[float], list[float]]:
        """Batched action selection that also returns PLAY-TIME stamps.

        Returns (actions, log_probs, values): for each row, the sampled
        action, the log-probability the CURRENT policy assigned to it at this
        moment, and the value head's estimate. The stamps are what the
        widened collector records into trajectories so later updates can
        importance-correct against the true behavior policy.

        Every returned stamp is guaranteed finite: the degenerate-probs
        fallback (random legal action) stamps logp = -log(n_legal), value 0.
        """
        with torch.no_grad():
            obs_t = torch.FloatTensor(obs_batch).to(self.device)
            mask_t = torch.FloatTensor(mask_batch).to(self.device)
            features = self.backbone(obs_t)
            log_probs, _ = self.moe_policy(features, mask_t)
            values = self.value_head(features)

            probs = log_probs.exp() * mask_t
            probs = probs + 1e-8 * mask_t
            row_sums = probs.sum(dim=-1, keepdim=True)

        actions: list[int] = []
        logps: list[float] = []
        vals: list[float] = []
        for i in range(obs_batch.shape[0]):
            row = probs[i]
            v = float(values[i].item())
            if not math.isfinite(v):
                v = 0.0
            if torch.isnan(row).any() or row_sums[i].item() < 1e-10:
                legal = np.where(mask_batch[i] > 0)[0]
                a = int(np.random.choice(legal)) if len(legal) else 0
                actions.append(a)
                logps.append(-math.log(max(len(legal), 1)))
                vals.append(0.0)
                continue
            norm = row / row_sums[i]
            dist = torch.distributions.Categorical(norm)
            a = int(dist.sample().item())
            lp = float(torch.log(norm[a].clamp(min=1e-12)).item())
            if not math.isfinite(lp):
                legal = np.where(mask_batch[i] > 0)[0]
                lp = -math.log(max(len(legal), 1))
            actions.append(a)
            logps.append(lp)
            vals.append(v)
        return actions, logps, vals

    def get_gating_weights(self, obs: np.ndarray) -> np.ndarray:
        """Get gating weights for visualization/analysis."""
        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            features = self.backbone(obs_t)
            weights, _ = self.moe_policy.gating(features)
        return weights.cpu().numpy()[0]

    def initialize_from_experts(self, expert_agents: list[BaseAgent]) -> None:
        """Warm-start expert heads from Phase 1 agents' policy heads.

        Looks for ``policy_head.fc`` (PPO/GRPO/DPO/SAC.actor_head pattern) or
        ``actor_head.fc`` (SAC) or ``network.policy_head.fc`` (PPOAgent).
        Expert i gets agent[i]'s policy head weights, padded by leaving the
        rest at random init when fewer agents than experts are provided.
        """
        for i, agent in enumerate(expert_agents[: len(self.moe_policy.experts)]):
            ph_fc = self._extract_policy_head_fc(agent)
            if ph_fc is None:
                continue
            expert = self.moe_policy.experts[i]
            if ph_fc.weight.shape != expert.weight.shape:
                # e.g. d_model=512 student vs d_model=256 teachers: weight
                # copy is impossible; knowledge transfer must come from
                # distillation instead.
                print(f"  [warn] expert {i} ({agent.agent_id}): teacher head "
                      f"{tuple(ph_fc.weight.shape)} incompatible with expert "
                      f"{tuple(expert.weight.shape)}; skipping warm-start "
                      f"(rely on distillation).")
                continue
            expert.weight.data.copy_(ph_fc.weight.data)
            expert.bias.data.copy_(ph_fc.bias.data)

    @staticmethod
    def _extract_policy_head_fc(agent: BaseAgent) -> nn.Linear | None:
        """Find the Linear layer that maps features -> action logits."""
        if hasattr(agent, "policy_head") and hasattr(agent.policy_head, "fc"):
            return agent.policy_head.fc
        if hasattr(agent, "actor_head") and hasattr(agent.actor_head, "fc"):
            return agent.actor_head.fc
        if hasattr(agent, "network") and hasattr(agent.network, "policy_head"):
            ph = agent.network.policy_head
            if hasattr(ph, "fc"):
                return ph.fc
        # DREAM uses StrategyNetwork.head which is a plain Linear (not wrapped in MaskedPolicyHead).
        if hasattr(agent, "strategy_net") and hasattr(agent.strategy_net, "head"):
            return agent.strategy_net.head
        return None

    def update(self, **kwargs) -> dict[str, float]:
        """Update the MoE super-agent (PPO or GRPO depending on ``self.algo``).

        Optional kwargs:
            episode_data: dict with 'trajectory' key (list of per-step dicts).
                Learner steps (player_idx == 0) are added to the rollout buffer
                (PPO) or the episode group buffer (GRPO).
            extra_loss_fn: callable returning a scalar tensor (e.g. EWC penalty).
        """
        if self.algo == "grpo":
            return self._grpo_collect_and_update(**kwargs)

        episode_data = kwargs.get("episode_data")
        extra_loss_fn = kwargs.get("extra_loss_fn")
        if episode_data:
            self._store_episode(episode_data)

        if self.ppo_burst_mode:
            return {}  # store-only; the trainer calls ppo_update_burst()

        if self.rollout_buffer.size < self.batch_size:
            return {}
        return self._ppo_update(extra_loss_fn)

    def ppo_update_burst(self, extra_loss_fn=None) -> dict[str, float]:
        """One classical PPO update over EVERYTHING currently in the buffer.

        Burst mode: the widened collector stores a full burst (M blocks x
        block_size games, all played by the same weights with play-time
        old_log_prob/value stamps), then the trainer calls this once. GAE runs
        over the whole rollout, followed by ppo_epochs of shuffled minibatches
        with epoch-boundary early-stop / snap-back guards.
        """
        if self.rollout_buffer.size == 0:
            return {}
        return self._ppo_update(extra_loss_fn)

    def _ppo_update(self, extra_loss_fn=None) -> dict[str, float]:
        # Collapse guard (PPO snap-back): snapshot the policy that collected
        # this rollout; if the full-buffer approx KL to it exceeds
        # kl_guard_mult x target at an epoch boundary, restore the snapshot
        # and abandon the rest of the update.
        snapshot = {
            "backbone": copy.deepcopy(self.backbone.state_dict()),
            "moe_policy": copy.deepcopy(self.moe_policy.state_dict()),
            "value_head": copy.deepcopy(self.value_head.state_dict()),
        }

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_lb = 0.0
        total_extra = 0.0
        total_loss = 0.0
        entropy_boosted = 0.0
        num_updates = 0
        guard_rejected = 0.0
        early_stopped = 0.0
        approx_kl = 0.0

        skipped_steps = 0

        try:
            for _ in range(self.ppo_epochs):
                batches = self.rollout_buffer.get_batches(
                    self.batch_size, self.gamma, self.gae_lambda,
                )
                for batch in batches:
                    metrics = self._update_step(batch, extra_loss_fn=extra_loss_fn)
                    if metrics.get("skipped"):
                        # Non-finite loss or gradient: the step was NOT taken
                        # (gate fires before optimizer.step so Adam's moments
                        # stay clean). Count it and move on.
                        skipped_steps += 1
                        continue
                    total_policy_loss += metrics["policy_loss"]
                    total_value_loss += metrics["value_loss"]
                    total_entropy += metrics["entropy"]
                    total_lb += metrics["lb_loss"]
                    total_extra += metrics.get("extra_loss", 0.0)
                    total_loss += metrics["total_loss"]
                    entropy_boosted = max(entropy_boosted, metrics["entropy_boosted"])
                    num_updates += 1

                # Drift checks at epoch boundaries, measured over the WHOLE
                # buffer (a 64-sample minibatch KL estimate is too noisy: it
                # trips the guard on flukes; the full-buffer estimate is
                # smooth). NaN CANNOT pass: the isfinite check comes first.
                approx_kl = self._ppo_buffer_kl()
                if not math.isfinite(approx_kl) or (
                    approx_kl > self.kl_guard_mult * self.kl_target
                ):
                    # Catastrophic update in progress: throw it away entirely.
                    self.backbone.load_state_dict(snapshot["backbone"])
                    self.moe_policy.load_state_dict(snapshot["moe_policy"])
                    self.value_head.load_state_dict(snapshot["value_head"])
                    self._guard_rejections += 1
                    guard_rejected = 1.0
                    approx_kl = float(approx_kl) if math.isfinite(approx_kl) else -1.0
                    break
                if approx_kl > self.ppo_early_stop_mult * self.kl_target:
                    # Standard PPO early stopping: enough drift for this
                    # rollout; keep the applied epochs, skip the rest.
                    early_stopped = 1.0
                    break
        finally:
            # A rejected/aborted update must never leave stale steps behind to
            # contaminate the next rollout.
            self.rollout_buffer.clear()

        self._last_update_rejected = bool(guard_rejected)
        if num_updates == 0:
            return {}

        return {
            "train/policy_loss": total_policy_loss / num_updates,
            "train/value_loss": total_value_loss / num_updates,
            "train/entropy": total_entropy / num_updates,
            "train/lb_loss": total_lb / num_updates,
            "train/extra_loss": total_extra / num_updates,
            "train/total_loss": total_loss / num_updates,
            "train/approx_kl": approx_kl,
            "train/guard_rejected": guard_rejected,
            "train/guard_rejections_total": float(self._guard_rejections),
            "train/entropy_boosted": entropy_boosted,
            "train/early_stopped": early_stopped,
            "train/skipped_steps": float(skipped_steps),
        }

    def _ppo_buffer_kl(self, chunk_size: int = 4096) -> float:
        """Approx KL between the current policy and the rollout-time policy,
        measured over the ENTIRE rollout buffer (no-grad, chunked).

        E[old_log_prob - new_log_prob] over the taken actions - the standard
        PPO drift estimator, but full-buffer so it is smooth enough to gate
        early stopping and the catastrophic snap-back on. Chunked so a burst
        buffer (~17k rows x 512 obs) never spikes activation memory.
        """
        samples = self.rollout_buffer.buffer
        if not samples:
            return 0.0
        # eval() for the measurement: the transformer has dropout, and a guard
        # must compare policies deterministically, not through dropout noise.
        was_training = self.backbone.training
        self.backbone.eval()
        self.moe_policy.eval()
        total, count = 0.0, 0
        try:
            with torch.no_grad():
                for lo in range(0, len(samples), chunk_size):
                    part = samples[lo:lo + chunk_size]
                    obs = torch.FloatTensor(np.stack([s.obs for s in part])).to(self.device)
                    masks = torch.FloatTensor(np.stack([s.action_mask for s in part])).to(self.device)
                    actions = torch.LongTensor([s.action for s in part]).to(self.device)
                    old_log_probs = torch.FloatTensor([s.log_prob for s in part]).to(self.device)
                    features = self.backbone(obs)
                    log_probs, _ = self.moe_policy(features, masks)
                    new_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
                    total += float((old_log_probs - new_log_probs).sum().item())
                    count += len(part)
        finally:
            if was_training:
                self.backbone.train()
                self.moe_policy.train()
        return total / count

    def _store_episode(self, episode_data: dict) -> None:
        """Store the learner's steps into the rollout buffer.

        PLAY-TIME stamps win: when the collector recorded old_log_prob/value
        during the game (widened collection), those are the honest record of
        the policy that actually chose the moves - re-stamping with current
        weights would silently relabel stale data as fresh (the exact
        bookkeeping flaw behind the 2026-09-29 PPO failure at burst scale).
        Steps without stamps (legacy callers, tests) fall back to a fresh
        no_grad pass, matching the old behavior.
        """
        trajectory = episode_data.get("trajectory", [])
        learner_steps = [s for s in trajectory if s["player_idx"] == 0]
        if not learner_steps:
            return

        have_stamps = all(
            "old_log_prob" in s and "value" in s
            and math.isfinite(float(s["old_log_prob"]))
            and math.isfinite(float(s["value"]))
            for s in learner_steps
        )
        if have_stamps:
            for step in learner_steps:
                self.rollout_buffer.add(RolloutSample(
                    obs=step["obs"],
                    action=step["action"],
                    action_mask=step["action_mask"],
                    reward=step["reward"],
                    value=float(step["value"]),
                    log_prob=float(step["old_log_prob"]),
                    done=(step is learner_steps[-1]),
                ))
            return

        obs_batch = np.stack([s["obs"] for s in learner_steps])
        mask_batch = np.stack([s["action_mask"] for s in learner_steps])
        actions = [s["action"] for s in learner_steps]

        with torch.no_grad():
            obs_t = torch.FloatTensor(obs_batch).to(self.device)
            mask_t = torch.FloatTensor(mask_batch).to(self.device)
            features = self.backbone(obs_t)
            log_probs, _ = self.moe_policy(features, mask_t)
            values = self.value_head(features)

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

    # ------------------------------------------------------------------
    # GRPO mode (Experiment 2): group-relative advantages, no value head.
    # Port of GRPOAgent.update onto the MoE architecture, plus the
    # MoE-specific load-balancing loss.
    # ------------------------------------------------------------------

    def _ensure_reference(self) -> None:
        """Create (or leave in place) the frozen reference copy of the policy."""
        if self.ref_backbone is None:
            self.ref_backbone = copy.deepcopy(self.backbone)
            self.ref_moe_policy = copy.deepcopy(self.moe_policy)
            for p in self.ref_backbone.parameters():
                p.requires_grad = False
            for p in self.ref_moe_policy.parameters():
                p.requires_grad = False

    def _refresh_reference(self) -> None:
        self._ensure_reference()
        self.ref_backbone.load_state_dict(self.backbone.state_dict())
        self.ref_moe_policy.load_state_dict(self.moe_policy.state_dict())

    def _grpo_collect_and_update(self, **kwargs) -> dict[str, float]:
        """Accumulate episodes; fire one GRPO update per full group."""
        episode_data = kwargs.get("episode_data")
        extra_loss_fn = kwargs.get("extra_loss_fn")

        if episode_data:
            trajectory = episode_data.get("trajectory", [])
            learner_steps = [s for s in trajectory if s["player_idx"] == 0]
            if learner_steps:
                self._episode_buffer.append({
                    "steps": learner_steps,
                    "return": float(sum(s["reward"] for s in learner_steps)),
                })

        if len(self._episode_buffer) < self.group_size:
            return {}

        group = self._episode_buffer[: self.group_size]
        self._episode_buffer = self._episode_buffer[self.group_size:]
        return self._grpo_update(group, extra_loss_fn=extra_loss_fn)

    def _grpo_update(self, group: list[dict], extra_loss_fn=None) -> dict[str, float]:
        self._ensure_reference()

        # Group-relative advantages: every step in a game shares its game's
        # advantage. The group mean is "my typical result vs this block's
        # opponent", so opponent difficulty cancels out by construction.
        returns = np.array([ep["return"] for ep in group], dtype=np.float32)
        advantages = (returns - returns.mean()) / (returns.std() + 1e-8)

        all_obs, all_masks, all_actions, all_advs, all_old_logp = [], [], [], [], []
        for ep, adv in zip(group, advantages):
            for step in ep["steps"]:
                all_obs.append(step["obs"])
                all_masks.append(step["action_mask"])
                all_actions.append(step["action"])
                all_advs.append(adv)
                all_old_logp.append(step.get("old_log_prob"))

        if not all_obs:
            return {}

        obs_t = torch.FloatTensor(np.stack(all_obs)).to(self.device)
        masks_t = torch.FloatTensor(np.stack(all_masks)).to(self.device)
        actions_t = torch.LongTensor(all_actions).to(self.device)
        advs_t = torch.FloatTensor(all_advs).to(self.device)

        # "Old" log probs = the policy that COLLECTED this group. With the
        # widened collector the steps carry play-time stamps (the group may be
        # a few updates stale by the time its turn comes; the ratio corrects
        # that). Legacy callers without stamps fall back to a fresh no_grad
        # pass with the current weights (ratio starts at exactly 1.0).
        have_stamps = all(
            lp is not None and math.isfinite(float(lp)) for lp in all_old_logp
        )
        if have_stamps:
            old_action_log_probs = torch.FloatTensor(
                [float(lp) for lp in all_old_logp]
            ).to(self.device)
        else:
            with torch.no_grad():
                old_features = self.backbone(obs_t)
                old_log_probs, _ = self.moe_policy(old_features, masks_t)
                old_action_log_probs = old_log_probs.gather(
                    1, actions_t.unsqueeze(1)
                ).squeeze(1)

        features = self.backbone(obs_t)
        log_probs, lb_loss = self.moe_policy(features, masks_t)
        action_log_probs = log_probs.gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # Clipped surrogate. The clamp makes exp() overflow IMPOSSIBLE
        # (post-mortem of the 2026-09-29 PPO-branch NaN explosion).
        ratio = (action_log_probs - old_action_log_probs).clamp(-20.0, 20.0).exp()
        surr1 = ratio * advs_t
        surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advs_t
        policy_loss = -torch.min(surr1, surr2).mean()

        # KL penalty vs the frozen reference policy (soft leash in the loss;
        # NOT the hard guard - the guard is per-update drift, measured below).
        with torch.no_grad():
            ref_features = self.ref_backbone(obs_t)
            ref_log_probs, _ = self.ref_moe_policy(ref_features, masks_t)

        probs = log_probs.exp().clamp(min=1e-8)
        safe_log_probs = torch.where(
            probs > 1e-8, log_probs, torch.zeros_like(log_probs)
        )
        safe_ref_log_probs = torch.where(
            probs > 1e-8, ref_log_probs, torch.zeros_like(ref_log_probs)
        )
        kl = (probs * (safe_log_probs - safe_ref_log_probs)).sum(dim=-1).mean()

        entropy = -(probs * safe_log_probs).sum(dim=-1).mean()

        kl_value = float(kl.item())
        entropy_value = float(entropy.item())

        # Guard 4: entropy floor. Late-run entropy decay left no exploration
        # to recover with; boost the bonus while entropy sits below the floor.
        effective_entropy_coeff = self.entropy_coeff
        entropy_boosted = 0.0
        if entropy_value < self.entropy_floor:
            effective_entropy_coeff = self.entropy_coeff * self.entropy_boost
            entropy_boosted = 1.0

        loss = (
            policy_loss
            + self.kl_coeff * kl
            - effective_entropy_coeff * entropy
            + self.lb_coeff * lb_loss
        )

        extra_loss_value = 0.0
        if extra_loss_fn is not None:
            extra = extra_loss_fn()
            if extra is not None and torch.is_tensor(extra):
                loss = loss + extra
                extra_loss_value = float(extra.detach().cpu().item())

        def _rejected_metrics() -> dict[str, float]:
            self._guard_rejections += 1
            self._last_update_rejected = True
            self._grpo_update_count += 1
            return {
                "train/kl": kl_value if math.isfinite(kl_value) else -1.0,
                "train/kl_coeff": self.kl_coeff,
                "train/entropy": entropy_value if math.isfinite(entropy_value) else -1.0,
                "train/group_return_mean": float(returns.mean()),
                "train/group_return_std": float(returns.std()),
                "train/group_steps": float(len(all_obs)),
                "train/guard_rejected": 1.0,
                "train/guard_rejections_total": float(self._guard_rejections),
                "train/drift": -1.0,
            }

        # Guard 1: gradient gate. A non-finite loss or gradient must never
        # reach optimizer.step - Adam's momentum buffers would absorb the NaN
        # and re-poison the weights on every later step.
        if not torch.isfinite(loss):
            self.optimizer.zero_grad(set_to_none=True)
            return _rejected_metrics()

        pre_update = {
            "backbone": copy.deepcopy(self.backbone.state_dict()),
            "moe_policy": copy.deepcopy(self.moe_policy.state_dict()),
        }

        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(self._all_params(), self.max_grad_norm)
        if not torch.isfinite(grad_norm):
            self.optimizer.zero_grad(set_to_none=True)
            return _rejected_metrics()
        self.optimizer.step()

        # Guard 2: per-update drift ceiling. Measure what THIS step actually
        # did to the policy, against the policy that collected the group. A
        # normal full-scale step moves ~O(0.1); the ceiling (calibrated at
        # full scale, --drift-ceiling) only catches genuine wreckage. NaN
        # cannot pass: isfinite comes first. (The old guard compared against
        # the ancient frozen reference with a smoke-calibrated 10x0.01
        # tripwire and rejected 53% of NORMAL updates.)
        was_training = self.backbone.training
        self.backbone.eval()
        self.moe_policy.eval()
        try:
            with torch.no_grad():
                new_features = self.backbone(obs_t)
                new_log_probs, _ = self.moe_policy(new_features, masks_t)
                new_action_logp = new_log_probs.gather(
                    1, actions_t.unsqueeze(1)
                ).squeeze(1)
                drift = float((old_action_log_probs - new_action_logp).mean().item())
        finally:
            if was_training:
                self.backbone.train()
                self.moe_policy.train()

        if not math.isfinite(drift) or drift > self.drift_ceiling:
            self.backbone.load_state_dict(pre_update["backbone"])
            self.moe_policy.load_state_dict(pre_update["moe_policy"])
            return _rejected_metrics()

        # Adaptive KL coefficient (thermostat) on the reference-KL penalty.
        if kl_value > self.kl_target * 1.5:
            self.kl_coeff *= 2.0
        elif kl_value < self.kl_target / 1.5:
            self.kl_coeff *= 0.5
        self.kl_coeff = max(1e-5, min(1.0, self.kl_coeff))

        self._grpo_update_count += 1
        self._last_update_rejected = False
        # Guard 3: scheduled-with-veto reference refresh. Refresh on the
        # interval UNLESS this update was rejected (handled above by early
        # return): a veto delays the refresh one cycle; it can never freeze
        # the anchor forever the way the old "only after a healthy-KL update"
        # rule did.
        if self._grpo_update_count % self.ref_update_interval == 0:
            self._refresh_reference()

        return {
            "train/policy_loss": policy_loss.item(),
            "train/kl": kl_value,
            "train/kl_coeff": self.kl_coeff,
            "train/entropy": entropy_value,
            "train/lb_loss": lb_loss.item(),
            "train/extra_loss": extra_loss_value,
            "train/group_return_mean": float(returns.mean()),
            "train/group_return_std": float(returns.std()),
            "train/group_steps": float(len(all_obs)),
            "train/guard_rejected": 0.0,
            "train/guard_rejections_total": float(self._guard_rejections),
            "train/entropy_boosted": entropy_boosted,
            "train/drift": drift,
        }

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

        features = self.backbone(obs)
        log_probs, lb_loss = self.moe_policy(features, masks)
        values = self.value_head(features)

        action_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)

        # PPO clipped surrogate. The clamp makes exp() overflow IMPOSSIBLE:
        # the 2026-09-29 explosion was exp(new-old) with a near-zero old
        # probability blowing the loss to 1e34 and the weights to NaN.
        ratio = (action_log_probs - old_log_probs).clamp(-20.0, 20.0).exp()
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()

        value_loss = F.mse_loss(values, returns)

        probs = log_probs.exp().clamp(min=1e-8)
        safe_log_probs = torch.where(probs > 1e-8, log_probs, torch.zeros_like(log_probs))
        entropy = -(probs * safe_log_probs).sum(dim=-1).mean()

        # Collapse guard 3 (shared with GRPO): entropy floor.
        effective_entropy_coeff = self.entropy_coeff
        entropy_boosted = 0.0
        if entropy.item() < self.entropy_floor:
            effective_entropy_coeff = self.entropy_coeff * self.entropy_boost
            entropy_boosted = 1.0

        loss = (
            policy_loss
            + self.value_coeff * value_loss
            - effective_entropy_coeff * entropy
            + self.lb_coeff * lb_loss
        )

        extra_loss_value = 0.0
        if extra_loss_fn is not None:
            extra = extra_loss_fn()
            if extra is not None and torch.is_tensor(extra):
                loss = loss + extra
                extra_loss_value = float(extra.detach().cpu().item())

        # Gradient gate: a non-finite loss or gradient must NEVER reach
        # optimizer.step - Adam's momentum buffers would absorb the NaN and
        # re-poison the weights on every later step even after a snap-back.
        if not torch.isfinite(loss):
            self.optimizer.zero_grad(set_to_none=True)
            return {"skipped": 1.0}
        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(self._all_params(), self.max_grad_norm)
        if not torch.isfinite(grad_norm):
            self.optimizer.zero_grad(set_to_none=True)
            return {"skipped": 1.0}
        self.optimizer.step()

        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.item(),
            "lb_loss": lb_loss.item(),
            "extra_loss": extra_loss_value,
            "total_loss": loss.item(),
            "entropy_boosted": entropy_boosted,
        }

    def save(self, path: Path | str) -> None:
        torch.save({
            "backbone": self.backbone.state_dict(),
            "moe_policy": self.moe_policy.state_dict(),
            "value_head": self.value_head.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }, str(path))

    def load(self, path: Path | str) -> None:
        ckpt = torch.load(str(path), map_location=self.device, weights_only=True)
        self.backbone.load_state_dict(ckpt["backbone"])
        self.moe_policy.load_state_dict(ckpt["moe_policy"])
        self.value_head.load_state_dict(ckpt["value_head"])
        if "optimizer" in ckpt:
            try:
                self.optimizer.load_state_dict(ckpt["optimizer"])
            except (ValueError, KeyError):
                pass
        # GRPO mode: rebuild the frozen reference from the loaded weights so
        # the KL leash anchors to the checkpoint, not stale pre-load weights.
        if self.ref_backbone is not None:
            self._refresh_reference()
