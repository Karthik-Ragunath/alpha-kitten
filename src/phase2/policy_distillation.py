"""Policy distillation: transfer knowledge from teacher agents to student."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.agents.base_agent import BaseAgent
from src.agents.networks import TransformerBackbone, MaskedPolicyHead


class PolicyDistiller:
    """Distill knowledge from multiple teacher agents into a student.

    3-stage curriculum:
    1. Individual expert distillation
    2. Mixed teacher distillation
    3. Self-play RL fine-tuning
    """

    def __init__(
        self,
        student_backbone: TransformerBackbone,
        student_policy: nn.Module,
        teachers: list[BaseAgent],
        lr: float = 1e-4,
        temperature: float = 2.0,
        device: str = "cpu",
    ):
        self.student_backbone = student_backbone
        self.student_policy = student_policy
        self.teachers = teachers
        self.temperature = temperature
        self.device = torch.device(device)

        params = list(student_backbone.parameters()) + list(student_policy.parameters())
        self.optimizer = torch.optim.Adam(params, lr=lr)

    def distill_step(
        self,
        obs: torch.Tensor,
        action_masks: torch.Tensor,
        teacher_idx: int | None = None,
    ) -> dict[str, float]:
        """One distillation step.

        If teacher_idx is None, use mixture of all teachers.
        """
        obs = obs.to(self.device)
        action_masks = action_masks.to(self.device)

        # Get teacher logits
        with torch.no_grad():
            if teacher_idx is not None:
                teacher_probs = self._get_teacher_probs(
                    self.teachers[teacher_idx], obs, action_masks,
                )
            else:
                # Mixture of teachers
                all_probs = []
                for teacher in self.teachers:
                    probs = self._get_teacher_probs(teacher, obs, action_masks)
                    all_probs.append(probs)
                teacher_probs = torch.stack(all_probs).mean(dim=0)

        # Student forward pass
        features = self.student_backbone(obs)
        if hasattr(self.student_policy, 'forward'):
            result = self.student_policy(features, action_masks)
            if isinstance(result, tuple):
                student_log_probs = result[0]
            else:
                student_log_probs = result
        else:
            student_log_probs = self.student_policy(features, action_masks)

        # KL divergence loss: KL(teacher || student)
        # = sum(teacher_probs * (log(teacher_probs) - log(student_probs)))
        #
        # Computed manually instead of F.kl_div: student_log_probs is -inf on
        # masked (illegal) actions, and F.kl_div evaluates 0 * -inf = NaN there
        # even though the teacher assigns them zero probability. Replace the
        # -inf entries with 0 first; they only ever pair with teacher_probs=0
        # (teachers respect the same action mask), so the sum is unchanged.
        safe_student_log_probs = torch.where(
            torch.isfinite(student_log_probs),
            student_log_probs,
            torch.zeros_like(student_log_probs),
        )
        teacher_log_probs = (teacher_probs + 1e-8).log()
        kl_loss = (
            (teacher_probs * (teacher_log_probs - safe_student_log_probs))
            .sum(dim=-1)
            .mean()
        )

        self.optimizer.zero_grad()
        kl_loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.student_backbone.parameters()) + list(self.student_policy.parameters()),
            0.5,
        )
        self.optimizer.step()

        return {"distill/kl_loss": kl_loss.item()}

    def _get_teacher_probs(
        self,
        teacher: BaseAgent,
        obs: torch.Tensor,
        action_masks: torch.Tensor,
    ) -> torch.Tensor:
        """Get teacher's action probabilities."""
        batch_size = obs.shape[0]
        probs = torch.zeros(batch_size, action_masks.shape[1], device=self.device)

        for i in range(batch_size):
            obs_np = obs[i].cpu().numpy()
            mask_np = action_masks[i].cpu().numpy()
            # Get action from teacher (sample multiple times to estimate distribution)
            action_counts = np.zeros(action_masks.shape[1])
            n_samples = 20
            for _ in range(n_samples):
                a = teacher.select_action(obs_np, mask_np)
                action_counts[a] += 1
            teacher_probs = action_counts / n_samples
            probs[i] = torch.FloatTensor(teacher_probs).to(self.device)

        return probs


def teacher_forward(
    teacher: BaseAgent,
    obs: torch.Tensor,
    action_masks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact (features, masked logits) from any Phase-1 teacher, batched.

    Replaces the 20-sample Monte-Carlo estimation: reads each teacher's real
    backbone features and pre-softmax logits directly. Illegal actions are
    -inf in the returned logits.
    """
    mask_bool = action_masks.bool()

    def _mask(logits: torch.Tensor) -> torch.Tensor:
        logits = logits.masked_fill(~mask_bool, float("-inf"))
        all_masked = ~mask_bool.any(dim=-1, keepdim=True)
        if all_masked.any():
            logits = torch.where(
                all_masked.expand_as(logits), torch.zeros_like(logits), logits
            )
        return logits

    with torch.no_grad():
        if hasattr(teacher, "network"):  # PPO (ActorCriticNetwork)
            features = teacher.network.backbone(obs)
            logits = teacher.network.policy_head.get_logits(features, action_masks)
        elif hasattr(teacher, "actor_backbone"):  # SAC
            features = teacher.actor_backbone(obs)
            logits = teacher.actor_head.get_logits(features, action_masks)
        elif hasattr(teacher, "strategy_net"):  # DREAM (average strategy)
            features = teacher.strategy_net.backbone(obs)
            logits = _mask(teacher.strategy_net.head(features))
        elif hasattr(teacher, "backbone") and hasattr(teacher, "policy_head"):  # GRPO/DPO
            features = teacher.backbone(obs)
            logits = teacher.policy_head.get_logits(features, action_masks)
        else:
            raise TypeError(
                f"Don't know how to extract logits from {type(teacher).__name__}"
            )
    return features, logits


class PolicyDistillerV2:
    """Expert-aligned, exact-logit distillation (1 expert per teacher).

    Loss per batch (all teachers simultaneously, gate bypassed):

        L = Σᵢ∈NN  KL_T( softmax(exact_logits_i/T) ‖ softmax(expert_i/T) )
          +Σᵢ∈heur KL( sampled_probs_i ‖ softmax(expert_i) )   # HARD targets, T=1
          + λ_feat · Σᵢ∈NN MSE( proj_i(student_features), teacher_i_features )

    - Each expert head chases *its own* teacher (no rotation, no target
      conflicts, no blended-output erosion of the expert<->teacher pairing).
    - The shared backbone gets multi-teacher pressure through the
      simultaneous expert and feature-projection terms.
    - The gating network is untouched: whom-to-trust is learned later in RL.
    - Projection heads are scaffolding, discarded after distillation; they
      also make this work when student d_model != teacher d_model (512 vs
      256), where weight-copy warm-start is impossible.

    Heuristic (non-NN) teachers, e.g. the rule-based bot:
    - No logits exist, so the target is an empirical distribution from
      sampling `select_action` (n_samples per state). NO temperature is
      applied — temperature operates on logits, and fake-softening one-hot
      targets would corrupt them. Hard targets are correct for a (mostly)
      deterministic policy.
    - No features exist, so the feature-MSE term is skipped for that slot.
      Its projection layer is still built (index alignment) but never enters
      the loss: its grads stay None and Adam never touches it.
    """

    def __init__(
        self,
        student_backbone: TransformerBackbone,
        student_policy: nn.Module,  # MoEPolicyHead (has .experts ModuleList)
        teachers: list[BaseAgent],
        lr: float = 1e-4,
        temperature: float = 2.0,
        feat_coeff: float = 0.1,
        teacher_d_model: int = 256,
        device: str = "cpu",
    ):
        assert len(teachers) <= len(student_policy.experts), (
            "need one expert slot per teacher"
        )
        self.student_backbone = student_backbone
        self.student_policy = student_policy
        self.teachers = teachers
        self.temperature = temperature
        self.feat_coeff = feat_coeff
        self.device = torch.device(device)

        student_d_model = student_backbone.d_model
        self.feature_projs = nn.ModuleList([
            nn.Linear(student_d_model, teacher_d_model) for _ in teachers
        ]).to(self.device)

        params = (
            list(student_backbone.parameters())
            + list(student_policy.parameters())
            + list(self.feature_projs.parameters())
        )
        self.optimizer = torch.optim.Adam(params, lr=lr)

    def _heuristic_teacher_probs(
        self,
        teacher: BaseAgent,
        obs: torch.Tensor,
        action_masks: torch.Tensor,
        n_samples: int = 16,
    ) -> torch.Tensor:
        """Empirical action distribution for teachers without a network.

        Multiple samples matter: the rule-based bot is stochastic in its
        Nope (50%) and Shuffle (30%) branches even though it is deterministic
        elsewhere. Sampled actions always respect the mask, so the returned
        distribution never puts mass on an illegal action.
        """
        batch_size = obs.shape[0]
        num_actions = action_masks.shape[1]
        probs = torch.zeros(batch_size, num_actions, device=self.device)
        for b in range(batch_size):
            obs_np = obs[b].cpu().numpy()
            mask_np = action_masks[b].cpu().numpy()
            counts = np.zeros(num_actions)
            for _ in range(n_samples):
                counts[teacher.select_action(obs_np, mask_np)] += 1
            probs[b] = torch.from_numpy(counts / n_samples).float().to(self.device)
        return probs

    def distill_step(
        self,
        obs: torch.Tensor,
        action_masks: torch.Tensor,
    ) -> dict[str, float]:
        """One expert-aligned step over all teachers."""
        obs = obs.to(self.device)
        action_masks = action_masks.to(self.device)
        mask_bool = action_masks.bool()
        T = self.temperature

        student_features = self.student_backbone(obs)

        kl_total = torch.tensor(0.0, device=self.device)
        feat_total = torch.tensor(0.0, device=self.device)
        per_teacher_kl: dict[str, float] = {}

        for i, teacher in enumerate(self.teachers):
            try:
                t_features, t_logits = teacher_forward(teacher, obs, action_masks)
                # Temperature-scaled teacher target (-inf survives division).
                t_probs = F.softmax(t_logits / T, dim=-1)
                student_T = T
            except TypeError:
                # Heuristic teacher (no network): hard sampled targets, NO
                # temperature (T operates on logits, which don't exist; fake-
                # softening one-hots would corrupt them). No features either.
                t_features = None
                t_probs = self._heuristic_teacher_probs(teacher, obs, action_masks)
                student_T = 1.0

            # Student: expert i's own masked distribution — the gate is bypassed.
            s_logits = self.student_policy.experts[i](student_features)
            s_logits = s_logits.masked_fill(~mask_bool, float("-inf"))
            s_log_probs = F.log_softmax(s_logits / student_T, dim=-1)

            # KL(teacher || student) with -inf-safe handling: illegal entries
            # pair a zero teacher prob with -inf student log-prob (0 * -inf).
            safe_s_log_probs = torch.where(
                torch.isfinite(s_log_probs), s_log_probs,
                torch.zeros_like(s_log_probs),
            )
            t_log_probs = (t_probs + 1e-8).log()
            kl_i = (
                (t_probs * (t_log_probs - safe_s_log_probs)).sum(dim=-1).mean()
            )
            kl_total = kl_total + kl_i
            per_teacher_kl[f"distill_v2/kl_{teacher.agent_id}"] = kl_i.item()

            # Feature alignment only where teacher features exist (NN teachers).
            if t_features is not None:
                feat_total = feat_total + F.mse_loss(
                    self.feature_projs[i](student_features), t_features.detach()
                )

        loss = kl_total + self.feat_coeff * feat_total

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.student_backbone.parameters())
            + list(self.student_policy.parameters())
            + list(self.feature_projs.parameters()),
            0.5,
        )
        self.optimizer.step()

        metrics = {
            "distill_v2/kl_total": kl_total.item(),
            "distill_v2/feat_mse": feat_total.item(),
            "distill_v2/loss": loss.item(),
        }
        metrics.update(per_teacher_kl)
        return metrics
