"""Tests for policy distillation."""
import numpy as np
import torch
import pytest

from src.agents.random_agent import RandomAgent
from src.agents.networks import TransformerBackbone, MaskedPolicyHead
from src.phase2.policy_distillation import PolicyDistiller
from src.environment.action_space import NUM_ACTIONS
from src.environment.observation import OBS_DIM


class TestPolicyDistiller:
    def test_distill_step_runs(self):
        backbone = TransformerBackbone(OBS_DIM, d_model=256)
        policy = MaskedPolicyHead(256, NUM_ACTIONS)
        teachers = [RandomAgent(NUM_ACTIONS, OBS_DIM, seed=i) for i in range(3)]
        distiller = PolicyDistiller(backbone, policy, teachers)

        obs = torch.randn(4, OBS_DIM)
        masks = torch.ones(4, NUM_ACTIONS)
        metrics = distiller.distill_step(obs, masks, teacher_idx=0)
        assert "distill/kl_loss" in metrics
        assert np.isfinite(metrics["distill/kl_loss"])

    def test_mixed_teacher_distillation(self):
        backbone = TransformerBackbone(OBS_DIM, d_model=256)
        policy = MaskedPolicyHead(256, NUM_ACTIONS)
        teachers = [RandomAgent(NUM_ACTIONS, OBS_DIM, seed=i) for i in range(3)]
        distiller = PolicyDistiller(backbone, policy, teachers)

        obs = torch.randn(4, OBS_DIM)
        masks = torch.ones(4, NUM_ACTIONS)
        # Mixed teachers (teacher_idx=None)
        metrics = distiller.distill_step(obs, masks, teacher_idx=None)
        assert "distill/kl_loss" in metrics

    def test_distill_step_finite_with_partial_masks(self):
        """Realistic masks (mostly illegal actions) must not produce NaN KL.

        Regression test: student log-probs are -inf on masked actions, and
        F.kl_div evaluated 0 * -inf = NaN there even though the teacher gives
        those actions zero probability.
        """
        backbone = TransformerBackbone(OBS_DIM, d_model=256)
        policy = MaskedPolicyHead(256, NUM_ACTIONS)
        teachers = [RandomAgent(NUM_ACTIONS, OBS_DIM, seed=i) for i in range(3)]
        distiller = PolicyDistiller(backbone, policy, teachers)

        rng = np.random.default_rng(0)
        obs = torch.randn(4, OBS_DIM)
        masks = torch.zeros(4, NUM_ACTIONS)
        for i in range(4):
            legal = rng.choice(NUM_ACTIONS, size=5, replace=False)
            masks[i, legal] = 1.0

        for teacher_idx in [0, None]:
            metrics = distiller.distill_step(obs, masks, teacher_idx=teacher_idx)
            assert np.isfinite(metrics["distill/kl_loss"]), (
                f"NaN KL with partial masks (teacher_idx={teacher_idx})"
            )
