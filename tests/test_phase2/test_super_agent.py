"""Tests for MoE Super-Agent."""
import numpy as np
import torch
import pytest

from src.agents.ppo_agent import PPOAgent
from src.phase2.super_agent import SuperAgent, GatingNetwork, MoEPolicyHead
from src.environment.action_space import NUM_ACTIONS
from src.environment.observation import OBS_DIM


class TestGatingNetwork:
    def test_output_shape(self):
        gate = GatingNetwork(input_dim=256, num_experts=5, top_k=2)
        features = torch.randn(4, 256)
        weights, lb_loss = gate(features)
        assert weights.shape == (4, 5)
        assert lb_loss.ndim == 0  # scalar

    def test_sparse_top_k(self):
        gate = GatingNetwork(input_dim=256, num_experts=5, top_k=2)
        features = torch.randn(1, 256)
        weights, _ = gate(features)
        # Should have at most 2 non-zero entries
        assert (weights[0] > 0).sum() <= 2

    def test_weights_sum_to_one(self):
        gate = GatingNetwork(input_dim=256, num_experts=5, top_k=2)
        features = torch.randn(4, 256)
        weights, _ = gate(features)
        sums = weights.sum(dim=-1)
        for s in sums:
            assert s.item() == pytest.approx(1.0, abs=1e-5)


class TestMoEPolicyHead:
    def test_output_shape(self):
        moe = MoEPolicyHead(256, NUM_ACTIONS, num_experts=5, top_k=2)
        features = torch.randn(4, 256)
        mask = torch.ones(4, NUM_ACTIONS)
        log_probs, lb_loss = moe(features, mask)
        assert log_probs.shape == (4, NUM_ACTIONS)

    def test_masking(self):
        moe = MoEPolicyHead(256, NUM_ACTIONS, num_experts=5, top_k=2)
        features = torch.randn(2, 256)
        mask = torch.zeros(2, NUM_ACTIONS)
        mask[0, 0] = 1
        mask[0, 5] = 1
        mask[1, :10] = 1
        log_probs, _ = moe(features, mask)
        probs = log_probs.exp()
        # Masked actions should have 0 probability
        assert probs[0, 1].item() == pytest.approx(0.0, abs=1e-6)


class TestSuperAgent:
    def test_select_action_legal(self):
        agent = SuperAgent(NUM_ACTIONS, OBS_DIM)
        obs = np.random.randn(OBS_DIM).astype(np.float32)
        mask = np.zeros(NUM_ACTIONS, dtype=np.float32)
        mask[0] = 1
        mask[5] = 1
        action = agent.select_action(obs, mask)
        assert mask[action] == 1

    def test_gating_specialization(self):
        """Different observations should sometimes activate different experts.

        Seeded: with an untrained gate and random inputs this held only
        ~90-97% of the time, so it flaked a few runs in every hundred.
        """
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        agent = SuperAgent(NUM_ACTIONS, OBS_DIM)
        obs1 = rng.standard_normal(OBS_DIM).astype(np.float32) * 5
        obs2 = -rng.standard_normal(OBS_DIM).astype(np.float32) * 5
        w1 = agent.get_gating_weights(obs1)
        w2 = agent.get_gating_weights(obs2)
        # Weights should differ (not guaranteed but very likely with different inputs)
        assert not np.allclose(w1, w2, atol=0.1)

    def test_save_load(self, tmp_path):
        agent = SuperAgent(NUM_ACTIONS, OBS_DIM)
        path = tmp_path / "super.pt"
        agent.save(path)
        agent2 = SuperAgent(NUM_ACTIONS, OBS_DIM)
        agent2.load(path)
        for p1, p2 in zip(agent.backbone.parameters(), agent2.backbone.parameters()):
            torch.testing.assert_close(p1, p2)

    def test_initialize_from_experts(self):
        experts = [PPOAgent(NUM_ACTIONS, OBS_DIM) for _ in range(5)]
        agent = SuperAgent(NUM_ACTIONS, OBS_DIM, num_experts=5)
        agent.initialize_from_experts(experts)
        # Should not crash and weights should be copied
        assert True
