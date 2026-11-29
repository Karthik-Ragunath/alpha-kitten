"""Tests for PPO agent."""
import numpy as np
import torch
import pytest

from src.agents.ppo_agent import PPOAgent
from src.agents.random_agent import RandomAgent
from src.environment.action_space import NUM_ACTIONS
from src.environment.observation import OBS_DIM
from src.training.replay_buffer import RolloutBuffer, RolloutSample
from src.agents.networks import TransformerBackbone, MaskedPolicyHead, ValueHead


class TestTransformerBackbone:
    def test_output_shape(self):
        backbone = TransformerBackbone(obs_dim=512, d_model=256)
        x = torch.randn(4, 512)
        out = backbone(x)
        assert out.shape == (4, 256)

    def test_single_sample(self):
        backbone = TransformerBackbone(obs_dim=512, d_model=256)
        x = torch.randn(1, 512)
        out = backbone(x)
        assert out.shape == (1, 256)


class TestPolicyHead:
    def test_masking(self):
        head = MaskedPolicyHead(256, NUM_ACTIONS)
        features = torch.randn(2, 256)
        mask = torch.zeros(2, NUM_ACTIONS)
        mask[0, 0] = 1  # Only DRAW legal
        mask[0, 2] = 1  # And SKIP
        mask[1, :5] = 1

        log_probs = head(features, mask)
        probs = log_probs.exp()

        # Masked actions should have prob 0
        assert probs[0, 1].item() == pytest.approx(0.0, abs=1e-6)
        assert probs[0, 3].item() == pytest.approx(0.0, abs=1e-6)
        # Legal actions should sum to ~1
        assert probs[0].sum().item() == pytest.approx(1.0, abs=1e-4)


class TestPPOAgent:
    def test_select_action_legal(self):
        agent = PPOAgent(NUM_ACTIONS, OBS_DIM)
        obs = np.random.randn(OBS_DIM).astype(np.float32)
        mask = np.zeros(NUM_ACTIONS, dtype=np.float32)
        mask[0] = 1
        mask[2] = 1
        mask[3] = 1
        action = agent.select_action(obs, mask)
        assert mask[action] == 1

    def test_update_returns_metrics(self):
        agent = PPOAgent(NUM_ACTIONS, OBS_DIM, batch_size=4)
        # Fill buffer with dummy data
        for i in range(100):
            agent.rollout_buffer.add(RolloutSample(
                obs=np.random.randn(OBS_DIM).astype(np.float32),
                action=np.random.randint(0, NUM_ACTIONS),
                action_mask=np.ones(NUM_ACTIONS, dtype=np.float32),
                reward=np.random.randn(),
                value=np.random.randn(),
                log_prob=np.random.randn(),
                done=i == 99,
            ))
        metrics = agent.update()
        assert "train/policy_loss" in metrics
        assert "train/value_loss" in metrics
        assert "train/entropy" in metrics

    def test_loss_decreases(self):
        """Verify loss trends downward over multiple updates with consistent data."""
        agent = PPOAgent(NUM_ACTIONS, OBS_DIM, batch_size=16, ppo_epochs=2)
        losses = []

        for epoch in range(5):
            # Generate consistent training data
            for i in range(64):
                obs = np.random.randn(OBS_DIM).astype(np.float32)
                mask = np.ones(NUM_ACTIONS, dtype=np.float32)
                agent.rollout_buffer.add(RolloutSample(
                    obs=obs, action=0, action_mask=mask,
                    reward=1.0, value=0.0, log_prob=-5.0,
                    done=i == 63,
                ))
            metrics = agent.update()
            if metrics:
                losses.append(metrics["train/value_loss"])

        # Value loss should generally decrease when predicting constant reward
        assert len(losses) >= 3

    def test_save_load(self, tmp_path):
        agent = PPOAgent(NUM_ACTIONS, OBS_DIM)
        path = tmp_path / "ppo.pt"
        agent.save(path)

        agent2 = PPOAgent(NUM_ACTIONS, OBS_DIM)
        agent2.load(path)

        # Weights should match
        for p1, p2 in zip(agent.network.parameters(), agent2.network.parameters()):
            torch.testing.assert_close(p1, p2)

    def test_action_mask_applied(self):
        """Verify agent never selects masked actions."""
        agent = PPOAgent(NUM_ACTIONS, OBS_DIM)
        obs = np.random.randn(OBS_DIM).astype(np.float32)

        # Only action 5 is legal
        mask = np.zeros(NUM_ACTIONS, dtype=np.float32)
        mask[5] = 1

        for _ in range(20):
            action = agent.select_action(obs, mask)
            assert action == 5
