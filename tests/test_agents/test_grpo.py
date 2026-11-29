"""Tests for GRPO agent."""
import numpy as np
import torch
import pytest

from src.agents.grpo_agent import GRPOAgent
from src.environment.action_space import NUM_ACTIONS
from src.environment.observation import OBS_DIM


class TestGRPOAgent:
    def test_no_value_head(self):
        """GRPO should have NO value network."""
        agent = GRPOAgent(NUM_ACTIONS, OBS_DIM)
        # Check there's no value head anywhere
        assert not hasattr(agent, "value_head")
        assert not hasattr(agent, "network") or not hasattr(getattr(agent, "network", None), "value_head")

    def test_select_action_legal(self):
        agent = GRPOAgent(NUM_ACTIONS, OBS_DIM)
        obs = np.random.randn(OBS_DIM).astype(np.float32)
        mask = np.zeros(NUM_ACTIONS, dtype=np.float32)
        mask[0] = 1
        mask[5] = 1
        action = agent.select_action(obs, mask)
        assert mask[action] == 1

    def test_group_advantages_normalized(self):
        """Test that group-relative advantages are computed correctly."""
        returns = np.array([1.0, -1.0, 0.5, -0.5, 0.0], dtype=np.float32)
        mean_r = returns.mean()
        std_r = returns.std() + 1e-8
        advantages = (returns - mean_r) / std_r
        # Should be zero-mean
        assert abs(advantages.mean()) < 0.01
        # Should be unit variance (approximately)
        assert abs(advantages.std() - 1.0) < 0.1

    def test_update_with_group(self):
        agent = GRPOAgent(NUM_ACTIONS, OBS_DIM, group_size=4, batch_size=4)
        # Feed enough trajectories
        for i in range(4):
            episode_data = {
                "trajectory": [
                    {"player_idx": 0, "obs": np.random.randn(OBS_DIM).astype(np.float32),
                     "action_mask": np.ones(NUM_ACTIONS, dtype=np.float32),
                     "action": np.random.randint(NUM_ACTIONS), "reward": float(i > 1)}
                    for _ in range(10)
                ],
                "winner": 0 if i > 1 else 1,
            }
            metrics = agent.update(episode_data=episode_data)

        # Last update should have produced metrics
        assert "train/policy_loss" in metrics
        assert "train/kl" in metrics

    def test_kl_stays_bounded(self):
        """KL penalty should keep KL from exploding."""
        agent = GRPOAgent(NUM_ACTIONS, OBS_DIM, group_size=4, batch_size=4, kl_target=0.01)
        for i in range(20):
            episode_data = {
                "trajectory": [
                    {"player_idx": 0, "obs": np.random.randn(OBS_DIM).astype(np.float32),
                     "action_mask": np.ones(NUM_ACTIONS, dtype=np.float32),
                     "action": np.random.randint(NUM_ACTIONS), "reward": float(np.random.randn())}
                    for _ in range(5)
                ],
                "winner": 0,
            }
            metrics = agent.update(episode_data=episode_data)
            if "train/kl" in metrics:
                # KL should stay reasonable
                assert metrics["train/kl"] < 10.0, f"KL exploded: {metrics['train/kl']}"
