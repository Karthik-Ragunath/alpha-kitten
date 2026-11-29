"""Tests for DPO agent."""
import numpy as np
import pytest

from src.agents.dpo_agent import DPOAgent, PreferenceBuffer
from src.environment.action_space import NUM_ACTIONS
from src.environment.observation import OBS_DIM


class TestPreferenceBuffer:
    def test_add_and_sample(self):
        buf = PreferenceBuffer(capacity=100)
        w = [{"obs": np.zeros(5), "action": 0}]
        l = [{"obs": np.ones(5), "action": 1}]
        buf.add(w, l)
        assert buf.size == 1
        samples = buf.sample(1)
        assert len(samples) == 1

    def test_capacity(self):
        buf = PreferenceBuffer(capacity=5)
        for i in range(10):
            buf.add([{"i": i}], [{"i": -i}])
        assert buf.size == 5


class TestDPOAgent:
    def test_select_action_legal(self):
        agent = DPOAgent(NUM_ACTIONS, OBS_DIM)
        obs = np.random.randn(OBS_DIM).astype(np.float32)
        mask = np.zeros(NUM_ACTIONS, dtype=np.float32)
        mask[0] = 1
        mask[3] = 1
        action = agent.select_action(obs, mask)
        assert mask[action] == 1

    def test_preference_pairs_formed(self):
        agent = DPOAgent(NUM_ACTIONS, OBS_DIM, batch_size=4)
        # Simulate episodes with clear winners
        for i in range(20):
            episode_data = {
                "trajectory": [
                    {"player_idx": 0, "obs": np.random.randn(OBS_DIM).astype(np.float32),
                     "action_mask": np.ones(NUM_ACTIONS, dtype=np.float32),
                     "action": np.random.randint(NUM_ACTIONS), "reward": 0.0}
                    for _ in range(5)
                ] + [
                    {"player_idx": 1, "obs": np.random.randn(OBS_DIM).astype(np.float32),
                     "action_mask": np.ones(NUM_ACTIONS, dtype=np.float32),
                     "action": np.random.randint(NUM_ACTIONS), "reward": 0.0}
                    for _ in range(5)
                ],
                "winner": 0 if i % 2 == 0 else 1,
            }
            agent.update(episode_data=episode_data)

        assert agent.preference_buffer.size > 0

    def test_dpo_loss_stable(self):
        agent = DPOAgent(NUM_ACTIONS, OBS_DIM, batch_size=2, bc_epochs=1)
        losses = []

        for i in range(50):
            episode_data = {
                "trajectory": [
                    {"player_idx": 0, "obs": np.random.randn(OBS_DIM).astype(np.float32),
                     "action_mask": np.ones(NUM_ACTIONS, dtype=np.float32),
                     "action": np.random.randint(NUM_ACTIONS), "reward": 0.0}
                    for _ in range(5)
                ] + [
                    {"player_idx": 1, "obs": np.random.randn(OBS_DIM).astype(np.float32),
                     "action_mask": np.ones(NUM_ACTIONS, dtype=np.float32),
                     "action": np.random.randint(NUM_ACTIONS), "reward": 0.0}
                    for _ in range(5)
                ],
                "winner": 0 if i % 2 == 0 else 1,
            }
            metrics = agent.update(episode_data=episode_data)
            if "train/dpo_loss" in metrics:
                losses.append(metrics["train/dpo_loss"])
                assert not np.isnan(metrics["train/dpo_loss"]), "DPO loss is NaN"
                assert not np.isinf(metrics["train/dpo_loss"]), "DPO loss is Inf"
