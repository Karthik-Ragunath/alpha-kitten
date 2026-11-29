"""Tests for DREAM (Deep CFR) agent."""
import numpy as np
import torch
import pytest

from src.agents.dream_agent import DREAMAgent, ReservoirBuffer
from src.environment.action_space import NUM_ACTIONS
from src.environment.observation import OBS_DIM


class TestReservoirBuffer:
    def test_add_and_sample(self):
        buf = ReservoirBuffer(capacity=10)
        for i in range(5):
            buf.add({"value": i})
        assert buf.size == 5
        samples = buf.sample(3)
        assert len(samples) == 3

    def test_reservoir_sampling_respects_capacity(self):
        buf = ReservoirBuffer(capacity=10)
        for i in range(1000):
            buf.add({"value": i})
        assert buf.size == 10


class TestDREAMAgent:
    def test_select_action_legal(self):
        agent = DREAMAgent(NUM_ACTIONS, OBS_DIM)
        obs = np.random.randn(OBS_DIM).astype(np.float32)
        mask = np.zeros(NUM_ACTIONS, dtype=np.float32)
        mask[0] = 1
        mask[3] = 1
        action = agent.select_action(obs, mask)
        assert mask[action] == 1

    def test_regret_matching_strategy(self):
        """Verify regret matching produces valid probability distributions."""
        regrets = torch.tensor([1.0, -0.5, 2.0, 0.0, -1.0])
        positive = torch.clamp(regrets, min=0)
        total = positive.sum()
        if total > 0:
            probs = positive / total
        else:
            probs = torch.ones_like(regrets) / len(regrets)

        assert probs.sum().item() == pytest.approx(1.0, abs=1e-5)
        assert all(p >= 0 for p in probs)
        # Negative regret actions should have 0 probability
        assert probs[1].item() == 0.0
        assert probs[4].item() == 0.0

    def test_strategy_from_all_negative_regrets(self):
        """If all regrets are negative, use uniform strategy."""
        regrets = torch.tensor([-1.0, -2.0, -0.5])
        positive = torch.clamp(regrets, min=0)
        total = positive.sum()
        if total > 0:
            probs = positive / total
        else:
            probs = torch.ones_like(regrets) / len(regrets)
        # Should be uniform
        assert probs[0].item() == pytest.approx(1 / 3, abs=1e-5)

    def test_update_fills_buffers(self):
        agent = DREAMAgent(NUM_ACTIONS, OBS_DIM, batch_size=4, min_buffer_size=4)
        for i in range(10):
            ep = {
                "trajectory": [
                    {"player_idx": 0, "obs": np.random.randn(OBS_DIM).astype(np.float32),
                     "action_mask": np.ones(NUM_ACTIONS, dtype=np.float32),
                     "action": np.random.randint(NUM_ACTIONS), "reward": 0.0}
                    for _ in range(5)
                ],
                "winner": 0,
            }
            agent.update(episode_data=ep)

        assert agent.adv_buffer.size > 0
        assert agent.strat_buffer.size > 0

    def test_advantage_loss_computable(self):
        agent = DREAMAgent(NUM_ACTIONS, OBS_DIM, batch_size=4, min_buffer_size=4)
        losses = []
        for i in range(20):
            ep = {
                "trajectory": [
                    {"player_idx": 0, "obs": np.random.randn(OBS_DIM).astype(np.float32),
                     "action_mask": np.ones(NUM_ACTIONS, dtype=np.float32),
                     "action": np.random.randint(NUM_ACTIONS), "reward": 0.0}
                    for _ in range(5)
                ],
                "winner": 0 if i % 2 == 0 else 1,
            }
            metrics = agent.update(episode_data=ep)
            if "train/adv_loss" in metrics:
                losses.append(metrics["train/adv_loss"])
                assert np.isfinite(metrics["train/adv_loss"])

        assert len(losses) > 0
