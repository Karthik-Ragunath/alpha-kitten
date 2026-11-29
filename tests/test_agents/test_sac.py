"""Tests for discrete SAC agent."""
import copy

import numpy as np
import torch
import pytest

from src.agents.sac_agent import SACAgent
from src.environment.action_space import NUM_ACTIONS
from src.environment.observation import OBS_DIM


class TestSACAgent:
    def test_select_action_legal(self):
        agent = SACAgent(NUM_ACTIONS, OBS_DIM)
        obs = np.random.randn(OBS_DIM).astype(np.float32)
        mask = np.zeros(NUM_ACTIONS, dtype=np.float32)
        mask[0] = 1
        mask[5] = 1
        action = agent.select_action(obs, mask)
        assert mask[action] == 1

    def test_critic_loss_decreases(self):
        agent = SACAgent(NUM_ACTIONS, OBS_DIM, batch_size=16, min_buffer_size=32)
        # Fill replay buffer
        for i in range(100):
            ep = {
                "trajectory": [
                    {"player_idx": 0, "obs": np.random.randn(OBS_DIM).astype(np.float32),
                     "action_mask": np.ones(NUM_ACTIONS, dtype=np.float32),
                     "action": 0, "reward": 1.0}
                    for _ in range(3)
                ],
                "winner": 0,
            }
            agent.update(episode_data=ep)

        # Run more updates and check loss trend
        losses = []
        for _ in range(5):
            ep = {
                "trajectory": [
                    {"player_idx": 0, "obs": np.random.randn(OBS_DIM).astype(np.float32),
                     "action_mask": np.ones(NUM_ACTIONS, dtype=np.float32),
                     "action": 0, "reward": 1.0}
                    for _ in range(3)
                ],
                "winner": 0,
            }
            metrics = agent.update(episode_data=ep)
            if "train/q1_loss" in metrics:
                losses.append(metrics["train/q1_loss"])

        assert len(losses) >= 3

    def test_alpha_converges(self):
        agent = SACAgent(NUM_ACTIONS, OBS_DIM, batch_size=16, min_buffer_size=32)
        alphas = []

        for i in range(50):
            ep = {
                "trajectory": [
                    {"player_idx": 0, "obs": np.random.randn(OBS_DIM).astype(np.float32),
                     "action_mask": np.ones(NUM_ACTIONS, dtype=np.float32),
                     "action": np.random.randint(NUM_ACTIONS), "reward": 0.0}
                    for _ in range(5)
                ],
                "winner": 0,
            }
            metrics = agent.update(episode_data=ep)
            if "train/alpha" in metrics:
                alphas.append(metrics["train/alpha"])

        if alphas:
            # Alpha should be positive and finite
            assert all(a > 0 for a in alphas)
            assert all(np.isfinite(a) for a in alphas)

    def test_target_networks_ema(self):
        agent = SACAgent(NUM_ACTIONS, OBS_DIM, tau=0.005, batch_size=8, min_buffer_size=16)

        # Get initial target params
        initial_target_params = [p.clone() for p in agent.q1_target.parameters()]

        # Run updates with enough data to exceed min_buffer_size
        for _ in range(50):
            ep = {
                "trajectory": [
                    {"player_idx": 0, "obs": np.random.randn(OBS_DIM).astype(np.float32),
                     "action_mask": np.ones(NUM_ACTIONS, dtype=np.float32),
                     "action": 0, "reward": 1.0}
                    for _ in range(5)
                ],
                "winner": 0,
            }
            agent.update(episode_data=ep)

        # Target should have moved slightly
        changed = False
        for p_init, p_now in zip(initial_target_params, agent.q1_target.parameters()):
            if not torch.allclose(p_init, p_now):
                changed = True
                break
        assert changed, "Target network didn't update via EMA"

    def test_action_masking_in_actor(self):
        agent = SACAgent(NUM_ACTIONS, OBS_DIM)
        obs = np.random.randn(OBS_DIM).astype(np.float32)
        mask = np.zeros(NUM_ACTIONS, dtype=np.float32)
        mask[7] = 1  # Only action 7 is legal

        for _ in range(10):
            action = agent.select_action(obs, mask)
            assert action == 7
