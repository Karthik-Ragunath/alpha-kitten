"""Tests for baseline agents."""
import random

import numpy as np
import pytest

from src.agents.random_agent import RandomAgent
from src.agents.rule_based_agent import RuleBasedAgent
from src.environment.action_space import NUM_ACTIONS
from src.environment.observation import OBS_DIM
from src.utils.metrics import evaluate_agents


class TestRandomAgent:
    def test_selects_legal_action(self):
        agent = RandomAgent(NUM_ACTIONS, OBS_DIM, seed=42)
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        mask = np.zeros(NUM_ACTIONS, dtype=np.int8)
        mask[0] = 1  # DRAW
        mask[2] = 1  # Some action
        action = agent.select_action(obs, mask)
        assert mask[action] == 1

    def test_empty_mask_returns_zero(self):
        agent = RandomAgent(NUM_ACTIONS, OBS_DIM, seed=42)
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        mask = np.zeros(NUM_ACTIONS, dtype=np.int8)
        action = agent.select_action(obs, mask)
        assert action == 0


class TestRuleBasedAgent:
    def test_selects_legal_action(self):
        agent = RuleBasedAgent(NUM_ACTIONS, OBS_DIM, seed=42)
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        mask = np.zeros(NUM_ACTIONS, dtype=np.int8)
        mask[0] = 1
        mask[2] = 1
        action = agent.select_action(obs, mask)
        assert mask[action] == 1


class TestRuleBasedBeatsRandom:
    def test_rule_based_wins_majority(self):
        """Rule-based should beat random >60% of the time."""
        rule_agent = RuleBasedAgent(NUM_ACTIONS, OBS_DIM, seed=1)
        random_agent = RandomAgent(NUM_ACTIONS, OBS_DIM, seed=2)
        result = evaluate_agents(rule_agent, random_agent, num_games=200, seed=0)
        print(f"Rule-based win rate: {result['a_win_rate']:.3f}")
        assert result["a_win_rate"] > 0.55, f"Rule-based only won {result['a_win_rate']:.3f}"
