"""Integration tests for the PettingZoo AEC environment."""
import random

import numpy as np
import pytest

from src.environment.exploding_kittens_env import ExplodingKittensEnv
from src.environment.action_space import NUM_ACTIONS
from src.environment.observation import OBS_DIM


class TestEnvBasics:
    def test_create_env(self):
        env = ExplodingKittensEnv(num_players=4, seed=42)
        assert env.num_players == 4
        assert len(env.possible_agents) == 4

    def test_reset(self):
        env = ExplodingKittensEnv(num_players=4, seed=42)
        env.reset()
        assert env.state is not None
        assert env.agent_selection is not None
        assert len(env.agents) == 4

    def test_observe_shape(self):
        env = ExplodingKittensEnv(num_players=4, seed=42)
        env.reset()
        obs = env.observe(env.agent_selection)
        assert obs is not None
        assert obs["observation"].shape == (OBS_DIM,)
        assert obs["action_mask"].shape == (NUM_ACTIONS,)

    def test_action_space(self):
        env = ExplodingKittensEnv(num_players=4, seed=42)
        env.reset()
        for agent in env.possible_agents:
            assert env.action_space(agent).n == NUM_ACTIONS

    def test_observation_space(self):
        env = ExplodingKittensEnv(num_players=4, seed=42)
        env.reset()
        for agent in env.possible_agents:
            space = env.observation_space(agent)
            assert "observation" in space.spaces
            assert "action_mask" in space.spaces

    def test_seed_reproducibility(self):
        env1 = ExplodingKittensEnv(num_players=4, seed=123)
        env1.reset()
        obs1 = env1.observe(env1.agent_selection)

        env2 = ExplodingKittensEnv(num_players=4, seed=123)
        env2.reset()
        obs2 = env2.observe(env2.agent_selection)

        np.testing.assert_array_equal(obs1["observation"], obs2["observation"])


class TestEnvGameplay:
    def test_step_advances(self):
        env = ExplodingKittensEnv(num_players=4, seed=42)
        env.reset()
        initial_agent = env.agent_selection
        obs = env.observe(initial_agent)
        mask = obs["action_mask"]
        legal = np.where(mask)[0]
        assert len(legal) > 0
        env.step(legal[0])
        # Game should still be running or agent changed
        assert env.state is not None

    def test_random_game_completes(self):
        """Play a full random game through the AEC interface."""
        env = ExplodingKittensEnv(num_players=4, seed=42, max_turns=200)
        env.reset()
        rng = random.Random(42)

        steps = 0
        max_steps = 3000
        while steps < max_steps:
            agent = env.agent_selection
            if env.terminations.get(agent, False) or env.truncations.get(agent, False):
                # Check if all agents are done
                all_done = all(
                    env.terminations.get(a, False) or env.truncations.get(a, False)
                    for a in env.agents
                )
                if all_done:
                    break
                env.step(0)  # dead step
                steps += 1
                continue

            obs = env.observe(agent)
            if obs is None:
                break
            mask = obs["action_mask"]
            legal = np.where(mask)[0]
            if len(legal) == 0:
                break
            action = rng.choice(legal)
            env.step(int(action))
            steps += 1

        # Game should have ended
        assert steps < max_steps

    @pytest.mark.parametrize("seed", range(20))
    def test_many_random_games(self, seed):
        """Run 20 random games to stress test."""
        env = ExplodingKittensEnv(num_players=4, seed=seed, max_turns=300)
        env.reset()
        rng = random.Random(seed)

        steps = 0
        while steps < 5000:
            agent = env.agent_selection
            if env.terminations.get(agent, False) or env.truncations.get(agent, False):
                all_done = all(
                    env.terminations.get(a, False) or env.truncations.get(a, False)
                    for a in env.agents
                )
                if all_done:
                    break
                env.step(0)
                steps += 1
                continue

            obs = env.observe(agent)
            if obs is None:
                break
            mask = obs["action_mask"]
            legal = np.where(mask)[0]
            if len(legal) == 0:
                break
            action = rng.choice(legal)
            env.step(int(action))
            steps += 1

        assert steps < 5000, f"Game didn't complete in 5000 steps (seed={seed})"


class TestRewards:
    def test_winner_gets_positive_reward(self):
        """Play until game over and check winner reward."""
        env = ExplodingKittensEnv(num_players=2, seed=42, max_turns=200)
        env.reset()
        rng = random.Random(42)

        total_rewards = {a: 0.0 for a in env.possible_agents}
        steps = 0
        while steps < 3000:
            agent = env.agent_selection
            if env.terminations.get(agent, False) or env.truncations.get(agent, False):
                all_done = all(
                    env.terminations.get(a, False) or env.truncations.get(a, False)
                    for a in env.agents
                )
                if all_done:
                    break
                env.step(0)
                steps += 1
                continue

            obs = env.observe(agent)
            if obs is None:
                break
            mask = obs["action_mask"]
            legal = np.where(mask)[0]
            if len(legal) == 0:
                break
            action = rng.choice(legal)
            env.step(int(action))

            for a in env.possible_agents:
                total_rewards[a] += env.rewards.get(a, 0.0)
            steps += 1

        # One should be +1, other -1
        rewards_list = sorted(total_rewards.values())
        assert rewards_list[0] == pytest.approx(-1.0)
        assert rewards_list[1] == pytest.approx(1.0)

    def test_render_returns_string(self):
        env = ExplodingKittensEnv(num_players=4, seed=42)
        env.reset()
        output = env.render()
        assert output is not None
        assert "Turn" in output
        assert "player_0" in output
