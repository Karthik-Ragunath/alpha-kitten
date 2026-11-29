"""Evaluation metrics and Elo rating."""
from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Optional

import numpy as np

from src.agents.base_agent import BaseAgent
from src.environment.exploding_kittens_env import ExplodingKittensEnv


def play_game(
    env: ExplodingKittensEnv,
    agents: dict[str, BaseAgent],
    seed: int | None = None,
    eval_mode: bool = False,
) -> dict[str, float]:
    """Play a single game and return rewards per agent name."""
    env.reset(seed=seed)
    rng = random.Random(seed)
    rewards = {a: 0.0 for a in env.possible_agents}

    steps = 0
    while steps < 5000:
        agent_name = env.agent_selection
        if env.terminations.get(agent_name, False) or env.truncations.get(agent_name, False):
            all_done = all(
                env.terminations.get(a, False) or env.truncations.get(a, False)
                for a in env.agents
            )
            if all_done:
                break
            env.step(0)
            steps += 1
            continue

        obs_dict = env.observe(agent_name)
        if obs_dict is None:
            break
        obs = obs_dict["observation"]
        mask = obs_dict["action_mask"]

        agent = agents[agent_name]
        action = agent.select_action(obs, mask, use_average_strategy=eval_mode)
        env.step(action)

        for a in env.possible_agents:
            rewards[a] += env.rewards.get(a, 0.0)
        steps += 1

    return rewards


def play_game_with_trajectory(
    env: ExplodingKittensEnv,
    agents: dict[str, BaseAgent],
    seed: int | None = None,
    eval_mode: bool = False,
) -> tuple[dict[str, float], list[dict]]:
    """Play a single game and return (rewards, per-step trajectory).

    Each trajectory step is a dict with keys: player_idx, obs, action_mask,
    action, reward. Useful for handing the trajectory to PPO and for
    accumulating learner samples for Fisher computation.
    """
    env.reset(seed=seed)
    rewards = {a: 0.0 for a in env.possible_agents}
    trajectory: list[dict] = []
    agent_index = {name: i for i, name in enumerate(env.possible_agents)}
    # Reward actually captured inside the trajectory, per agent. Used at the
    # end to patch in terminal rewards that arrive on *another* player's step
    # (e.g. the winner's +1 is credited when the loser draws the Exploding
    # Kitten, so it would otherwise never appear in the winner's steps).
    captured = {a: 0.0 for a in env.possible_agents}
    last_step_idx: dict[str, int] = {}

    steps = 0
    while steps < 5000:
        agent_name = env.agent_selection
        if env.terminations.get(agent_name, False) or env.truncations.get(agent_name, False):
            all_done = all(
                env.terminations.get(a, False) or env.truncations.get(a, False)
                for a in env.agents
            )
            if all_done:
                break
            env.step(0)
            steps += 1
            continue

        obs_dict = env.observe(agent_name)
        if obs_dict is None:
            break
        obs = obs_dict["observation"]
        mask = obs_dict["action_mask"]

        agent = agents[agent_name]
        action = agent.select_action(obs, mask, use_average_strategy=eval_mode)
        env.step(action)

        # Reward credited to this player on this step (typically sparse;
        # PPO handles propagation via GAE).
        step_reward = float(env.rewards.get(agent_name, 0.0))
        captured[agent_name] += step_reward
        last_step_idx[agent_name] = len(trajectory)
        trajectory.append({
            "player_idx": agent_index[agent_name],
            "obs": obs,
            "action_mask": mask,
            "action": int(action),
            "reward": step_reward,
        })

        for a in env.possible_agents:
            rewards[a] += env.rewards.get(a, 0.0)
        steps += 1

    # Patch terminal rewards that were credited outside the agent's own step
    # (winner's +1 arrives during the loser's fatal draw) into the agent's
    # last recorded step, so the trajectory reward sums match game outcomes.
    for a, idx in last_step_idx.items():
        missing = rewards[a] - captured[a]
        if missing != 0.0:
            trajectory[idx]["reward"] += missing

    return rewards, trajectory


def evaluate_agents(
    agent_a: BaseAgent,
    agent_b: BaseAgent,
    num_games: int = 100,
    num_players: int = 2,
    seed: int = 0,
) -> dict[str, float]:
    """Head-to-head evaluation. Returns win rates.

    Two players only. This seats agents in player_0/player_1 and the tally
    below is written for a duel, so with 3+ players every extra seat would
    go unassigned and every win rate would come back 0.0 with no error.
    Fail loudly instead: a silent all-zero eval curve is worse than a crash.
    """
    if num_players != 2:
        raise ValueError(
            f"evaluate_agents is head-to-head only, got num_players={num_players}"
        )
    env = ExplodingKittensEnv(num_players=num_players, max_turns=300)
    wins = {"a": 0, "b": 0, "draw": 0}

    for i in range(num_games):
        agents = {}
        # Alternate positions
        if i % 2 == 0:
            agents["player_0"] = agent_a
            agents["player_1"] = agent_b
        else:
            agents["player_0"] = agent_b
            agents["player_1"] = agent_a

        rewards = play_game(env, agents, seed=seed + i, eval_mode=True)

        if num_players == 2:
            r0, r1 = rewards["player_0"], rewards["player_1"]
            if i % 2 == 0:
                if r0 > r1:
                    wins["a"] += 1
                elif r1 > r0:
                    wins["b"] += 1
                else:
                    wins["draw"] += 1
            else:
                if r0 > r1:
                    wins["b"] += 1
                elif r1 > r0:
                    wins["a"] += 1
                else:
                    wins["draw"] += 1

    total = num_games
    return {
        "a_win_rate": wins["a"] / total,
        "b_win_rate": wins["b"] / total,
        "draw_rate": wins["draw"] / total,
    }


def round_robin_tournament(
    agents: dict[str, BaseAgent],
    num_games_per_pair: int = 50,
    num_players: int = 2,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Round-robin tournament between all agents."""
    names = list(agents.keys())
    results = defaultdict(lambda: defaultdict(float))

    for i, name_a in enumerate(names):
        for j, name_b in enumerate(names):
            if i >= j:
                continue
            eval_result = evaluate_agents(
                agents[name_a], agents[name_b],
                num_games=num_games_per_pair,
                num_players=num_players,
                seed=seed + i * 1000 + j,
            )
            results[name_a][name_b] = eval_result["a_win_rate"]
            results[name_b][name_a] = eval_result["b_win_rate"]

    return dict(results)


def compute_elo(
    results: dict[str, dict[str, float]],
    initial_elo: float = 1200.0,
    k: float = 32.0,
) -> dict[str, float]:
    """Compute Elo ratings from round-robin results."""
    agents = list(results.keys())
    elo = {a: initial_elo for a in agents}

    # Run multiple iterations to converge
    for _ in range(100):
        for a in agents:
            for b in results.get(a, {}):
                if a == b:
                    continue
                expected = 1.0 / (1.0 + 10 ** ((elo[b] - elo[a]) / 400.0))
                actual = results[a][b]
                elo[a] += k * (actual - expected) * 0.01  # Dampened update

    return elo
