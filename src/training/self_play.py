"""Self-play training manager."""
from __future__ import annotations

import copy
import random
from typing import Optional

import numpy as np

from src.agents.base_agent import BaseAgent
from src.environment.exploding_kittens_env import ExplodingKittensEnv


class SelfPlayManager:
    """Manages agent copies for self-play training."""

    def __init__(
        self,
        num_players: int = 2,
        max_turns: int = 500,
        history_size: int = 10,
    ):
        self.num_players = num_players
        self.max_turns = max_turns
        self.history_size = history_size
        self._historical_agents: list[BaseAgent] = []
        self._rng = random.Random()

    def add_historical(self, agent: BaseAgent) -> None:
        """Add a snapshot of an agent to the historical pool."""
        self._historical_agents.append(agent)
        if len(self._historical_agents) > self.history_size:
            self._historical_agents.pop(0)

    def get_opponents(self, current_agent: BaseAgent, filler_agent: BaseAgent) -> list[BaseAgent]:
        """Get opponent agents for a self-play game.

        Mix of historical snapshots and the filler agent.
        """
        opponents = []
        for _ in range(self.num_players - 1):
            if self._historical_agents and self._rng.random() < 0.5:
                opponents.append(self._rng.choice(self._historical_agents))
            else:
                opponents.append(filler_agent)
        return opponents

    def collect_episode(
        self,
        learner: BaseAgent,
        opponents: list[BaseAgent],
        seed: int | None = None,
    ) -> dict:
        """Collect a full episode of self-play.

        Returns dict with:
            observations: list of (player_idx, obs, mask, action, reward)
            winner: int or None
            total_steps: int
        """
        env = ExplodingKittensEnv(
            num_players=self.num_players,
            max_turns=self.max_turns,
            seed=seed,
        )
        env.reset()

        # Assign learner to player_0, opponents to rest
        agents = {env.possible_agents[0]: learner}
        for i, opp in enumerate(opponents):
            agents[env.possible_agents[i + 1]] = opp

        trajectory = []
        rng = random.Random(seed)
        steps = 0
        # Track rewards captured in the trajectory vs. total rewards earned,
        # so terminal rewards credited during another player's step (the
        # winner's +1 arrives when the loser explodes) can be patched in.
        total_rewards = {a: 0.0 for a in env.possible_agents}
        captured_rewards = {a: 0.0 for a in env.possible_agents}
        last_step_idx: dict[str, int] = {}

        while steps < 10000:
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
            player_idx = env.agent_name_mapping[agent_name]

            agent = agents[agent_name]
            action = agent.select_action(obs, mask)
            env.step(action)

            reward = env.rewards.get(agent_name, 0.0)
            captured_rewards[agent_name] += reward
            last_step_idx[agent_name] = len(trajectory)
            trajectory.append({
                "player_idx": player_idx,
                "agent_name": agent_name,
                "obs": obs.copy(),
                "action_mask": mask.copy(),
                "action": action,
                "reward": reward,
            })
            for a in env.possible_agents:
                total_rewards[a] += env.rewards.get(a, 0.0)
            steps += 1

        # Patch terminal rewards credited outside the agent's own step.
        for a, idx in last_step_idx.items():
            missing = total_rewards[a] - captured_rewards[a]
            if missing != 0.0:
                trajectory[idx]["reward"] += missing

        winner = env.state.winner if env.state else None
        return {
            "trajectory": trajectory,
            "winner": winner,
            "total_steps": steps,
        }
