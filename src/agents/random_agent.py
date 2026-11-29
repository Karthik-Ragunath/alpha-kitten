"""Random agent - uniform random over legal actions."""
from __future__ import annotations

import numpy as np

from src.agents.base_agent import BaseAgent


class RandomAgent(BaseAgent):
    """Selects uniformly at random from legal actions."""

    def __init__(self, num_actions: int, obs_dim: int, agent_id: str = "random", seed: int | None = None):
        super().__init__(num_actions, obs_dim, agent_id)
        self._rng = np.random.RandomState(seed)

    def select_action(self, obs: np.ndarray, action_mask: np.ndarray, **kwargs) -> int:
        legal = np.where(action_mask)[0]
        if len(legal) == 0:
            return 0
        return int(self._rng.choice(legal))
