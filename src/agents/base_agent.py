"""Base agent abstract class."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class BaseAgent(ABC):
    """Abstract base class for all agents."""

    def __init__(self, num_actions: int, obs_dim: int, agent_id: str = "agent"):
        self.num_actions = num_actions
        self.obs_dim = obs_dim
        self.agent_id = agent_id

    @abstractmethod
    def select_action(self, obs: np.ndarray, action_mask: np.ndarray, **kwargs) -> int:
        """Select an action given observation and legal action mask."""
        ...

    def update(self, **kwargs) -> dict[str, float]:
        """Update the agent (training step). Returns metrics dict."""
        return {}

    def save(self, path: Path | str) -> None:
        """Save agent state to disk."""
        pass

    def load(self, path: Path | str) -> None:
        """Load agent state from disk."""
        pass

    def reset(self) -> None:
        """Reset any episode-level state."""
        pass
