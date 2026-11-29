"""PettingZoo AEC Environment for Exploding Kittens."""
from __future__ import annotations

import random
import functools
from typing import Any, Optional

import numpy as np
from gymnasium import spaces
from pettingzoo import AECEnv
from pettingzoo.utils import agent_selector

from src.environment.cards import CardType
from src.environment.game_engine import Action, ActionType, GameEngine
from src.environment.game_state import GamePhase, GameState
from src.environment.action_space import ActionEncoder, NUM_ACTIONS
from src.environment.observation import ObservationEncoder, OBS_DIM


# Process-wide default for base_game_only. Entry-point scripts set this once
# (from config or CLI) so every internal env construction site (self-play,
# league, vectorized collection, eval, distillation) inherits the same ruleset
# without threading a parameter through every call chain. An explicit
# constructor argument always wins over the default.
_DEFAULT_BASE_GAME_ONLY = False


def set_default_base_game_only(value: bool) -> None:
    global _DEFAULT_BASE_GAME_ONLY
    _DEFAULT_BASE_GAME_ONLY = bool(value)


def get_default_base_game_only() -> bool:
    return _DEFAULT_BASE_GAME_ONLY


class ExplodingKittensEnv(AECEnv):
    """PettingZoo AEC Environment wrapping the Exploding Kittens game engine."""

    metadata = {
        "render_modes": ["human"],
        "name": "exploding_kittens_v0",
        "is_parallelizable": False,
    }

    def __init__(
        self,
        num_players: int = 2,
        max_turns: int = 500,
        nope_max_depth: int = 64,
        reward_shaping: bool = False,
        render_mode: str | None = None,
        seed: int | None = None,
        base_game_only: bool | None = None,
    ):
        super().__init__()
        self.num_players = num_players
        self.max_turns = max_turns
        self.nope_max_depth = nope_max_depth
        self.reward_shaping = reward_shaping
        self.render_mode = render_mode
        self._seed = seed
        self.base_game_only = (
            _DEFAULT_BASE_GAME_ONLY if base_game_only is None else base_game_only
        )

        self.possible_agents = [f"player_{i}" for i in range(num_players)]
        self.agent_name_mapping = {agent: i for i, agent in enumerate(self.possible_agents)}

        self.action_encoder = ActionEncoder(num_players)
        self.obs_encoder = ObservationEncoder(num_players)

        self._rng = random.Random(seed)
        self.state: GameState | None = None
        self._cumulative_rewards: dict[str, float] = {}
        self._last_obs: dict[str, np.ndarray] = {}

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent: str) -> spaces.Dict:
        return spaces.Dict({
            "observation": spaces.Box(low=-1, high=10, shape=(OBS_DIM,), dtype=np.float32),
            "action_mask": spaces.MultiBinary(NUM_ACTIONS),
        })

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent: str) -> spaces.Discrete:
        return spaces.Discrete(NUM_ACTIONS)

    def seed(self, seed: int | None = None) -> None:
        self._seed = seed
        self._rng = random.Random(seed)

    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ) -> None:
        if seed is not None:
            self._seed = seed
            self._rng = random.Random(seed)

        self.state = GameEngine.create_initial_state(
            num_players=self.num_players,
            max_turns=self.max_turns,
            nope_max_depth=self.nope_max_depth,
            seed=self._seed,
            base_game_only=self.base_game_only,
        )

        self.agents = list(self.possible_agents)
        self.rewards = {agent: 0.0 for agent in self.agents}
        self._cumulative_rewards = {agent: 0.0 for agent in self.agents}
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.infos = {agent: {} for agent in self.agents}

        self._update_agent_selection()

    def _update_agent_selection(self) -> None:
        """Update agent_selection based on current game state."""
        if self.state is None or self.state.is_game_over:
            return
        current = self.state.current_player
        self.agent_selection = self.possible_agents[current]

    def observe(self, agent: str) -> dict[str, np.ndarray] | None:
        if self.state is None:
            return None
        player_idx = self.agent_name_mapping[agent]
        obs = self.obs_encoder.encode(self.state, player_idx)
        mask = self.action_encoder.get_action_mask(self.state)
        return {
            "observation": obs,
            "action_mask": mask.astype(np.int8),
        }

    def step(self, action_idx: int) -> None:
        if self.state is None:
            return

        agent = self.agent_selection
        player_idx = self.agent_name_mapping[agent]

        # Check termination/truncation
        if self.terminations.get(agent, False) or self.truncations.get(agent, False):
            self._was_dead_step(action_idx)
            return

        # Reset step rewards
        for a in self.agents:
            self.rewards[a] = 0.0

        # Decode and execute action
        semantic_action = self.action_encoder.decode(action_idx, self.state)
        semantic_action.player = player_idx
        self.state = GameEngine.step(self.state, semantic_action, rng=self._rng)

        # Check for eliminations and game over
        self._update_rewards_and_status()

        # Update agent selection
        if not self.state.is_game_over:
            self._update_agent_selection()
            # Skip eliminated agents
            while (self.agent_selection in self.agents and
                   self.terminations.get(self.agent_selection, False)):
                self._update_agent_selection()
                if self.state.is_game_over:
                    break

        self._accumulate_rewards()

        if self.render_mode == "human":
            self.render()

    def _update_rewards_and_status(self) -> None:
        """Update rewards, terminations, and truncations."""
        if self.state is None:
            return

        for i, agent in enumerate(self.possible_agents):
            player = self.state.players[i]

            if not player.alive and not self.terminations.get(agent, False):
                self.terminations[agent] = True
                self.rewards[agent] = -1.0
                if agent in self.agents:
                    pass  # Keep in agents list for proper PettingZoo cycling

        if self.state.is_game_over:
            winner = self.state.winner
            if winner is not None:
                winner_agent = self.possible_agents[winner]
                self.rewards[winner_agent] = 1.0
            # Mark all agents as terminated/truncated
            for agent in self.possible_agents:
                if self.state.turn_number >= self.state.max_turns:
                    self.truncations[agent] = True
                else:
                    self.terminations[agent] = True

    def _accumulate_rewards(self) -> None:
        for agent in self.agents:
            self._cumulative_rewards[agent] += self.rewards.get(agent, 0.0)

    def _was_dead_step(self, action: int) -> None:
        """Handle steps for dead agents (PettingZoo requirement)."""
        # Advance to next agent
        if self.state and not self.state.is_game_over:
            self._update_agent_selection()

    def render(self) -> str | None:
        if self.state is None:
            return None

        lines = []
        lines.append(f"=== Turn {self.state.turn_number} | Phase: {self.state.phase.name} ===")
        lines.append(f"Current player: {self.agent_selection}")
        lines.append(f"Deck: {self.state.deck.size} cards")

        for i, agent in enumerate(self.possible_agents):
            p = self.state.players[i]
            status = "ALIVE" if p.alive else "DEAD"
            hand_str = ", ".join(c.name for c in p.hand) if p.alive else "[]"
            lines.append(f"  {agent}: {status} | Hand({len(p.hand)}): {hand_str}")

        output = "\n".join(lines)
        if self.render_mode == "human":
            print(output)
        return output

    def close(self) -> None:
        pass

    @property
    def num_agents(self) -> int:
        return len([a for a in self.agents if not self.terminations.get(a, False)])
