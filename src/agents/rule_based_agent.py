"""Rule-based heuristic agent for Exploding Kittens."""
from __future__ import annotations

import numpy as np

from src.agents.base_agent import BaseAgent
from src.environment.action_space import (
    DRAW_IDX, DRAW_BOTTOM_IDX, NOPE_IDX, PASS_NOPE_IDX,
    SINGLE_ACTION_START, SINGLE_ACTION_CARDS, DEFUSE_INSERT_START,
    DEFUSE_INSERT_END, FAVOR_GIVE_START, FAVOR_GIVE_END, NUM_ACTIONS,
)
from src.environment.cards import CardType


class RuleBasedAgent(BaseAgent):
    """Heuristic agent with simple rules:

    1. Always defuse if possible (insert EK at bottom)
    2. Nope attacks/targeted attacks aimed at self (when possible)
    3. Play skip when hand is getting small
    4. Play shuffle when nervous
    5. Prefer drawing from bottom
    6. Give least valuable card for favor
    """

    def __init__(self, num_actions: int, obs_dim: int, agent_id: str = "rule_based", seed: int | None = None):
        super().__init__(num_actions, obs_dim, agent_id)
        self._rng = np.random.RandomState(seed)

    def select_action(self, obs: np.ndarray, action_mask: np.ndarray, **kwargs) -> int:
        legal = np.where(action_mask)[0]
        if len(legal) == 0:
            return 0
        if len(legal) == 1:
            return int(legal[0])

        # Priority 1: Defuse insert - always put EK at bottom (highest position)
        defuse_actions = legal[(legal >= DEFUSE_INSERT_START) & (legal < DEFUSE_INSERT_END)]
        if len(defuse_actions) > 0:
            return int(defuse_actions[-1])  # Highest = bottom

        # Priority 2: Favor give - give least valuable card (not defuse)
        favor_actions = legal[(legal >= FAVOR_GIVE_START) & (legal < FAVOR_GIVE_END)]
        if len(favor_actions) > 0:
            # Avoid giving defuse (index 1)
            non_defuse = favor_actions[favor_actions != FAVOR_GIVE_START + CardType.DEFUSE.value]
            if len(non_defuse) > 0:
                return int(non_defuse[0])
            return int(favor_actions[0])

        # Priority 3: During nope window - nope with 50% chance
        if NOPE_IDX in legal:
            if self._rng.random() < 0.5:
                return NOPE_IDX
            return PASS_NOPE_IDX

        if PASS_NOPE_IDX in legal:
            return PASS_NOPE_IDX

        # Priority 4: Play skip if we have one and hand is small
        skip_idx = SINGLE_ACTION_START + SINGLE_ACTION_CARDS.index(CardType.SKIP)
        if skip_idx in legal and obs[CardType.SKIP.value] > 0:
            # Hand size estimate from obs (sum of hand counts * 10)
            hand_size = obs[:24].sum() * 10
            if hand_size <= 3:
                return int(skip_idx)

        # Priority 5: Play shuffle
        shuffle_idx = SINGLE_ACTION_START + SINGLE_ACTION_CARDS.index(CardType.SHUFFLE)
        if shuffle_idx in legal:
            if self._rng.random() < 0.3:
                return int(shuffle_idx)

        # Priority 6: Draw from bottom if available
        if DRAW_BOTTOM_IDX in legal:
            return DRAW_BOTTOM_IDX

        # Priority 7: Play see the future
        stf_idx = SINGLE_ACTION_START + SINGLE_ACTION_CARDS.index(CardType.SEE_THE_FUTURE)
        if stf_idx in legal:
            return int(stf_idx)

        # Default: draw
        if DRAW_IDX in legal:
            return DRAW_IDX

        # Fallback: random legal action
        return int(self._rng.choice(legal))
