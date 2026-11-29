"""Tests for action space encoding/decoding."""
import random
from collections import Counter

import numpy as np
import pytest

from src.environment.cards import CardType, Deck
from src.environment.game_engine import Action, ActionType, GameEngine
from src.environment.game_state import GamePhase, GameState, PlayerState
from src.environment.action_space import (
    ActionEncoder, NUM_ACTIONS, DRAW_IDX, NOPE_IDX, PASS_NOPE_IDX,
)


def make_state(hands=None, deck_cards=None, num_players=4, phase=GamePhase.PLAY_CARDS):
    if hands is None:
        hands = [[CardType.DEFUSE, CardType.SKIP, CardType.ATTACK] for _ in range(num_players)]
    if deck_cards is None:
        deck_cards = [CardType.SKIP] * 20
    players = [PlayerState(hand=list(h), alive=True, turns_remaining=1) for h in hands]
    return GameState(
        players=players, deck=Deck(deck_cards), discard=[],
        current_player=0, phase=phase, num_players=num_players,
    )


class TestActionEncoder:
    def test_num_actions(self):
        enc = ActionEncoder(4)
        assert enc.num_actions == NUM_ACTIONS

    def test_encode_draw(self):
        enc = ActionEncoder(4)
        state = make_state()
        action = Action(ActionType.DRAW, player=0)
        assert enc.encode(action, state) == DRAW_IDX

    def test_encode_nope(self):
        enc = ActionEncoder(4)
        state = make_state()
        action = Action(ActionType.PLAY_NOPE, player=0)
        assert enc.encode(action, state) == NOPE_IDX

    def test_encode_pass_nope(self):
        enc = ActionEncoder(4)
        state = make_state()
        action = Action(ActionType.PASS_NOPE, player=0)
        assert enc.encode(action, state) == PASS_NOPE_IDX

    def test_encode_decode_roundtrip_draw(self):
        enc = ActionEncoder(4)
        state = make_state()
        idx = enc.encode(Action(ActionType.DRAW, player=0), state)
        decoded = enc.decode(idx, state)
        assert decoded.action_type == ActionType.DRAW

    def test_encode_decode_roundtrip_skip(self):
        enc = ActionEncoder(4)
        state = make_state()
        action = Action(ActionType.PLAY_SKIP, player=0)
        idx = enc.encode(action, state)
        decoded = enc.decode(idx, state)
        assert decoded.action_type == ActionType.PLAY_SKIP

    def test_encode_decode_roundtrip_targeted_attack(self):
        enc = ActionEncoder(4)
        state = make_state()
        action = Action(ActionType.PLAY_TARGETED_ATTACK, player=0, target_player=2)
        idx = enc.encode(action, state)
        decoded = enc.decode(idx, state)
        assert decoded.action_type == ActionType.PLAY_TARGETED_ATTACK
        assert decoded.target_player == 2

    def test_mask_matches_legal_actions(self):
        enc = ActionEncoder(4)
        state = make_state()
        mask = enc.get_action_mask(state)
        legal = GameEngine.get_legal_actions(state)

        # Every legal action should be masked True
        for action in legal:
            idx = enc.encode(action, state)
            assert mask[idx], f"Legal action {action.action_type} at idx {idx} not in mask"

    def test_mask_shape(self):
        enc = ActionEncoder(4)
        state = make_state()
        mask = enc.get_action_mask(state)
        assert mask.shape == (NUM_ACTIONS,)
        assert mask.dtype == np.bool_

    def test_mask_has_at_least_one_legal(self):
        enc = ActionEncoder(4)
        state = make_state()
        mask = enc.get_action_mask(state)
        assert mask.sum() > 0

    def test_game_over_mask_empty(self):
        enc = ActionEncoder(4)
        state = make_state()
        state.phase = GamePhase.GAME_OVER
        mask = enc.get_action_mask(state)
        assert mask.sum() == 0

    def test_defuse_insert_mask(self):
        enc = ActionEncoder(4)
        state = make_state(
            hands=[[CardType.DEFUSE], [CardType.SKIP], [CardType.SKIP], [CardType.SKIP]],
            deck_cards=[CardType.SKIP] * 5,
        )
        state.phase = GamePhase.DEFUSE_INSERT
        mask = enc.get_action_mask(state)
        assert mask.sum() == 6  # positions 0..5

    def test_nope_window_mask(self):
        enc = ActionEncoder(4)
        state = make_state(
            hands=[[CardType.NOPE], [CardType.SKIP], [CardType.NOPE], [CardType.SKIP]],
        )
        state.phase = GamePhase.NOPE_WINDOW
        mask = enc.get_action_mask(state)
        assert mask[NOPE_IDX] or mask[PASS_NOPE_IDX]

    def test_random_game_masks_always_valid(self):
        """Play a random game, verifying masks are valid at every step."""
        enc = ActionEncoder(4)
        rng = random.Random(42)
        state = GameEngine.create_initial_state(num_players=4, seed=42)

        for _ in range(500):
            if state.is_game_over:
                break
            mask = enc.get_action_mask(state)
            legal_indices = list(np.where(mask)[0])
            if not legal_indices:
                break
            idx = rng.choice(legal_indices)
            action = enc.decode(idx, state)
            state = GameEngine.step(state, action, rng=rng)
