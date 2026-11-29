"""Tests for observation encoding."""
import random

import numpy as np
import pytest

from src.environment.cards import CardType, Deck
from src.environment.game_engine import GameEngine
from src.environment.game_state import GamePhase, GameState, PlayerState
from src.environment.observation import ObservationEncoder, OBS_DIM


def make_state(hands=None, deck_cards=None, num_players=4):
    if hands is None:
        hands = [[CardType.DEFUSE, CardType.SKIP] for _ in range(num_players)]
    if deck_cards is None:
        deck_cards = [CardType.SKIP] * 20
    players = [PlayerState(hand=list(h), alive=True, turns_remaining=1) for h in hands]
    return GameState(
        players=players, deck=Deck(deck_cards), discard=[],
        current_player=0, phase=GamePhase.PLAY_CARDS, num_players=num_players,
    )


class TestObservationEncoder:
    def test_obs_dim(self):
        enc = ObservationEncoder(4)
        assert enc.obs_dim == OBS_DIM == 512

    def test_encode_shape(self):
        enc = ObservationEncoder(4)
        state = make_state()
        obs = enc.encode(state, 0)
        assert obs.shape == (512,)
        assert obs.dtype == np.float32

    def test_encode_batch(self):
        enc = ObservationEncoder(4)
        state = make_state()
        batch = enc.encode_batch([state, state], [0, 1])
        assert batch.shape == (2, 512)

    def test_own_hand_encoded(self):
        enc = ObservationEncoder(4)
        state = make_state(hands=[
            [CardType.DEFUSE, CardType.DEFUSE, CardType.SKIP],
            [CardType.ATTACK],
            [CardType.SKIP],
            [CardType.SKIP],
        ])
        obs = enc.encode(state, 0)
        # Defuse = index 1, normalized by /10
        assert obs[CardType.DEFUSE.value] == pytest.approx(0.2)  # 2/10
        assert obs[CardType.SKIP.value] == pytest.approx(0.1)  # 1/10

    def test_information_hiding_no_opponent_hands(self):
        """Verify opponent hand contents are NOT in the observation."""
        enc = ObservationEncoder(4)
        # Give player 1 a very distinctive hand
        state1 = make_state(hands=[
            [CardType.SKIP],
            [CardType.ATTACK, CardType.ATTACK, CardType.ATTACK],
            [CardType.SKIP],
            [CardType.SKIP],
        ])
        state2 = make_state(hands=[
            [CardType.SKIP],
            [CardType.DEFUSE, CardType.DEFUSE, CardType.DEFUSE],
            [CardType.SKIP],
            [CardType.SKIP],
        ])
        obs1 = enc.encode(state1, 0)
        obs2 = enc.encode(state2, 0)
        # Own hand is the same, opponent hand differs but...
        # The obs should differ ONLY in opponent hand size (same: 3),
        # so they should be identical for player 0's view
        # (since we don't encode opponent hand contents)
        np.testing.assert_array_equal(obs1, obs2)

    def test_different_hands_different_obs(self):
        enc = ObservationEncoder(4)
        state1 = make_state(hands=[
            [CardType.SKIP],
            [CardType.SKIP],
            [CardType.SKIP],
            [CardType.SKIP],
        ])
        state2 = make_state(hands=[
            [CardType.ATTACK],
            [CardType.SKIP],
            [CardType.SKIP],
            [CardType.SKIP],
        ])
        obs1 = enc.encode(state1, 0)
        obs2 = enc.encode(state2, 0)
        assert not np.array_equal(obs1, obs2)

    def test_known_top_cards_encoded(self):
        enc = ObservationEncoder(4)
        state = make_state()
        state.known_top_cards[0] = [CardType.ATTACK, CardType.SKIP, CardType.NOPE]
        obs = enc.encode(state, 0)
        # Known top cards at offset 164
        # Slot 0: ATTACK (value=2)
        assert obs[164 + 0 * 24 + CardType.ATTACK.value] == 1.0
        # Slot 1: SKIP (value=3)
        assert obs[164 + 1 * 24 + CardType.SKIP.value] == 1.0

    def test_known_top_cards_hidden_from_other_player(self):
        enc = ObservationEncoder(4)
        state = make_state()
        state.known_top_cards[0] = [CardType.ATTACK, CardType.SKIP, CardType.NOPE]
        obs_p1 = enc.encode(state, 1)
        # Player 1 should NOT see player 0's known cards
        assert obs_p1[164:236].sum() == 0.0

    def test_phase_one_hot(self):
        enc = ObservationEncoder(4)
        state = make_state()
        state.phase = GamePhase.FAVOR_GIVE
        obs = enc.encode(state, 0)
        # Phase at offset 153, FAVOR_GIVE = 4
        assert obs[153 + GamePhase.FAVOR_GIVE] == 1.0
        assert obs[153:160].sum() == 1.0  # One-hot
