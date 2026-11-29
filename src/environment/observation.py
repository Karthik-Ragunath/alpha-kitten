"""Observation encoding for Exploding Kittens - 512-dim fixed vector."""
from __future__ import annotations

from collections import Counter

import numpy as np

from src.environment.cards import CardType, NUM_CARD_TYPES
from src.environment.game_state import GamePhase, GameState

OBS_DIM = 512
MAX_PLAYERS = 5
NUM_PHASES = len(GamePhase)


class ObservationEncoder:
    """Encode game state into a fixed 512-dim observation vector.

    Layout:
    - [0:24]     Own hand counts (one per card type)
    - [24:48]    Discard pile counts
    - [48:52]    Per-opponent: alive (binary) - up to 4 opponents
    - [52:56]    Per-opponent: hand size (normalized)
    - [56:152]   Per-opponent: cards played history counts (24 * 4) = 96
    - [152:153]  Deck size (normalized)
    - [153:160]  Phase one-hot (7 phases)
    - [160:161]  Turns remaining (normalized)
    - [161:162]  Turn direction
    - [162:163]  Num alive players (normalized)
    - [163:164]  Current player index (normalized)
    - [164:236]  Known top cards one-hot (3 slots * 24 card types) = 72
    - [236:512]  Padding zeros (276 dims for future use)

    STRICT information hiding: no opponent hands, no deck order
    (except see-the-future knowledge).
    """

    def __init__(self, num_players: int = 2):
        self.num_players = num_players

    @property
    def obs_dim(self) -> int:
        return OBS_DIM

    def encode(self, state: GameState, player_idx: int) -> np.ndarray:
        """Encode the game state from player_idx's perspective."""
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        offset = 0

        # Own hand counts [0:24]
        hand_counts = Counter(state.players[player_idx].hand)
        for ct in CardType:
            obs[offset + ct.value] = hand_counts.get(ct, 0) / 10.0  # normalize
        offset += NUM_CARD_TYPES  # 24

        # Discard pile counts [24:48]
        discard_counts = Counter(state.discard)
        for ct in CardType:
            obs[offset + ct.value] = discard_counts.get(ct, 0) / 10.0
        offset += NUM_CARD_TYPES  # 48

        # Per-opponent features (up to 4 opponents)
        opponents = [i for i in range(state.num_players) if i != player_idx]

        # Opponent alive [48:52]
        for i, opp in enumerate(opponents[:4]):
            obs[offset + i] = 1.0 if state.players[opp].alive else 0.0
        offset += 4  # 52

        # Opponent hand sizes [52:56]
        for i, opp in enumerate(opponents[:4]):
            obs[offset + i] = len(state.players[opp].hand) / 20.0
        offset += 4  # 56

        # Per-opponent card play history (from discard - approximation)
        # 4 opponents * 24 card types = 96
        # We use discard as a proxy (not perfect but doesn't leak private info)
        for i, opp in enumerate(opponents[:4]):
            # We don't track per-player play history yet, fill with 0
            pass
        offset += 4 * NUM_CARD_TYPES  # 152

        # Deck size [152]
        obs[offset] = state.deck.size / 60.0
        offset += 1  # 153

        # Phase one-hot [153:160]
        obs[offset + int(state.phase)] = 1.0
        offset += NUM_PHASES  # 160

        # Turns remaining [160]
        obs[offset] = state.players[player_idx].turns_remaining / 5.0
        offset += 1  # 161

        # Turn direction [161]
        obs[offset] = (state.turn_direction + 1) / 2.0  # 0 or 1
        offset += 1  # 162

        # Num alive [162]
        obs[offset] = state.num_alive / state.num_players
        offset += 1  # 163

        # Current player (relative) [163]
        obs[offset] = 1.0 if state.current_player == player_idx else 0.0
        offset += 1  # 164

        # Known top cards [164:236] - 3 slots * 24 card types
        known = state.known_top_cards.get(player_idx, [])
        for slot_idx, card in enumerate(known[:3]):
            obs[offset + slot_idx * NUM_CARD_TYPES + card.value] = 1.0
        offset += 3 * NUM_CARD_TYPES  # 236

        # Remaining [236:512] is zero padding
        return obs

    def encode_batch(self, states: list[GameState], player_indices: list[int]) -> np.ndarray:
        """Encode a batch of states."""
        return np.stack([
            self.encode(s, p) for s, p in zip(states, player_indices)
        ])
