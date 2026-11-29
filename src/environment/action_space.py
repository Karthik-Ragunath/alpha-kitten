"""Flat discrete action space with legal action masking for Exploding Kittens."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.environment.cards import CardType, CAT_CARDS, NUM_CARD_TYPES
from src.environment.game_engine import Action, ActionType, GameEngine
from src.environment.game_state import GamePhase, GameState

# Action space layout (flat indices):
# 0: DRAW
# 1: DRAW_BOTTOM
# 2-15: Play single action card (one per relevant card type) = 14 slots
# 16-19: Play action card with target (TARGETED_ATTACK * 4 targets) = 4
# 20-23: Play FAVOR with target = 4
# 24-47: Play cat pair (6 cat types * 4 targets) = 24
# 48-119: Play cat triple (6 cat types * 4 targets * 3 requested card slots) = 72
#         (requested card encoded as index into target's hand, capped at 3)
# 120-123: Play five different (4 discard card slots) = 4
# 124-153: Defuse insert position (30 max positions) = 30
# 154-177: Favor give card (24 card types) = 24
# 178: PLAY_NOPE
# 179: PASS_NOPE
# Total: 180

MAX_PLAYERS = 5
MAX_DEFUSE_POSITIONS = 30

# Action indices
DRAW_IDX = 0
DRAW_BOTTOM_IDX = 1

# Single-play action cards (no target needed)
SINGLE_ACTION_CARDS = [
    CardType.ATTACK, CardType.SKIP, CardType.SHUFFLE,
    CardType.SEE_THE_FUTURE, CardType.SEE_THE_FUTURE_5,
    CardType.ALTER_THE_FUTURE, CardType.ALTER_THE_FUTURE_5,
    CardType.SWAP_TOP_AND_BOTTOM, CardType.GARBAGE_COLLECTION,
    CardType.SUPER_SKIP,
]
SINGLE_ACTION_START = 2
SINGLE_ACTION_END = SINGLE_ACTION_START + len(SINGLE_ACTION_CARDS)  # 12

# Targeted attack (target 0-3)
TARGETED_ATTACK_START = SINGLE_ACTION_END  # 12
TARGETED_ATTACK_END = TARGETED_ATTACK_START + MAX_PLAYERS  # 17

# Favor with target (target 0-3)
FAVOR_START = TARGETED_ATTACK_END  # 17
FAVOR_END = FAVOR_START + MAX_PLAYERS  # 22

# Cat pair: 6 cat types * 5 targets = 30
CAT_PAIR_START = FAVOR_END  # 22
CAT_TYPES_LIST = sorted(CAT_CARDS, key=lambda c: c.value)
CAT_PAIR_END = CAT_PAIR_START + len(CAT_TYPES_LIST) * MAX_PLAYERS  # 52

# Cat triple: naming the card you want is a SECOND decision, not packed into
# this index, because 6 cat types * 5 targets * 24 named cards = 720 slots.
# Step 1 (here): which cat type to burn, and at whom. 6 * 5 = 30 slots.
CAT_TRIPLE_START = CAT_PAIR_END  # 52
NUM_REQUESTABLE = NUM_CARD_TYPES  # 24
CAT_TRIPLE_END = CAT_TRIPLE_START + len(CAT_TYPES_LIST) * MAX_PLAYERS  # 82
# Step 2: the named card, taken in GamePhase.CAT_TRIPLE_NAME. These 24 slots
# were reserved for exactly this and then never wired up, leaving them dead
# while the decoder silently named the target's hand[0] instead.
REQUESTED_CARD_START = CAT_TRIPLE_END  # 82
REQUESTED_CARD_END = REQUESTED_CARD_START + NUM_CARD_TYPES  # 106

# Five different (pick from discard by card type)
FIVE_DIFF_START = REQUESTED_CARD_END  # 106
FIVE_DIFF_END = FIVE_DIFF_START + NUM_CARD_TYPES  # 130

# Defuse insert position
DEFUSE_INSERT_START = FIVE_DIFF_END  # 130
DEFUSE_INSERT_END = DEFUSE_INSERT_START + MAX_DEFUSE_POSITIONS  # 160

# Favor give card
FAVOR_GIVE_START = DEFUSE_INSERT_END  # 160
FAVOR_GIVE_END = FAVOR_GIVE_START + NUM_CARD_TYPES  # 184

# Nope actions
NOPE_IDX = FAVOR_GIVE_END  # 184
PASS_NOPE_IDX = NOPE_IDX + 1  # 185

NUM_ACTIONS = PASS_NOPE_IDX + 1  # 186

CARD_TO_SINGLE_ACTION = {card: ActionType(ActionType.PLAY_ATTACK + i)
                          for i, card in enumerate([
                              CardType.ATTACK, CardType.SKIP, CardType.SHUFFLE,
                          ])}

# Map from CardType to ActionType for single-play
_SINGLE_CARD_TO_ACTION_TYPE: dict[CardType, ActionType] = {
    CardType.ATTACK: ActionType.PLAY_ATTACK,
    CardType.SKIP: ActionType.PLAY_SKIP,
    CardType.SHUFFLE: ActionType.PLAY_SHUFFLE,
    CardType.SEE_THE_FUTURE: ActionType.PLAY_SEE_THE_FUTURE,
    CardType.SEE_THE_FUTURE_5: ActionType.PLAY_SEE_THE_FUTURE_5,
    CardType.ALTER_THE_FUTURE: ActionType.PLAY_ALTER_THE_FUTURE,
    CardType.ALTER_THE_FUTURE_5: ActionType.PLAY_ALTER_THE_FUTURE_5,
    CardType.SWAP_TOP_AND_BOTTOM: ActionType.PLAY_SWAP_TOP_AND_BOTTOM,
    CardType.GARBAGE_COLLECTION: ActionType.PLAY_GARBAGE_COLLECTION,
    CardType.SUPER_SKIP: ActionType.PLAY_SUPER_SKIP,
}


def _defuse_position_to_slot(position: int, deck_size: int) -> int:
    """Map an engine insert position (0..deck_size) onto the 30 encoder slots.

    When the deck holds fewer than 30 cards, positions map 1:1. For deeper
    decks the slots spread proportionally so that slot 0 is always the top
    and slot 29 is always the very bottom (position == deck_size). The old
    behavior clamped everything past 29, making deep burials unreachable.
    """
    if deck_size < MAX_DEFUSE_POSITIONS:
        return max(0, min(position, MAX_DEFUSE_POSITIONS - 1))
    position = max(0, min(position, deck_size))
    return round(position * (MAX_DEFUSE_POSITIONS - 1) / deck_size)


def _defuse_slot_to_position(slot: int, deck_size: int) -> int:
    """Inverse of _defuse_position_to_slot (representative position per slot)."""
    slot = max(0, min(slot, MAX_DEFUSE_POSITIONS - 1))
    if deck_size < MAX_DEFUSE_POSITIONS:
        return min(slot, deck_size)
    return round(slot * deck_size / (MAX_DEFUSE_POSITIONS - 1))


class ActionEncoder:
    """Encode/decode between semantic Actions and flat integer indices."""

    def __init__(self, num_players: int = 2):
        self.num_players = num_players

    @property
    def num_actions(self) -> int:
        return NUM_ACTIONS

    def encode(self, action: Action, state: GameState) -> int:
        """Convert a semantic Action to a flat index."""
        match action.action_type:
            case ActionType.DRAW:
                return DRAW_IDX
            case ActionType.DRAW_BOTTOM:
                return DRAW_BOTTOM_IDX
            case ActionType.PLAY_NOPE:
                return NOPE_IDX
            case ActionType.PASS_NOPE:
                return PASS_NOPE_IDX
            case ActionType.DEFUSE_INSERT:
                slot = _defuse_position_to_slot(action.position, state.deck.size)
                return DEFUSE_INSERT_START + slot
            case ActionType.FAVOR_GIVE:
                if action.favor_card is not None:
                    return FAVOR_GIVE_START + action.favor_card.value
                return FAVOR_GIVE_START
            case ActionType.PLAY_TARGETED_ATTACK:
                return TARGETED_ATTACK_START + action.target_player
            case ActionType.PLAY_FAVOR:
                return FAVOR_START + action.target_player
            case ActionType.PLAY_CAT_PAIR:
                if action.cat_cards:
                    cat_idx = CAT_TYPES_LIST.index(action.cat_cards[0])
                    return CAT_PAIR_START + cat_idx * MAX_PLAYERS + action.target_player
                return CAT_PAIR_START
            case ActionType.PLAY_CAT_TRIPLE:
                if action.cat_cards:
                    cat_idx = CAT_TYPES_LIST.index(action.cat_cards[0])
                    return CAT_TRIPLE_START + cat_idx * MAX_PLAYERS + action.target_player
                return CAT_TRIPLE_START
            case ActionType.CAT_TRIPLE_NAME:
                if action.requested_card is not None:
                    return REQUESTED_CARD_START + action.requested_card.value
                return REQUESTED_CARD_START
            case ActionType.PLAY_FIVE_DIFFERENT:
                if action.requested_card is not None:
                    return FIVE_DIFF_START + action.requested_card.value
                return FIVE_DIFF_START
            case _:
                # Single action card
                for i, card_type in enumerate(SINGLE_ACTION_CARDS):
                    if _SINGLE_CARD_TO_ACTION_TYPE.get(card_type) == action.action_type:
                        return SINGLE_ACTION_START + i
                return 0

    def decode(self, action_idx: int, state: GameState) -> Action:
        """Convert a flat index back to a semantic Action."""
        player = state.current_player
        hand = state.players[player].hand
        hand_counts = Counter(hand)

        if action_idx == DRAW_IDX:
            return Action(ActionType.DRAW, player=player)

        if action_idx == DRAW_BOTTOM_IDX:
            return Action(ActionType.DRAW_BOTTOM, player=player)

        if action_idx == NOPE_IDX:
            return Action(ActionType.PLAY_NOPE, player=player)

        if action_idx == PASS_NOPE_IDX:
            return Action(ActionType.PASS_NOPE, player=player)

        if SINGLE_ACTION_START <= action_idx < SINGLE_ACTION_END:
            card_type = SINGLE_ACTION_CARDS[action_idx - SINGLE_ACTION_START]
            action_type = _SINGLE_CARD_TO_ACTION_TYPE[card_type]
            return Action(action_type, player=player)

        if TARGETED_ATTACK_START <= action_idx < TARGETED_ATTACK_END:
            target = action_idx - TARGETED_ATTACK_START
            return Action(ActionType.PLAY_TARGETED_ATTACK, player=player, target_player=target)

        if FAVOR_START <= action_idx < FAVOR_END:
            target = action_idx - FAVOR_START
            return Action(ActionType.PLAY_FAVOR, player=player, target_player=target)

        if CAT_PAIR_START <= action_idx < CAT_PAIR_END:
            offset = action_idx - CAT_PAIR_START
            cat_idx = offset // MAX_PLAYERS
            target = offset % MAX_PLAYERS
            cat_type = CAT_TYPES_LIST[cat_idx]
            return Action(
                ActionType.PLAY_CAT_PAIR, player=player, target_player=target,
                cat_cards=[cat_type, cat_type],
            )

        if CAT_TRIPLE_START <= action_idx < CAT_TRIPLE_END:
            offset = action_idx - CAT_TRIPLE_START
            cat_idx = offset // MAX_PLAYERS
            target = offset % MAX_PLAYERS
            cat_type = CAT_TYPES_LIST[cat_idx]
            # requested_card is deliberately left unset: naming the card is a
            # separate blind decision made in GamePhase.CAT_TRIPLE_NAME. This
            # used to default to the target's hand[0], which read the
            # opponent's private hand and made the steal never miss.
            return Action(
                ActionType.PLAY_CAT_TRIPLE, player=player, target_player=target,
                cat_cards=[cat_type, cat_type, cat_type],
            )

        if REQUESTED_CARD_START <= action_idx < REQUESTED_CARD_END:
            # Second half of a cat triple: the card being asked for.
            card_type = CardType(action_idx - REQUESTED_CARD_START)
            return Action(ActionType.CAT_TRIPLE_NAME, player=player, requested_card=card_type)

        if FIVE_DIFF_START <= action_idx < FIVE_DIFF_END:
            requested = CardType(action_idx - FIVE_DIFF_START)
            unique_cards = sorted(set(hand), key=lambda c: c.value)
            five = list(unique_cards[:5]) if len(unique_cards) >= 5 else []
            return Action(
                ActionType.PLAY_FIVE_DIFFERENT, player=player,
                five_cards=five, requested_card=requested,
            )

        if DEFUSE_INSERT_START <= action_idx < DEFUSE_INSERT_END:
            slot = action_idx - DEFUSE_INSERT_START
            pos = _defuse_slot_to_position(slot, state.deck.size)
            return Action(ActionType.DEFUSE_INSERT, player=player, position=pos)

        if FAVOR_GIVE_START <= action_idx < FAVOR_GIVE_END:
            card_type = CardType(action_idx - FAVOR_GIVE_START)
            return Action(ActionType.FAVOR_GIVE, player=player, favor_card=card_type)

        return Action(ActionType.DRAW, player=player)

    def get_action_mask(self, state: GameState) -> np.ndarray:
        """Get boolean mask of legal actions for the current player."""
        mask = np.zeros(NUM_ACTIONS, dtype=np.bool_)
        legal_actions = GameEngine.get_legal_actions(state)

        for action in legal_actions:
            idx = self.encode(action, state)
            if 0 <= idx < NUM_ACTIONS:
                mask[idx] = True

        return mask

    def legal_action_indices(self, state: GameState) -> list[int]:
        """Get list of legal action indices."""
        mask = self.get_action_mask(state)
        return list(np.where(mask)[0])
