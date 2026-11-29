"""Card definitions and Deck class for Exploding Kittens."""
from __future__ import annotations

import random
from enum import IntEnum
from typing import Optional


class CardType(IntEnum):
    """All 24 card types from base game + expansions."""
    # Core cards
    EXPLODING_KITTEN = 0
    DEFUSE = 1

    # Action cards
    ATTACK = 2
    SKIP = 3
    FAVOR = 4
    SHUFFLE = 5
    SEE_THE_FUTURE = 6
    NOPE = 7

    # Cat cards (used in combos)
    TACO_CAT = 8
    RAINBOW_RALPHING_CAT = 9
    BEARD_CAT = 10
    CATTERMELON = 11
    HAIRY_POTATO_CAT = 12

    # Expansion cards - Imploding Kittens
    IMPLODING_KITTEN = 13
    TARGETED_ATTACK = 14
    ALTER_THE_FUTURE = 15
    DRAW_FROM_BOTTOM = 16
    FERAL_CAT = 17

    # Expansion cards - Streaking Kittens
    STREAKING_KITTEN = 18
    SUPER_SKIP = 19
    SEE_THE_FUTURE_5 = 20
    ALTER_THE_FUTURE_5 = 21
    SWAP_TOP_AND_BOTTOM = 22
    GARBAGE_COLLECTION = 23


# Number of each card in the deck (before dealing)
# This is the full deck composition for base + expansions
BASE_DECK_COMPOSITION: dict[CardType, int] = {
    # Exploding Kittens: num_players - 1 (added dynamically)
    CardType.DEFUSE: 6,
    CardType.ATTACK: 4,
    CardType.SKIP: 4,
    CardType.FAVOR: 4,
    CardType.SHUFFLE: 4,
    CardType.SEE_THE_FUTURE: 5,
    CardType.NOPE: 5,
    CardType.TACO_CAT: 4,
    CardType.RAINBOW_RALPHING_CAT: 4,
    CardType.BEARD_CAT: 4,
    CardType.CATTERMELON: 4,
    CardType.HAIRY_POTATO_CAT: 4,
    # Expansion cards
    CardType.IMPLODING_KITTEN: 1,
    CardType.TARGETED_ATTACK: 3,
    CardType.ALTER_THE_FUTURE: 4,
    CardType.DRAW_FROM_BOTTOM: 4,
    CardType.FERAL_CAT: 4,
    CardType.STREAKING_KITTEN: 1,
    CardType.SUPER_SKIP: 1,
    CardType.SEE_THE_FUTURE_5: 1,
    CardType.ALTER_THE_FUTURE_5: 1,
    CardType.SWAP_TOP_AND_BOTTOM: 3,
    # Official Streaking Kittens ships exactly 1 Garbage Collection (was 3 here,
    # which tripled a card that turned out to dominate game outcomes).
    CardType.GARBAGE_COLLECTION: 1,
}

# NOTE on expansion fidelity: this composition omits 4 official expansion card
# types (Reverse x4 from Imploding Kittens; Mark x3, Curse of the Cat Butt x2,
# Catomic Bomb x1 and the extra Exploding Kitten from Streaking Kittens), and
# IMPLODING_KITTEN / STREAKING_KITTEN have no implemented mechanics. The
# expansion path is therefore NOT rules-faithful; training uses base_game_only.

# The 13 card types of the official 2022 Original Edition base game.
BASE_GAME_CARD_TYPES = frozenset({
    CardType.EXPLODING_KITTEN,
    CardType.DEFUSE,
    CardType.ATTACK,
    CardType.SKIP,
    CardType.FAVOR,
    CardType.SHUFFLE,
    CardType.SEE_THE_FUTURE,
    CardType.NOPE,
    CardType.TACO_CAT,
    CardType.RAINBOW_RALPHING_CAT,
    CardType.BEARD_CAT,
    CardType.CATTERMELON,
    CardType.HAIRY_POTATO_CAT,
})

# Cards that can never legitimately sit in a hand, so naming one with a cat
# triple would be a guaranteed miss with no strategic content.
_UNHOLDABLE = frozenset({
    CardType.EXPLODING_KITTEN,
    CardType.IMPLODING_KITTEN,
    CardType.STREAKING_KITTEN,
})


def requestable_card_types(base_game_only: bool) -> list[CardType]:
    """Card types a cat triple may name, in stable order.

    The official Three of a Kind is a BLIND guess ("you get to name the card
    you want from the other player. If they have it, you get to take it. If
    not, you get nothing"), so this is the whole ruleset's holdable cards, not
    the target's actual hand.
    """
    pool = BASE_GAME_CARD_TYPES if base_game_only else set(CardType)
    return sorted(pool - _UNHOLDABLE, key=lambda c: c.value)

# Cards that count as "cat" cards for combo purposes
CAT_CARDS = frozenset({
    CardType.TACO_CAT,
    CardType.RAINBOW_RALPHING_CAT,
    CardType.BEARD_CAT,
    CardType.CATTERMELON,
    CardType.HAIRY_POTATO_CAT,
    CardType.FERAL_CAT,
})

# Cards that can be noped
NOPE_ELIGIBLE = frozenset({
    CardType.ATTACK,
    CardType.SKIP,
    CardType.FAVOR,
    CardType.SHUFFLE,
    CardType.SEE_THE_FUTURE,
    CardType.TARGETED_ATTACK,
    CardType.ALTER_THE_FUTURE,
    CardType.DRAW_FROM_BOTTOM,
    CardType.SUPER_SKIP,
    CardType.SEE_THE_FUTURE_5,
    CardType.ALTER_THE_FUTURE_5,
    CardType.SWAP_TOP_AND_BOTTOM,
    CardType.GARBAGE_COLLECTION,
    # Cat combos are also nope-eligible (handled at action level)
})

NUM_CARD_TYPES = len(CardType)


class Deck:
    """Represents the draw pile with operations for game play."""

    def __init__(self, cards: Optional[list[CardType]] = None):
        self._cards: list[CardType] = list(cards) if cards is not None else []

    @staticmethod
    def build_deck(
        num_players: int,
        rng: Optional[random.Random] = None,
        base_game_only: bool = False,
    ) -> Deck:
        """Build a full deck for the given number of players.

        Deck composition:
        - All cards from BASE_DECK_COMPOSITION (base-game types only when
          base_game_only is set)
        - Exploding Kittens: num_players - 1
        - Defuses dealt to players are removed from deck later during deal()

        Note: EKs and extra Defuses are added AFTER dealing, not before.
        This method builds the initial deal-from deck (no EKs yet).
        """
        cards: list[CardType] = []
        for card_type, count in BASE_DECK_COMPOSITION.items():
            if base_game_only and card_type not in BASE_GAME_CARD_TYPES:
                continue
            cards.extend([card_type] * count)

        deck = Deck(cards)
        if rng is not None:
            rng.shuffle(deck._cards)
        else:
            random.shuffle(deck._cards)
        return deck

    def deal(self, num_cards: int) -> list[CardType]:
        """Deal num_cards from the top of the deck."""
        dealt = self._cards[:num_cards]
        self._cards = self._cards[num_cards:]
        return dealt

    def draw_top(self) -> Optional[CardType]:
        """Draw the top card. Returns None if deck is empty."""
        if not self._cards:
            return None
        return self._cards.pop(0)

    def draw_bottom(self) -> Optional[CardType]:
        """Draw the bottom card. Returns None if deck is empty."""
        if not self._cards:
            return None
        return self._cards.pop()

    def insert_at(self, card: CardType, position: int) -> None:
        """Insert a card at the given position (0 = top)."""
        position = max(0, min(position, len(self._cards)))
        self._cards.insert(position, card)

    def shuffle(self, rng: Optional[random.Random] = None) -> None:
        """Shuffle the deck."""
        if rng is not None:
            rng.shuffle(self._cards)
        else:
            random.shuffle(self._cards)

    def peek_top(self, n: int = 3) -> list[CardType]:
        """Peek at the top n cards without removing them."""
        return list(self._cards[:n])

    def add_cards(self, cards: list[CardType]) -> None:
        """Add cards to the deck (used for inserting EKs after dealing)."""
        self._cards.extend(cards)

    def remove_one(self, card_type: CardType) -> bool:
        """Remove one instance of a card type. Returns True if found."""
        try:
            self._cards.remove(card_type)
            return True
        except ValueError:
            return False

    @property
    def size(self) -> int:
        return len(self._cards)

    @property
    def cards(self) -> list[CardType]:
        return list(self._cards)

    @property
    def is_empty(self) -> bool:
        return len(self._cards) == 0

    def __len__(self) -> int:
        return len(self._cards)

    def __repr__(self) -> str:
        return f"Deck({len(self._cards)} cards)"

    def copy(self) -> Deck:
        return Deck(list(self._cards))


def setup_game_deck(
    num_players: int,
    rng: Optional[random.Random] = None,
    base_game_only: bool = False,
) -> tuple[Deck, list[list[CardType]]]:
    """Set up the game: build deck, deal hands, insert EKs.

    Follows the official 2022 Original Edition setup:
    - Each hand gets 7 dealt cards + 1 Defuse (8 total)
    - At 2-3 players, only 2 extra Defuses go back into the deck; the rest
      are removed from the game. At 4-5 players all extras go back.
    - (num_players - 1) Exploding Kittens are shuffled into the deck.
    """
    if not 2 <= num_players <= 5:
        raise ValueError(f"num_players must be 2-5, got {num_players}")

    _rng = rng or random.Random()

    # Build deck without EKs
    deck = Deck.build_deck(num_players, _rng, base_game_only=base_game_only)

    # Remove all defuses from deck - we'll deal them separately
    defuses_in_deck = sum(1 for c in deck.cards if c == CardType.DEFUSE)
    for _ in range(defuses_in_deck):
        deck.remove_one(CardType.DEFUSE)

    # Deal 7 cards per player from remaining deck
    hands: list[list[CardType]] = []
    for _ in range(num_players):
        hand = deck.deal(7)
        # Give each player 1 Defuse
        hand.append(CardType.DEFUSE)
        hands.append(hand)

    # Put extra defuses back. Official rule: with 2 or 3 players, insert only
    # 2 of the extras and remove the rest from the game entirely.
    remaining_defuses = defuses_in_deck - num_players
    if num_players <= 3:
        remaining_defuses = min(remaining_defuses, 2)
    for _ in range(remaining_defuses):
        deck.add_cards([CardType.DEFUSE])

    # Insert EKs into deck
    num_ek = num_players - 1
    deck.add_cards([CardType.EXPLODING_KITTEN] * num_ek)

    # Shuffle deck with EKs
    deck.shuffle(_rng)

    return deck, hands
