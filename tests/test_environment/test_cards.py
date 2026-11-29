"""Tests for card definitions and Deck class."""
import random
from collections import Counter

import pytest

from src.environment.cards import (
    CardType,
    Deck,
    BASE_DECK_COMPOSITION,
    CAT_CARDS,
    NUM_CARD_TYPES,
    setup_game_deck,
)


class TestCardType:
    def test_all_24_card_types(self):
        assert NUM_CARD_TYPES == 24

    def test_card_values_sequential(self):
        values = [c.value for c in CardType]
        assert values == list(range(24))

    def test_cat_cards_defined(self):
        assert CardType.TACO_CAT in CAT_CARDS
        assert CardType.FERAL_CAT in CAT_CARDS
        assert CardType.EXPLODING_KITTEN not in CAT_CARDS
        assert len(CAT_CARDS) == 6


class TestDeck:
    def test_build_deck_composition(self):
        rng = random.Random(42)
        deck = Deck.build_deck(4, rng)
        counts = Counter(deck.cards)
        for card_type, expected in BASE_DECK_COMPOSITION.items():
            assert counts[card_type] == expected, f"{card_type.name}: expected {expected}, got {counts[card_type]}"

    def test_build_deck_no_exploding_kittens(self):
        deck = Deck.build_deck(4, random.Random(0))
        counts = Counter(deck.cards)
        assert counts[CardType.EXPLODING_KITTEN] == 0

    def test_draw_top(self):
        deck = Deck([CardType.ATTACK, CardType.SKIP, CardType.NOPE])
        assert deck.draw_top() == CardType.ATTACK
        assert deck.size == 2

    def test_draw_bottom(self):
        deck = Deck([CardType.ATTACK, CardType.SKIP, CardType.NOPE])
        assert deck.draw_bottom() == CardType.NOPE
        assert deck.size == 2

    def test_draw_empty(self):
        deck = Deck([])
        assert deck.draw_top() is None
        assert deck.draw_bottom() is None

    def test_insert_at_top(self):
        deck = Deck([CardType.SKIP, CardType.NOPE])
        deck.insert_at(CardType.ATTACK, 0)
        assert deck.cards[0] == CardType.ATTACK
        assert deck.size == 3

    def test_insert_at_bottom(self):
        deck = Deck([CardType.SKIP, CardType.NOPE])
        deck.insert_at(CardType.ATTACK, 100)
        assert deck.cards[-1] == CardType.ATTACK

    def test_insert_at_middle(self):
        deck = Deck([CardType.SKIP, CardType.NOPE])
        deck.insert_at(CardType.ATTACK, 1)
        assert deck.cards[1] == CardType.ATTACK

    def test_shuffle_changes_order(self):
        cards = [CardType(i % NUM_CARD_TYPES) for i in range(20)]
        deck = Deck(list(cards))
        deck.shuffle(random.Random(99))
        # Very unlikely to stay in order
        assert deck.cards != cards

    def test_peek_top(self):
        deck = Deck([CardType.ATTACK, CardType.SKIP, CardType.NOPE, CardType.FAVOR])
        top3 = deck.peek_top(3)
        assert top3 == [CardType.ATTACK, CardType.SKIP, CardType.NOPE]
        assert deck.size == 4  # Peek doesn't remove

    def test_peek_top_fewer_than_n(self):
        deck = Deck([CardType.ATTACK])
        top3 = deck.peek_top(3)
        assert top3 == [CardType.ATTACK]

    def test_deal(self):
        deck = Deck([CardType.ATTACK, CardType.SKIP, CardType.NOPE])
        dealt = deck.deal(2)
        assert dealt == [CardType.ATTACK, CardType.SKIP]
        assert deck.size == 1

    def test_remove_one(self):
        deck = Deck([CardType.ATTACK, CardType.SKIP, CardType.ATTACK])
        assert deck.remove_one(CardType.ATTACK) is True
        assert deck.size == 2
        counts = Counter(deck.cards)
        assert counts[CardType.ATTACK] == 1

    def test_remove_one_not_found(self):
        deck = Deck([CardType.SKIP])
        assert deck.remove_one(CardType.ATTACK) is False
        assert deck.size == 1

    def test_copy(self):
        deck = Deck([CardType.ATTACK, CardType.SKIP])
        copy = deck.copy()
        copy.draw_top()
        assert deck.size == 2  # Original unchanged
        assert copy.size == 1


class TestSetupGameDeck:
    @pytest.mark.parametrize("num_players", [2, 3, 4, 5])
    def test_hand_size(self, num_players):
        _, hands = setup_game_deck(num_players, random.Random(42))
        for hand in hands:
            assert len(hand) == 8  # 7 dealt + 1 Defuse

    @pytest.mark.parametrize("num_players", [2, 3, 4, 5])
    def test_each_hand_has_defuse(self, num_players):
        _, hands = setup_game_deck(num_players, random.Random(42))
        for hand in hands:
            assert CardType.DEFUSE in hand

    @pytest.mark.parametrize("num_players", [2, 3, 4, 5])
    def test_deck_has_correct_ek_count(self, num_players):
        deck, _ = setup_game_deck(num_players, random.Random(42))
        ek_count = sum(1 for c in deck.cards if c == CardType.EXPLODING_KITTEN)
        assert ek_count == num_players - 1

    @pytest.mark.parametrize("num_players", [2, 3, 4, 5])
    def test_no_ek_in_hands(self, num_players):
        _, hands = setup_game_deck(num_players, random.Random(42))
        for hand in hands:
            assert CardType.EXPLODING_KITTEN not in hand

    @pytest.mark.parametrize("num_players", [2, 3, 4, 5])
    def test_total_card_count(self, num_players):
        deck, hands = setup_game_deck(num_players, random.Random(42))
        total_in_hands = sum(len(h) for h in hands)
        total = deck.size + total_in_hands
        # Total = BASE_DECK_COMPOSITION + (num_players - 1) EKs, minus the
        # Defuses removed from the game per the official rule: at 2-3 players
        # only 2 extra Defuses go back into the deck, the rest are removed.
        expected_base = sum(BASE_DECK_COMPOSITION.values())
        extra_defuses = 6 - num_players
        removed_defuses = max(0, extra_defuses - 2) if num_players <= 3 else 0
        expected_total = expected_base + (num_players - 1) - removed_defuses
        assert total == expected_total

    def test_invalid_player_count(self):
        with pytest.raises(ValueError):
            setup_game_deck(1)
        with pytest.raises(ValueError):
            setup_game_deck(6)

    def test_seed_reproducibility(self):
        deck1, hands1 = setup_game_deck(4, random.Random(123))
        deck2, hands2 = setup_game_deck(4, random.Random(123))
        assert deck1.cards == deck2.cards
        assert hands1 == hands2

    def test_different_seeds_different_results(self):
        deck1, hands1 = setup_game_deck(4, random.Random(1))
        deck2, hands2 = setup_game_deck(4, random.Random(2))
        # Very unlikely to be identical
        assert deck1.cards != deck2.cards or hands1 != hands2
