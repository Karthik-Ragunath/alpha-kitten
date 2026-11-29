"""Rules-conformance and regression tests for the official 2022 base game.

These tests lock in the fixes from the 2026-09 environment audit:
- Exploding Kitten conservation (the Garbage Collection laundering bug)
- Official 2-player setup (1 EK, 4 Defuses in play)
- Turn order after nope windows (Skip/Attack advanced from the wrong seat)
- Attack turn counts (fresh attack = exactly 2 turns)
- Defusing under attack ends only one turn
- Phase guard in GameEngine.step (out-of-phase actions are no-ops)
- Base-game-only composition (no expansion cards, no five-different combo)
"""
import random

import pytest

from src.environment.cards import (
    BASE_GAME_CARD_TYPES,
    CardType,
    setup_game_deck,
)
from src.environment.game_engine import Action, ActionType, GameEngine
from src.environment.game_state import GamePhase


def _ek_conservation_count(state) -> int:
    """EKs in deck + discard + hands + the in-flight defused kitten."""
    in_deck = sum(1 for c in state.deck.cards if c == CardType.EXPLODING_KITTEN)
    in_discard = sum(1 for c in state.discard if c == CardType.EXPLODING_KITTEN)
    in_hands = sum(
        1 for p in state.players for c in p.hand if c == CardType.EXPLODING_KITTEN
    )
    in_limbo = 1 if state.phase == GamePhase.DEFUSE_INSERT else 0
    return in_deck + in_discard + in_hands + in_limbo


def _ek_in_any_hand(state) -> bool:
    return any(
        c == CardType.EXPLODING_KITTEN for p in state.players for c in p.hand
    )


class TestOfficialSetup:
    def test_2p_base_setup_counts(self):
        deck, hands = setup_game_deck(2, random.Random(42), base_game_only=True)
        assert all(len(h) == 8 for h in hands)
        assert all(h.count(CardType.DEFUSE) >= 1 for h in hands)
        # 1 Exploding Kitten in the pile
        assert deck.cards.count(CardType.EXPLODING_KITTEN) == 1
        # 4 Defuses in play total (2 dealt + 2 in the pile); 2 removed from game
        defuses = deck.cards.count(CardType.DEFUSE) + sum(
            h.count(CardType.DEFUSE) for h in hands
        )
        assert defuses == 4
        # Official draw-pile arithmetic: 56 - 4 EK - 6 D = 46; deal 14 -> 32;
        # + 2 Defuses + 1 EK = 35.
        assert deck.size == 35

    def test_base_only_deck_has_no_expansion_cards(self):
        deck, hands = setup_game_deck(2, random.Random(0), base_game_only=True)
        all_cards = deck.cards + [c for h in hands for c in h]
        assert all(c in BASE_GAME_CARD_TYPES for c in all_cards)

    def test_3p_defuse_cap(self):
        deck, hands = setup_game_deck(3, random.Random(0), base_game_only=True)
        defuses = deck.cards.count(CardType.DEFUSE) + sum(
            h.count(CardType.DEFUSE) for h in hands
        )
        # 3 dealt + 2 inserted = 5 in play (2022 edition rule)
        assert defuses == 5

    def test_4p_all_extras_back(self):
        deck, hands = setup_game_deck(4, random.Random(0), base_game_only=True)
        defuses = deck.cards.count(CardType.DEFUSE) + sum(
            h.count(CardType.DEFUSE) for h in hands
        )
        assert defuses == 6


class TestNopeTurnOrder:
    """Regression: the nope window used to leave current_player on the last
    polled opponent, so Skip/Attack resolutions advanced from the wrong seat."""

    def _state_2p(self, p0_hand, p1_hand, seed=7):
        s = GameEngine.create_initial_state(
            num_players=2, seed=seed, base_game_only=True
        )
        s.current_player = 0
        s.players[0].hand = list(p0_hand)
        s.players[1].hand = list(p1_hand)
        return s

    def test_skip_with_nope_pass_gives_opponent_the_turn(self):
        s = self._state_2p(
            [CardType.SKIP, CardType.DEFUSE], [CardType.NOPE, CardType.DEFUSE]
        )
        s = GameEngine.step(s, Action(ActionType.PLAY_SKIP, player=0), random.Random(0))
        assert s.phase == GamePhase.NOPE_WINDOW
        s = GameEngine.step(s, Action(ActionType.PASS_NOPE, player=1), random.Random(0))
        assert s.current_player == 1

    def test_attack_with_nope_pass_seats_the_victim_with_two_turns(self):
        s = self._state_2p(
            [CardType.ATTACK, CardType.DEFUSE], [CardType.NOPE, CardType.DEFUSE]
        )
        s = GameEngine.step(s, Action(ActionType.PLAY_ATTACK, player=0), random.Random(0))
        s = GameEngine.step(s, Action(ActionType.PASS_NOPE, player=1), random.Random(0))
        assert s.current_player == 1
        assert s.players[1].turns_remaining == 2
        assert s.players[0].turns_remaining >= 0

    def test_noped_skip_returns_to_source(self):
        s = self._state_2p(
            [CardType.SKIP, CardType.DEFUSE], [CardType.NOPE, CardType.DEFUSE]
        )
        s = GameEngine.step(s, Action(ActionType.PLAY_SKIP, player=0), random.Random(0))
        s = GameEngine.step(s, Action(ActionType.PLAY_NOPE, player=1), random.Random(0))
        # Skip was noped: still P0's turn, skip is spent, P0 must still act
        assert s.current_player == 0
        assert s.phase == GamePhase.PLAY_CARDS
        assert CardType.SKIP not in s.players[0].hand

    def test_no_self_renope(self):
        """A player must not be re-polled to nope their own nope."""
        s = self._state_2p(
            [CardType.SKIP, CardType.DEFUSE],
            [CardType.NOPE, CardType.NOPE, CardType.DEFUSE],
        )
        s = GameEngine.step(s, Action(ActionType.PLAY_SKIP, player=0), random.Random(0))
        s = GameEngine.step(s, Action(ActionType.PLAY_NOPE, player=1), random.Random(0))
        # P1 must not be polled again to nope its own nope. P0 IS polled (it
        # may Yup, see TestNopeChainHeadsUp) but holds no Nope here, so it is
        # auto-passed and the chain resolves with the Skip cancelled.
        assert s.phase != GamePhase.NOPE_WINDOW
        assert s.players[1].hand.count(CardType.NOPE) == 1  # only one spent


class TestAttackSemantics:
    def test_fresh_attack_gives_exactly_two_turns(self):
        s = GameEngine.create_initial_state(num_players=2, seed=3, base_game_only=True)
        s.current_player = 0
        s.players[0].hand = [CardType.ATTACK, CardType.DEFUSE]
        s.players[1].hand = [CardType.DEFUSE]  # no nope: resolves immediately
        s = GameEngine.step(s, Action(ActionType.PLAY_ATTACK, player=0), random.Random(0))
        assert s.current_player == 1
        assert s.players[1].turns_remaining == 2
        assert s.players[0].turns_remaining == 0

    def test_stacked_attack_transfers_remaining_plus_two(self):
        s = GameEngine.create_initial_state(num_players=2, seed=3, base_game_only=True)
        s.current_player = 0
        s.players[0].hand = [CardType.ATTACK, CardType.DEFUSE]
        s.players[0].turns_remaining = 2  # under attack, both turns untaken
        s.players[1].hand = [CardType.DEFUSE]
        s = GameEngine.step(s, Action(ActionType.PLAY_ATTACK, player=0), random.Random(0))
        assert s.players[1].turns_remaining == 4

    def test_drawing_under_attack_ends_only_one_turn(self):
        s = GameEngine.create_initial_state(num_players=2, seed=3, base_game_only=True)
        s.current_player = 1
        s.players[1].turns_remaining = 2
        # Ensure the top card is safe so the draw is uneventful
        if s.deck.cards[0] == CardType.EXPLODING_KITTEN:
            s.deck.draw_top()
            s.deck.add_cards([CardType.EXPLODING_KITTEN])
        s = GameEngine.step(s, Action(ActionType.DRAW, player=1), random.Random(0))
        assert s.current_player == 1
        assert s.players[1].turns_remaining == 1


class TestPhaseGuard:
    def test_draw_during_defuse_insert_is_noop(self):
        s = GameEngine.create_initial_state(num_players=2, seed=5, base_game_only=True)
        s.current_player = 0
        # Force a defused kitten in flight: move the deck's one kitten to the top
        s.players[0].hand = [CardType.DEFUSE]
        s.deck.remove_one(CardType.EXPLODING_KITTEN)
        s.deck._cards.insert(0, CardType.EXPLODING_KITTEN)
        s = GameEngine.step(s, Action(ActionType.DRAW, player=0), random.Random(0))
        assert s.phase == GamePhase.DEFUSE_INSERT
        before = _ek_conservation_count(s)
        s2 = GameEngine.step(s, Action(ActionType.DRAW, player=0), random.Random(0))
        # Out-of-phase draw must not execute: kitten conserved, phase unchanged
        assert s2.phase == GamePhase.DEFUSE_INSERT
        assert _ek_conservation_count(s2) == before == 1

    def test_stray_defuse_insert_cannot_mint_a_kitten(self):
        s = GameEngine.create_initial_state(num_players=2, seed=5, base_game_only=True)
        assert s.phase == GamePhase.PLAY_CARDS
        before = _ek_conservation_count(s)
        s2 = GameEngine.step(
            s, Action(ActionType.DEFUSE_INSERT, player=0, position=0), random.Random(0)
        )
        assert _ek_conservation_count(s2) == before == 1


class TestFiveDifferentGating:
    def test_five_different_not_legal_in_base_mode(self):
        s = GameEngine.create_initial_state(num_players=2, seed=9, base_game_only=True)
        s.current_player = 0
        s.players[0].hand = [
            CardType.ATTACK, CardType.SKIP, CardType.FAVOR,
            CardType.SHUFFLE, CardType.NOPE, CardType.DEFUSE,
        ]
        s.discard = [CardType.SKIP]
        legal = GameEngine.get_legal_actions(s)
        assert not any(a.action_type == ActionType.PLAY_FIVE_DIFFERENT for a in legal)


class TestKittenConservationFuzz:
    """500 random 2-player base games: the kitten must always be accounted
    for, never sit in a hand, and every game must end decisively (the
    Garbage Collection laundering bug made ~16% of games unwinnable)."""

    @pytest.mark.parametrize("seed_block", [0, 100, 200, 300, 400])
    def test_random_games_conserve_kitten_and_terminate(self, seed_block):
        for seed in range(seed_block, seed_block + 100):
            rng = random.Random(seed)
            s = GameEngine.create_initial_state(
                num_players=2, max_turns=300, seed=seed, base_game_only=True
            )
            steps = 0
            while not s.is_game_over and steps < 3000:
                legal = GameEngine.get_legal_actions(s)
                assert legal, f"seed {seed}: deadlock (no legal actions)"
                s = GameEngine.step(s, rng.choice(legal), rng)
                steps += 1
                assert _ek_conservation_count(s) == 1, (
                    f"seed {seed} step {steps}: kitten not conserved"
                )
                assert not _ek_in_any_hand(s), (
                    f"seed {seed} step {steps}: kitten laundered into a hand"
                )
            assert s.is_game_over, f"seed {seed}: game did not terminate"
            assert s.winner is not None, (
                f"seed {seed}: 300-turn timeout draw (should be impossible in base mode)"
            )

    def test_expansion_mode_gc_never_deals_kitten_to_hand(self):
        """The corrected Garbage Collection must keep kittens out of hands
        even in expansion mode."""
        for seed in range(100):
            rng = random.Random(seed)
            s = GameEngine.create_initial_state(
                num_players=2, max_turns=300, seed=seed, base_game_only=False
            )
            steps = 0
            while not s.is_game_over and steps < 3000:
                legal = GameEngine.get_legal_actions(s)
                if not legal:
                    break
                s = GameEngine.step(s, rng.choice(legal), rng)
                steps += 1
                assert not _ek_in_any_hand(s), (
                    f"seed {seed} step {steps}: kitten in hand (expansion mode)"
                )


class TestFavorEmptyHandDeadlock:
    """Regression test for the Favor-on-empty-hand deadlock.

    Found by mining 1.25M Phase-1 training games: all 77 draws were this one
    bug. A Favor resolves (even number of NOPEs in the window), but the target
    spent its last card on one of those NOPEs. The engine then moved to
    FAVOR_GIVE with an empty hand, which yields no legal actions, so the
    all-zero mask fell back to action 0 (DRAW). The phase guard rejected that
    as out-of-phase and returned the state unchanged, forever. Critically
    turn_number never advanced, so the max_turns truncation could not fire
    either and the game only ended at the external step cap.
    """

    def test_favor_fizzles_when_target_hand_is_empty(self):
        s = GameEngine.create_initial_state(
            num_players=3, seed=11, base_game_only=True
        )
        s.current_player = 0
        s.players[0].hand = [CardType.FAVOR, CardType.DEFUSE]
        s.players[1].hand = [CardType.NOPE]       # will spend its last card
        s.players[2].hand = [CardType.NOPE]

        rng = random.Random(0)
        s = GameEngine.step(
            s, Action(ActionType.PLAY_FAVOR, player=0, target_player=1), rng
        )
        assert s.phase == GamePhase.NOPE_WINDOW
        # Target nopes with its ONLY card, then P2 nopes the nope: even count,
        # so the Favor resolves and the target is asked to give a card it no
        # longer has.
        s = GameEngine.step(s, Action(ActionType.PLAY_NOPE, player=1), rng)
        s = GameEngine.step(s, Action(ActionType.PLAY_NOPE, player=2), rng)
        while s.phase == GamePhase.NOPE_WINDOW:
            s = GameEngine.step(
                s, Action(ActionType.PASS_NOPE, player=s.current_player), rng
            )

        assert not s.players[1].hand, "setup invalid: target still holds cards"
        assert s.phase != GamePhase.FAVOR_GIVE, (
            "engine entered FAVOR_GIVE with an empty-handed target"
        )
        assert GameEngine.get_legal_actions(s), "deadlocked: no legal actions"

    def test_no_deadlock_state_survives_stepping(self):
        """The old bug froze turn_number, defeating max_turns. Verify that
        from the same setup the game still progresses."""
        s = GameEngine.create_initial_state(
            num_players=3, seed=11, base_game_only=True
        )
        s.current_player = 0
        s.players[0].hand = [CardType.FAVOR, CardType.DEFUSE]
        s.players[1].hand = [CardType.NOPE]
        s.players[2].hand = [CardType.NOPE]

        rng = random.Random(1)
        s = GameEngine.step(
            s, Action(ActionType.PLAY_FAVOR, player=0, target_player=1), rng
        )
        s = GameEngine.step(s, Action(ActionType.PLAY_NOPE, player=1), rng)
        s = GameEngine.step(s, Action(ActionType.PLAY_NOPE, player=2), rng)

        start_turn = s.turn_number
        for _ in range(300):
            if s.is_game_over:
                break
            legal = GameEngine.get_legal_actions(s)
            assert legal, f"no legal actions in phase {s.phase}"
            s = GameEngine.step(s, rng.choice(legal), rng)
        assert s.is_game_over or s.turn_number > start_turn, (
            "turn_number never advanced: the deadlock signature"
        )


class TestNopeChainHeadsUp:
    """Nope chains must be unbounded, and the source must be able to Yup.

    _advance_nope_window used to exclude the original card player from EVERY
    round of the window, not just the first. In a 2-player game that capped
    every chain at depth 1: the first NOPE always won and the "Yup" (a Nope
    played on a Nope) did not exist, even though it is explicitly in the
    rules and heads-up the source is the ONLY player who can supply it.
    """

    @staticmethod
    def _duel(p0_hand, p1_hand, seed=1):
        s = GameEngine.create_initial_state(
            num_players=2, seed=seed, base_game_only=True
        )
        s.players[0].hand = list(p0_hand)
        s.players[1].hand = list(p1_hand)
        s.phase, s.current_player, s.pending_action = GamePhase.PLAY_CARDS, 0, None
        return s

    def test_source_is_offered_the_yup(self):
        s = self._duel([CardType.FAVOR, CardType.NOPE],
                       [CardType.NOPE, CardType.SKIP])
        rng = random.Random(0)
        s = GameEngine.step(
            s, Action(ActionType.PLAY_FAVOR, player=0, target_player=1), rng
        )
        s = GameEngine.step(s, Action(ActionType.PLAY_NOPE, player=1), rng)
        assert s.phase == GamePhase.NOPE_WINDOW, "window closed after one nope"
        assert s.current_player == 0, "the noped player was never offered the Yup"
        assert any(
            a.action_type == ActionType.PLAY_NOPE
            for a in GameEngine.get_legal_actions(s)
        )

    def test_chain_runs_past_depth_three(self):
        """nope_max_depth used to be 3, truncating legal chains. The real
        bound is the Nope supply: the two sides alternate, so the chain ends
        when the side due to respond has none left.

        P0 holds 3 Nopes and P1 holds 2, so the order is P1, P0, P1, P0 and
        then P1 is out. Four nopes, which is even, so the Favor goes through
        and P0 is left still holding a spare Nope.
        """
        s = self._duel([CardType.FAVOR] + [CardType.NOPE] * 3,
                       [CardType.NOPE] * 2 + [CardType.SKIP])
        rng = random.Random(0)
        s = GameEngine.step(
            s, Action(ActionType.PLAY_FAVOR, player=0, target_player=1), rng
        )
        nopes = 0
        while s.phase == GamePhase.NOPE_WINDOW:
            p = s.current_player
            legal = {a.action_type for a in GameEngine.get_legal_actions(s)}
            if ActionType.PLAY_NOPE in legal:
                s = GameEngine.step(s, Action(ActionType.PLAY_NOPE, player=p), rng)
                nopes += 1
            else:
                s = GameEngine.step(s, Action(ActionType.PASS_NOPE, player=p), rng)
        assert nopes == 4, f"chain truncated at {nopes} nopes (old cap was 3)"
        # 4 nopes is even, so the Favor resolves and P1 owes a card.
        assert s.phase == GamePhase.FAVOR_GIVE
        assert s.current_player == 1
        assert s.players[0].hand == [CardType.NOPE], "spare Nope was consumed"
        assert s.discard.count(CardType.NOPE) == 4

    def test_even_chain_resolves_the_action(self):
        s = self._duel([CardType.FAVOR, CardType.NOPE], [CardType.NOPE, CardType.SKIP])
        rng = random.Random(0)
        s = GameEngine.step(
            s, Action(ActionType.PLAY_FAVOR, player=0, target_player=1), rng
        )
        s = GameEngine.step(s, Action(ActionType.PLAY_NOPE, player=1), rng)
        s = GameEngine.step(s, Action(ActionType.PLAY_NOPE, player=0), rng)
        # Two nopes cancel out, so the Favor goes through.
        assert s.phase == GamePhase.FAVOR_GIVE
        assert s.current_player == 1

    def test_favor_fizzles_when_double_nope_empties_target_heads_up(self):
        """Favor -> Nope -> Nope -> the target has nothing left to give.

        Before the nope-chain fix this was UNREACHABLE at 2 players (chains
        capped at depth 1, so the parity was always odd and the Favor was
        always cancelled). Allowing the Yup makes it reachable heads-up, so
        the empty-hand fizzle guard has to hold here too.
        """
        s = self._duel([CardType.FAVOR, CardType.NOPE], [CardType.NOPE])
        rng = random.Random(0)
        s = GameEngine.step(
            s, Action(ActionType.PLAY_FAVOR, player=0, target_player=1), rng
        )
        s = GameEngine.step(s, Action(ActionType.PLAY_NOPE, player=1), rng)
        s = GameEngine.step(s, Action(ActionType.PLAY_NOPE, player=0), rng)

        assert not s.players[1].hand, "setup invalid: target still holds cards"
        assert s.phase == GamePhase.PLAY_CARDS, (
            f"entered {s.phase} against an empty-handed target"
        )
        assert s.current_player == 0, "play did not return to the Favor's source"
        assert GameEngine.get_legal_actions(s), "deadlocked: no legal actions"

        start_turn = s.turn_number
        for _ in range(300):
            if s.is_game_over:
                break
            legal = GameEngine.get_legal_actions(s)
            assert legal, f"no legal actions in phase {s.phase}"
            s = GameEngine.step(s, rng.choice(legal), rng)
        assert s.is_game_over or s.turn_number > start_turn


class TestCatTripleIsABlindGuess:
    """Three of a Kind: "you get to name the card you want from the other
    player. If they have it, you get to take it. If not, you get nothing."

    The decoder used to fill requested_card with the target's hand[0], so the
    steal read the opponent's private hand and could never miss, and the agent
    never made the naming decision at all.
    """

    @staticmethod
    def _state(p0_hand, p1_hand):
        s = GameEngine.create_initial_state(
            num_players=2, seed=1, base_game_only=True
        )
        s.players[0].hand = list(p0_hand)
        s.players[1].hand = list(p1_hand)
        s.phase, s.current_player, s.pending_action = GamePhase.PLAY_CARDS, 0, None
        return s

    def test_naming_options_do_not_depend_on_the_target_hand(self):
        from src.environment.cards import requestable_card_types

        expected = set(requestable_card_types(True))
        for opp_hand in ([CardType.DEFUSE], [CardType.SKIP, CardType.NOPE]):
            s = self._state([CardType.TACO_CAT] * 3, opp_hand)
            s = GameEngine.step(
                s,
                Action(ActionType.PLAY_CAT_TRIPLE, player=0, target_player=1,
                       cat_cards=[CardType.TACO_CAT] * 3),
            )
            assert s.phase == GamePhase.CAT_TRIPLE_NAME
            assert s.current_player == 0
            offered = {
                a.requested_card for a in GameEngine.get_legal_actions(s)
            }
            assert offered == expected, "naming options leak the opponent's hand"

    def test_named_card_they_hold_is_stolen(self):
        rng = random.Random(0)
        s = self._state([CardType.TACO_CAT] * 3, [CardType.DEFUSE, CardType.SKIP])
        s = GameEngine.step(
            s,
            Action(ActionType.PLAY_CAT_TRIPLE, player=0, target_player=1,
                   cat_cards=[CardType.TACO_CAT] * 3), rng,
        )
        s = GameEngine.step(
            s,
            Action(ActionType.CAT_TRIPLE_NAME, player=0,
                   requested_card=CardType.DEFUSE), rng,
        )
        while s.phase == GamePhase.NOPE_WINDOW:
            s = GameEngine.step(
                s, Action(ActionType.PASS_NOPE, player=s.current_player), rng
            )
        assert s.players[0].hand == [CardType.DEFUSE]
        assert s.players[1].hand == [CardType.SKIP]

    def test_named_card_they_lack_yields_nothing(self):
        rng = random.Random(0)
        s = self._state([CardType.TACO_CAT] * 3, [CardType.DEFUSE, CardType.SKIP])
        s = GameEngine.step(
            s,
            Action(ActionType.PLAY_CAT_TRIPLE, player=0, target_player=1,
                   cat_cards=[CardType.TACO_CAT] * 3), rng,
        )
        s = GameEngine.step(
            s,
            Action(ActionType.CAT_TRIPLE_NAME, player=0,
                   requested_card=CardType.ATTACK), rng,
        )
        while s.phase == GamePhase.NOPE_WINDOW:
            s = GameEngine.step(
                s, Action(ActionType.PASS_NOPE, player=s.current_player), rng
            )
        assert s.players[0].hand == [], "a miss still stole something"
        assert s.players[1].hand == [CardType.DEFUSE, CardType.SKIP]
        # The three cats are spent either way, and the turn carries on.
        assert s.discard.count(CardType.TACO_CAT) == 3
        assert s.phase == GamePhase.PLAY_CARDS
        assert s.current_player == 0

    def test_combo_is_still_nope_eligible_and_cats_are_lost(self):
        rng = random.Random(0)
        s = self._state([CardType.TACO_CAT] * 3, [CardType.NOPE, CardType.DEFUSE])
        s = GameEngine.step(
            s,
            Action(ActionType.PLAY_CAT_TRIPLE, player=0, target_player=1,
                   cat_cards=[CardType.TACO_CAT] * 3), rng,
        )
        s = GameEngine.step(
            s,
            Action(ActionType.CAT_TRIPLE_NAME, player=0,
                   requested_card=CardType.DEFUSE), rng,
        )
        assert s.phase == GamePhase.NOPE_WINDOW
        s = GameEngine.step(s, Action(ActionType.PLAY_NOPE, player=1), rng)
        while s.phase == GamePhase.NOPE_WINDOW:
            s = GameEngine.step(
                s, Action(ActionType.PASS_NOPE, player=s.current_player), rng
            )
        assert s.players[0].hand == [], "noped combo still stole a card"
        assert s.players[1].hand == [CardType.DEFUSE]
        assert s.discard.count(CardType.TACO_CAT) == 3, "noped cards must be lost"

    def test_naming_action_is_rejected_outside_its_phase(self):
        s = self._state([CardType.TACO_CAT] * 3, [CardType.DEFUSE])
        before = s.copy()
        after = GameEngine.step(
            s,
            Action(ActionType.CAT_TRIPLE_NAME, player=0,
                   requested_card=CardType.DEFUSE),
        )
        assert after.phase == before.phase
        assert after.players[0].hand == before.players[0].hand
        assert after.players[1].hand == before.players[1].hand


class TestCardTransfersAgainstAnEmptyHand:
    """Every path that moves cards off a player must survive that player
    having nothing left.

    Two ways a target can be empty when a steal resolves: it was empty when
    the card was played (the legal-action generator refuses the play), or it
    emptied DURING the nope window by spending its last card noping and then
    getting counter-noped. The second is the one that bites.
    """

    @staticmethod
    def _duel(p0_hand, p1_hand):
        s = GameEngine.create_initial_state(
            num_players=2, seed=1, base_game_only=True
        )
        s.players[0].hand = list(p0_hand)
        s.players[1].hand = list(p1_hand)
        s.phase, s.current_player, s.pending_action = GamePhase.PLAY_CARDS, 0, None
        return s

    def test_no_steal_is_offered_against_an_empty_hand(self):
        s = self._duel(
            [CardType.FAVOR] + [CardType.TACO_CAT] * 3, []
        )
        offered = {a.action_type for a in GameEngine.get_legal_actions(s)}
        assert not (offered & {
            ActionType.PLAY_FAVOR,
            ActionType.PLAY_CAT_PAIR,
            ActionType.PLAY_CAT_TRIPLE,
        }), "a steal was offered at a player with no cards"
        assert offered == {ActionType.DRAW}

    @pytest.mark.parametrize("kind", ["favor", "pair", "triple"])
    def test_steal_fizzles_when_the_target_empties_mid_chain(self, kind):
        extra = {
            "favor": [CardType.FAVOR],
            "pair": [CardType.TACO_CAT] * 2,
            "triple": [CardType.TACO_CAT] * 3,
        }[kind]
        s = self._duel(extra + [CardType.NOPE], [CardType.NOPE])
        rng = random.Random(0)

        if kind == "favor":
            play = Action(ActionType.PLAY_FAVOR, player=0, target_player=1)
        elif kind == "pair":
            play = Action(ActionType.PLAY_CAT_PAIR, player=0, target_player=1,
                          cat_cards=[CardType.TACO_CAT] * 2)
        else:
            play = Action(ActionType.PLAY_CAT_TRIPLE, player=0, target_player=1,
                          cat_cards=[CardType.TACO_CAT] * 3)
        s = GameEngine.step(s, play, rng)
        if s.phase == GamePhase.CAT_TRIPLE_NAME:
            s = GameEngine.step(
                s,
                Action(ActionType.CAT_TRIPLE_NAME, player=0,
                       requested_card=CardType.NOPE), rng,
            )
        # Target spends its last card noping, source counter-nopes: even
        # count, so the steal resolves against a hand that is now empty.
        s = GameEngine.step(s, Action(ActionType.PLAY_NOPE, player=1), rng)
        s = GameEngine.step(s, Action(ActionType.PLAY_NOPE, player=0), rng)

        assert not s.players[1].hand, "setup invalid: target still holds cards"
        assert s.phase == GamePhase.PLAY_CARDS, (
            f"{kind} left the game in {s.phase} against an empty-handed target"
        )
        assert s.current_player == 0, "play did not return to the source"
        assert not s.players[0].hand, f"{kind} stole a card out of an empty hand"
        assert GameEngine.get_legal_actions(s), "deadlocked: no legal actions"

    def test_eliminated_player_discards_their_whole_hand(self):
        """Official: 'Discard all of your cards, including the Exploding
        Kitten.' A dead player must not keep cards that other effects could
        still try to reach."""
        s = self._duel([CardType.SKIP, CardType.ATTACK], [CardType.DEFUSE])
        s.deck._cards = [CardType.EXPLODING_KITTEN] + s.deck._cards
        before = _ek_conservation_count(s)
        s = GameEngine.step(s, Action(ActionType.DRAW, player=0))
        assert not s.players[0].alive
        assert s.players[0].hand == [], "dead player kept their hand"
        assert CardType.SKIP in s.discard and CardType.ATTACK in s.discard
        assert _ek_conservation_count(s) == before

    def test_defuse_insert_always_has_a_slot_even_with_an_empty_deck(self):
        s = self._duel([CardType.DEFUSE], [CardType.SKIP])
        s.deck._cards = [CardType.EXPLODING_KITTEN]
        s = GameEngine.step(s, Action(ActionType.DRAW, player=0))
        assert s.phase == GamePhase.DEFUSE_INSERT
        assert GameEngine.get_legal_actions(s), "no insert position offered"

    def test_forced_draw_from_an_empty_deck_is_not_a_deadlock(self):
        s = self._duel([], [CardType.SKIP])
        s.deck._cards = []
        rng = random.Random(0)
        assert GameEngine.get_legal_actions(s)
        start_turn = s.turn_number
        for _ in range(50):
            if s.is_game_over:
                break
            legal = GameEngine.get_legal_actions(s)
            assert legal, f"no legal actions in phase {s.phase}"
            s = GameEngine.step(s, rng.choice(legal), rng)
        assert s.is_game_over or s.turn_number > start_turn


class TestWhatEndsPartOneOfATurn:
    """A turn is: play as many cards as you like, then draw.

    Part 1 is open-ended. Only ATTACK, SKIP and the draw itself close it
    (plus SUPER_SKIP and TARGETED_ATTACK outside the base game). Everything
    else must leave the player seated and able to play again.
    """

    @staticmethod
    def _duel(p0_hand, p1_hand, turns0=1):
        s = GameEngine.create_initial_state(
            num_players=2, seed=1, base_game_only=True
        )
        s.players[0].hand = list(p0_hand)
        s.players[1].hand = list(p1_hand)
        s.players[0].turns_remaining = turns0
        s.phase, s.current_player, s.pending_action = GamePhase.PLAY_CARDS, 0, None
        return s

    @staticmethod
    def _settle(s, rng):
        while s.phase == GamePhase.NOPE_WINDOW:
            s = GameEngine.step(
                s, Action(ActionType.PASS_NOPE, player=s.current_player), rng
            )
        return s

    @pytest.mark.parametrize("label,extra,build", [
        ("favor", [CardType.FAVOR],
         lambda: Action(ActionType.PLAY_FAVOR, player=0, target_player=1)),
        ("shuffle", [CardType.SHUFFLE],
         lambda: Action(ActionType.PLAY_SHUFFLE, player=0)),
        ("see_the_future", [CardType.SEE_THE_FUTURE],
         lambda: Action(ActionType.PLAY_SEE_THE_FUTURE, player=0)),
        ("cat_pair", [CardType.TACO_CAT] * 2,
         lambda: Action(ActionType.PLAY_CAT_PAIR, player=0, target_player=1,
                        cat_cards=[CardType.TACO_CAT] * 2)),
        ("cat_triple", [CardType.TACO_CAT] * 3,
         lambda: Action(ActionType.PLAY_CAT_TRIPLE, player=0, target_player=1,
                        cat_cards=[CardType.TACO_CAT] * 3)),
    ])
    def test_non_terminal_cards_keep_the_turn(self, label, extra, build):
        rng = random.Random(0)
        s = self._duel(extra + [CardType.DEFUSE], [CardType.DEFUSE, CardType.SKIP])
        s = self._settle(GameEngine.step(s, build(), rng), rng)
        if s.phase == GamePhase.CAT_TRIPLE_NAME:
            s = self._settle(GameEngine.step(
                s, Action(ActionType.CAT_TRIPLE_NAME, player=0,
                          requested_card=CardType.SKIP), rng), rng)
        if s.phase == GamePhase.FAVOR_GIVE:
            s = GameEngine.step(
                s, Action(ActionType.FAVOR_GIVE, player=1,
                          favor_card=s.players[1].hand[0]), rng)
        assert s.phase == GamePhase.PLAY_CARDS
        assert s.current_player == 0, f"{label} wrongly ended the turn"
        assert any(
            a.action_type == ActionType.DRAW
            for a in GameEngine.get_legal_actions(s)
        ), "the player can no longer choose to end their turn"

    @pytest.mark.parametrize("label,card,atype", [
        ("attack", CardType.ATTACK, ActionType.PLAY_ATTACK),
        ("skip", CardType.SKIP, ActionType.PLAY_SKIP),
    ])
    def test_terminal_cards_end_the_turn(self, label, card, atype):
        rng = random.Random(0)
        s = self._duel([card, CardType.SHUFFLE, CardType.DEFUSE], [CardType.DEFUSE])
        s = self._settle(GameEngine.step(s, Action(atype, player=0), rng), rng)
        assert s.current_player == 1, f"{label} did not end the turn"

    @pytest.mark.parametrize("label,card,atype", [
        ("attack", CardType.ATTACK, ActionType.PLAY_ATTACK),
        ("skip", CardType.SKIP, ActionType.PLAY_SKIP),
    ])
    def test_a_noped_turn_ender_does_not_end_the_turn(self, label, card, atype):
        """The card is spent but the action never happened, so the player is
        still seated and still owes a draw."""
        rng = random.Random(0)
        s = self._duel([card, CardType.SHUFFLE, CardType.DEFUSE],
                       [CardType.NOPE, CardType.DEFUSE])
        s = GameEngine.step(s, Action(atype, player=0), rng)
        s = GameEngine.step(s, Action(ActionType.PLAY_NOPE, player=1), rng)
        s = self._settle(s, rng)
        assert s.phase == GamePhase.PLAY_CARDS
        assert s.current_player == 0, f"noped {label} still ended the turn"
        assert card not in s.players[0].hand, "noped card was not spent"

    def test_two_skips_are_needed_to_escape_a_two_turn_attack(self):
        """Official: 'If you play a Skip Card as a defense to an Attack Card,
        it only ends 1 of the 2 turns. 2 Skip Cards would end both.'"""
        rng = random.Random(0)
        s = self._duel([CardType.SKIP, CardType.SKIP, CardType.DEFUSE],
                       [CardType.DEFUSE], turns0=2)
        s = self._settle(GameEngine.step(s, Action(ActionType.PLAY_SKIP, player=0), rng), rng)
        assert s.current_player == 0, "one Skip wrongly ended both attacked turns"
        assert s.players[0].turns_remaining == 1
        assert s.phase == GamePhase.PLAY_CARDS
        s = self._settle(GameEngine.step(s, Action(ActionType.PLAY_SKIP, player=0), rng), rng)
        assert s.current_player == 1, "two Skips did not clear both turns"

    def test_attack_while_attacked_ends_every_remaining_turn(self):
        rng = random.Random(0)
        s = self._duel([CardType.ATTACK, CardType.SHUFFLE, CardType.DEFUSE],
                       [CardType.DEFUSE], turns0=4)
        s = self._settle(GameEngine.step(s, Action(ActionType.PLAY_ATTACK, player=0), rng), rng)
        assert s.current_player == 1
        assert s.players[0].turns_remaining == 0, "attacker kept a turn"
        assert s.players[1].turns_remaining == 6, "remaining turns + 2 not passed on"


class TestSeatGuard:
    """Every phase hands the decision to exactly one seat. An action
    submitted for anyone else must be a no-op.

    The phase guard used to check only the PHASE, so a bystander could burn
    a Nope out of turn and flip a chain's parity. Masked agents always act
    for current_player, so this only reached scripted/human/replayed input.
    """

    def _window(self):
        s = GameEngine.create_initial_state(
            num_players=2, seed=4, base_game_only=True
        )
        s.players[0].hand = [CardType.ATTACK, CardType.NOPE]
        s.players[1].hand = [CardType.NOPE]
        s.phase, s.current_player, s.pending_action = GamePhase.PLAY_CARDS, 0, None
        return GameEngine.step(s, Action(ActionType.PLAY_ATTACK, player=0))

    def test_out_of_seat_nope_is_a_noop(self):
        s = self._window()
        assert s.phase == GamePhase.NOPE_WINDOW and s.current_player == 1
        # P0 played the card, so P0 is NOT the polled seat at depth 0.
        after = GameEngine.step(s, Action(ActionType.PLAY_NOPE, player=0))
        assert CardType.NOPE in after.players[0].hand, "out-of-seat Nope was spent"
        assert after.phase == s.phase
        assert after.current_player == s.current_player
        assert after.pending_action.nope_chain_depth == 0

    def test_out_of_seat_play_is_a_noop(self):
        s = GameEngine.create_initial_state(
            num_players=2, seed=4, base_game_only=True
        )
        s.players[0].hand = [CardType.DEFUSE]
        s.players[1].hand = [CardType.SKIP]
        s.phase, s.current_player, s.pending_action = GamePhase.PLAY_CARDS, 0, None
        after = GameEngine.step(s, Action(ActionType.PLAY_SKIP, player=1))
        assert CardType.SKIP in after.players[1].hand, "P1 acted on P0's turn"
        assert after.current_player == 0

    def test_the_polled_seat_still_works(self):
        s = self._window()
        after = GameEngine.step(s, Action(ActionType.PLAY_NOPE, player=1))
        assert CardType.NOPE not in after.players[1].hand
        assert after.current_player == 0, "P0 should now be offered the Yup"


class TestNamedCardMapping:
    """The cat triple's named card is encoded as REQUESTED_CARD_START +
    card.value. An off-by-one there would silently steal the wrong card,
    with no crash and no invariant violation, so pin every mapping.

    Each of the five cat types is a SEPARATE choice: naming Beard Cat must
    not fetch a Taco Cat.
    """

    @staticmethod
    def _nameable():
        from src.environment.cards import requestable_card_types
        return requestable_card_types(True)

    def test_every_name_round_trips_through_the_encoder(self):
        from src.environment import action_space as A
        enc = A.ActionEncoder()
        s = GameEngine.create_initial_state(num_players=2, seed=1,
                                            base_game_only=True)
        for ct in self._nameable():
            idx = enc.encode(
                Action(ActionType.CAT_TRIPLE_NAME, player=0, requested_card=ct), s)
            assert idx == A.REQUESTED_CARD_START + ct.value
            back = enc.decode(idx, s)
            assert back.action_type == ActionType.CAT_TRIPLE_NAME
            assert back.requested_card == ct, (
                f"index {idx} decodes to {back.requested_card}, expected {ct}")

    def test_naming_fetches_exactly_that_card(self):
        """Target holds one of EVERY nameable type, so a mis-mapped index
        would fetch a real but wrong card instead of failing loudly."""
        from src.environment import action_space as A
        enc = A.ActionEncoder()
        nameable = self._nameable()
        for named in nameable:
            s = GameEngine.create_initial_state(num_players=2, seed=4,
                                                base_game_only=True)
            s.deck._cards = [c for c in s.deck.cards
                             if c != CardType.EXPLODING_KITTEN]
            s.players[0].hand = [CardType.TACO_CAT] * 3
            s.players[1].hand = list(nameable)
            s.phase, s.current_player, s.pending_action = (
                GamePhase.PLAY_CARDS, 0, None)
            rng = random.Random(3)
            s = GameEngine.step(
                s, Action(ActionType.PLAY_CAT_TRIPLE, player=0, target_player=1,
                          cat_cards=[CardType.TACO_CAT] * 3), rng)
            assert s.phase == GamePhase.CAT_TRIPLE_NAME
            idx = A.REQUESTED_CARD_START + named.value
            assert enc.get_action_mask(s)[idx], f"{named.name} was not offered"
            # go through the mask/decoder, not a hand-built Action
            s = GameEngine.step(s, enc.decode(idx, s), rng)
            while s.phase == GamePhase.NOPE_WINDOW:
                s = GameEngine.step(
                    s, Action(ActionType.PASS_NOPE, player=s.current_player), rng)
            assert s.players[0].hand == [named], (
                f"named {named.name} but received "
                f"{[c.name for c in s.players[0].hand]}")
            lost = [c for c in nameable
                    if s.players[1].hand.count(c) < list(nameable).count(c)]
            assert lost == [named], (
                f"named {named.name} but the target lost "
                f"{[c.name for c in lost]}")

    def test_the_five_cat_types_are_distinct_choices(self):
        cats = [CardType.TACO_CAT, CardType.RAINBOW_RALPHING_CAT,
                CardType.BEARD_CAT, CardType.CATTERMELON,
                CardType.HAIRY_POTATO_CAT]
        from src.environment import action_space as A
        idxs = {A.REQUESTED_CARD_START + c.value for c in cats}
        assert len(idxs) == 5, "cat types collapse to the same naming action"
        assert all(c in self._nameable() for c in cats)
