"""Tests for the game engine."""
import random
from collections import Counter

import pytest

from src.environment.cards import CardType, Deck
from src.environment.game_engine import Action, ActionType, GameEngine
from src.environment.game_state import GamePhase, GameState, PlayerState


def make_simple_state(
    num_players: int = 4,
    hands: list[list[CardType]] | None = None,
    deck_cards: list[CardType] | None = None,
    current_player: int = 0,
    phase: GamePhase = GamePhase.PLAY_CARDS,
) -> GameState:
    """Create a simple game state for testing."""
    if hands is None:
        hands = [[CardType.DEFUSE, CardType.SKIP] for _ in range(num_players)]
    if deck_cards is None:
        deck_cards = [CardType.SKIP] * 20

    players = [
        PlayerState(hand=list(h), alive=True, turns_remaining=1)
        for h in hands
    ]
    return GameState(
        players=players,
        deck=Deck(deck_cards),
        discard=[],
        current_player=current_player,
        phase=phase,
        num_players=num_players,
        nope_max_depth=3,
    )


class TestCreateInitialState:
    def test_creates_valid_state(self):
        state = GameEngine.create_initial_state(num_players=4, seed=42)
        assert len(state.players) == 4
        assert all(p.alive for p in state.players)
        assert state.phase == GamePhase.PLAY_CARDS
        assert state.current_player == 0

    def test_all_players_have_defuse(self):
        state = GameEngine.create_initial_state(num_players=4, seed=42)
        for p in state.players:
            assert CardType.DEFUSE in p.hand

    def test_hand_size(self):
        state = GameEngine.create_initial_state(num_players=4, seed=42)
        for p in state.players:
            assert len(p.hand) == 8


class TestGetLegalActions:
    def test_play_cards_phase_has_draw(self):
        state = make_simple_state()
        actions = GameEngine.get_legal_actions(state)
        draw_actions = [a for a in actions if a.action_type == ActionType.DRAW]
        assert len(draw_actions) == 1

    def test_skip_is_available(self):
        state = make_simple_state()
        actions = GameEngine.get_legal_actions(state)
        skip_actions = [a for a in actions if a.action_type == ActionType.PLAY_SKIP]
        assert len(skip_actions) == 1

    def test_no_actions_when_game_over(self):
        state = make_simple_state()
        state.phase = GamePhase.GAME_OVER
        assert GameEngine.get_legal_actions(state) == []

    def test_nope_window_actions(self):
        state = make_simple_state(
            hands=[[CardType.NOPE], [CardType.SKIP], [CardType.NOPE], [CardType.SKIP]],
        )
        state.phase = GamePhase.NOPE_WINDOW
        state.current_player = 2
        actions = GameEngine.get_legal_actions(state)
        types = {a.action_type for a in actions}
        assert ActionType.PLAY_NOPE in types
        assert ActionType.PASS_NOPE in types

    def test_defuse_insert_actions(self):
        deck_cards = [CardType.SKIP] * 5
        state = make_simple_state(deck_cards=deck_cards)
        state.phase = GamePhase.DEFUSE_INSERT
        actions = GameEngine.get_legal_actions(state)
        assert len(actions) == 6  # 0 through 5 positions

    def test_favor_give_actions(self):
        state = make_simple_state(
            hands=[[CardType.ATTACK, CardType.SKIP], [CardType.DEFUSE, CardType.NOPE], [CardType.SKIP], [CardType.SKIP]],
        )
        state.phase = GamePhase.FAVOR_GIVE
        state.current_player = 1
        from src.environment.game_state import PendingAction
        state.pending_action = PendingAction(
            action_type="play_favor",
            source_player=0,
            target_player=1,
        )
        actions = GameEngine.get_legal_actions(state)
        assert len(actions) == 2  # DEFUSE or NOPE
        assert all(a.action_type == ActionType.FAVOR_GIVE for a in actions)

    def test_cat_pair_actions(self):
        state = make_simple_state(
            hands=[
                [CardType.TACO_CAT, CardType.TACO_CAT],
                [CardType.SKIP],
                [CardType.SKIP],
                [CardType.SKIP],
            ],
        )
        actions = GameEngine.get_legal_actions(state)
        pair_actions = [a for a in actions if a.action_type == ActionType.PLAY_CAT_PAIR]
        # 3 opponents with cards
        assert len(pair_actions) == 3


class TestDrawMechanics:
    def test_draw_normal_card(self):
        state = make_simple_state(deck_cards=[CardType.SHUFFLE, CardType.SKIP])
        state = GameEngine.step(state, Action(ActionType.DRAW, player=0))
        assert CardType.SHUFFLE in state.players[0].hand
        assert state.current_player != 0 or state.players[0].turns_remaining > 0

    def test_draw_exploding_kitten_with_defuse(self):
        state = make_simple_state(
            hands=[[CardType.DEFUSE], [CardType.SKIP], [CardType.SKIP], [CardType.SKIP]],
            deck_cards=[CardType.EXPLODING_KITTEN, CardType.SKIP],
        )
        state = GameEngine.step(state, Action(ActionType.DRAW, player=0))
        assert state.phase == GamePhase.DEFUSE_INSERT
        assert state.players[0].alive is True

    def test_draw_exploding_kitten_without_defuse(self):
        state = make_simple_state(
            hands=[[CardType.SKIP], [CardType.SKIP], [CardType.SKIP], [CardType.SKIP]],
            deck_cards=[CardType.EXPLODING_KITTEN, CardType.SKIP],
        )
        state = GameEngine.step(state, Action(ActionType.DRAW, player=0))
        assert state.players[0].alive is False
        assert state.players[0].hand == []

    def test_elimination_advances_game(self):
        state = make_simple_state(
            hands=[[CardType.SKIP], [CardType.SKIP], [CardType.SKIP], [CardType.SKIP]],
            deck_cards=[CardType.EXPLODING_KITTEN, CardType.SKIP],
        )
        state = GameEngine.step(state, Action(ActionType.DRAW, player=0))
        assert not state.players[0].alive
        # Should advance to next player
        assert state.current_player != 0 or state.is_game_over


class TestDefuseInsert:
    def test_insert_at_top(self):
        state = make_simple_state(
            hands=[[CardType.DEFUSE], [CardType.SKIP], [CardType.SKIP], [CardType.SKIP]],
            deck_cards=[CardType.EXPLODING_KITTEN, CardType.SKIP, CardType.SKIP],
        )
        # Draw EK
        state = GameEngine.step(state, Action(ActionType.DRAW, player=0))
        assert state.phase == GamePhase.DEFUSE_INSERT
        # Insert at top
        state = GameEngine.step(state, Action(ActionType.DEFUSE_INSERT, player=0, position=0))
        assert state.deck.cards[0] == CardType.EXPLODING_KITTEN
        assert state.phase != GamePhase.DEFUSE_INSERT

    def test_insert_at_bottom(self):
        state = make_simple_state(
            hands=[[CardType.DEFUSE], [CardType.SKIP], [CardType.SKIP], [CardType.SKIP]],
            deck_cards=[CardType.EXPLODING_KITTEN, CardType.SKIP, CardType.SKIP],
        )
        state = GameEngine.step(state, Action(ActionType.DRAW, player=0))
        deck_size = state.deck.size
        state = GameEngine.step(state, Action(ActionType.DEFUSE_INSERT, player=0, position=deck_size))
        assert state.deck.cards[-1] == CardType.EXPLODING_KITTEN


class TestAttack:
    def test_attack_stacks_turns(self):
        # No nope cards in anyone's hand -> immediate resolution
        state = make_simple_state(
            hands=[[CardType.ATTACK], [CardType.SKIP], [CardType.SKIP], [CardType.SKIP]],
        )
        initial_turns = state.players[1].turns_remaining
        state = GameEngine.step(state, Action(ActionType.PLAY_ATTACK, player=0))
        # Next player gets current_turns + 1 more
        assert state.players[1].turns_remaining >= 2

    def test_attack_skips_attacker_draw(self):
        state = make_simple_state(
            hands=[[CardType.ATTACK], [CardType.SKIP], [CardType.SKIP], [CardType.SKIP]],
        )
        original_deck_size = state.deck.size
        state = GameEngine.step(state, Action(ActionType.PLAY_ATTACK, player=0))
        # Attacker didn't draw (deck size unchanged except discard)
        assert state.deck.size == original_deck_size

    def test_attack_chain(self):
        # Player 0 attacks, player 1 attacks back
        state = make_simple_state(
            hands=[[CardType.ATTACK], [CardType.ATTACK], [CardType.SKIP], [CardType.SKIP]],
        )
        state = GameEngine.step(state, Action(ActionType.PLAY_ATTACK, player=0))
        # Player 1 should now have turns
        assert state.current_player == 1
        state = GameEngine.step(state, Action(ActionType.PLAY_ATTACK, player=1))
        # Player 2 should get stacked turns
        assert state.players[2].turns_remaining >= 2


class TestSkip:
    def test_skip_with_single_turn(self):
        state = make_simple_state(
            hands=[[CardType.SKIP], [CardType.SKIP], [CardType.SKIP], [CardType.SKIP]],
        )
        state = GameEngine.step(state, Action(ActionType.PLAY_SKIP, player=0))
        assert state.current_player == 1

    def test_skip_with_multiple_turns(self):
        state = make_simple_state(
            hands=[[CardType.SKIP], [CardType.SKIP], [CardType.SKIP], [CardType.SKIP]],
        )
        state.players[0].turns_remaining = 3
        state = GameEngine.step(state, Action(ActionType.PLAY_SKIP, player=0))
        # Should still be player 0's turn with fewer remaining
        assert state.players[0].turns_remaining == 2


class TestNope:
    def test_nope_cancels_action(self):
        state = make_simple_state(
            hands=[
                [CardType.SHUFFLE],
                [CardType.NOPE],
                [CardType.SKIP],
                [CardType.SKIP],
            ],
        )
        # Player 0 plays shuffle
        state = GameEngine.step(state, Action(ActionType.PLAY_SHUFFLE, player=0), rng=random.Random(1))
        # Should be in nope window
        assert state.phase == GamePhase.NOPE_WINDOW
        assert state.current_player == 1  # Player with NOPE

        # Player 1 nopes
        state = GameEngine.step(state, Action(ActionType.PLAY_NOPE, player=1))
        # Nope window should check remaining players or resolve
        # Eventually resolves with action cancelled
        if state.phase == GamePhase.NOPE_WINDOW:
            # Remaining players pass
            while state.phase == GamePhase.NOPE_WINDOW:
                state = GameEngine.step(state, Action(ActionType.PASS_NOPE, player=state.current_player))
        # Action was noped - player 0 still playing
        assert state.current_player == 0
        assert state.phase == GamePhase.PLAY_CARDS

    def test_nope_on_nope_restores_action(self):
        state = make_simple_state(
            hands=[
                [CardType.SHUFFLE],
                [CardType.NOPE],
                [CardType.NOPE],
                [CardType.SKIP],
            ],
        )
        # Player 0 plays shuffle
        state = GameEngine.step(state, Action(ActionType.PLAY_SHUFFLE, player=0), rng=random.Random(1))
        assert state.phase == GamePhase.NOPE_WINDOW

        # Player 1 nopes
        state = GameEngine.step(state, Action(ActionType.PLAY_NOPE, player=1))

        # Player 2 nopes the nope (if in nope window still)
        if state.phase == GamePhase.NOPE_WINDOW:
            state = GameEngine.step(state, Action(ActionType.PLAY_NOPE, player=2))

        # Resolve remaining passes
        while state.phase == GamePhase.NOPE_WINDOW:
            state = GameEngine.step(state, Action(ActionType.PASS_NOPE, player=state.current_player))

        # Double nope = action goes through, so shuffle happened
        assert state.phase == GamePhase.PLAY_CARDS

    def test_pass_nope_allows_action(self):
        state = make_simple_state(
            hands=[
                [CardType.SKIP],
                [CardType.NOPE],
                [CardType.SKIP],
                [CardType.SKIP],
            ],
        )
        state = GameEngine.step(state, Action(ActionType.PLAY_SKIP, player=0))
        if state.phase == GamePhase.NOPE_WINDOW:
            # Everyone passes
            while state.phase == GamePhase.NOPE_WINDOW:
                state = GameEngine.step(state, Action(ActionType.PASS_NOPE, player=state.current_player))
        # Skip went through - next player after 0
        assert state.current_player != 0


class TestFavor:
    def test_favor_flow(self):
        state = make_simple_state(
            hands=[
                [CardType.FAVOR],
                [CardType.ATTACK, CardType.SKIP],
                [CardType.SKIP],
                [CardType.SKIP],
            ],
        )
        # Player 0 favors player 1
        state = GameEngine.step(state, Action(ActionType.PLAY_FAVOR, player=0, target_player=1))

        # Resolve nope window
        while state.phase == GamePhase.NOPE_WINDOW:
            state = GameEngine.step(state, Action(ActionType.PASS_NOPE, player=state.current_player))

        assert state.phase == GamePhase.FAVOR_GIVE
        assert state.current_player == 1

        # Player 1 gives a card
        state = GameEngine.step(state, Action(ActionType.FAVOR_GIVE, player=1, favor_card=CardType.ATTACK))
        assert CardType.ATTACK in state.players[0].hand
        assert CardType.ATTACK not in state.players[1].hand


class TestCatCombos:
    def test_cat_pair_steals(self):
        rng = random.Random(42)
        state = make_simple_state(
            hands=[
                [CardType.TACO_CAT, CardType.TACO_CAT],
                [CardType.ATTACK],
                [CardType.SKIP],
                [CardType.SKIP],
            ],
        )
        original_p1_hand = list(state.players[1].hand)
        state = GameEngine.step(
            state,
            Action(ActionType.PLAY_CAT_PAIR, player=0, target_player=1,
                   cat_cards=[CardType.TACO_CAT, CardType.TACO_CAT]),
            rng=rng,
        )
        # Resolve nope
        while state.phase == GamePhase.NOPE_WINDOW:
            state = GameEngine.step(state, Action(ActionType.PASS_NOPE, player=state.current_player), rng=rng)
        # Player 0 should have stolen a card
        assert len(state.players[0].hand) == 1  # 2 cats removed, 1 stolen
        assert len(state.players[1].hand) == 0

    def test_cat_triple_named_steal(self):
        state = make_simple_state(
            hands=[
                [CardType.BEARD_CAT] * 3,
                [CardType.DEFUSE, CardType.ATTACK],
                [CardType.SKIP],
                [CardType.SKIP],
            ],
        )
        state = GameEngine.step(
            state,
            Action(ActionType.PLAY_CAT_TRIPLE, player=0, target_player=1,
                   cat_cards=[CardType.BEARD_CAT] * 3,
                   requested_card=CardType.DEFUSE),
        )
        while state.phase == GamePhase.NOPE_WINDOW:
            state = GameEngine.step(state, Action(ActionType.PASS_NOPE, player=state.current_player))
        assert CardType.DEFUSE in state.players[0].hand
        assert CardType.DEFUSE not in state.players[1].hand


class TestSeeTheFuture:
    def test_see_the_future_stores_info(self):
        deck_cards = [CardType.ATTACK, CardType.SKIP, CardType.NOPE, CardType.FAVOR]
        state = make_simple_state(
            hands=[[CardType.SEE_THE_FUTURE], [CardType.SKIP], [CardType.SKIP], [CardType.SKIP]],
            deck_cards=deck_cards,
        )
        state = GameEngine.step(state, Action(ActionType.PLAY_SEE_THE_FUTURE, player=0))
        while state.phase == GamePhase.NOPE_WINDOW:
            state = GameEngine.step(state, Action(ActionType.PASS_NOPE, player=state.current_player))
        assert 0 in state.known_top_cards
        assert state.known_top_cards[0] == [CardType.ATTACK, CardType.SKIP, CardType.NOPE]


class TestSwapTopBottom:
    def test_swap(self):
        state = make_simple_state(
            hands=[[CardType.SWAP_TOP_AND_BOTTOM], [CardType.SKIP], [CardType.SKIP], [CardType.SKIP]],
            deck_cards=[CardType.ATTACK, CardType.SKIP, CardType.NOPE],
        )
        state = GameEngine.step(state, Action(ActionType.PLAY_SWAP_TOP_AND_BOTTOM, player=0))
        while state.phase == GamePhase.NOPE_WINDOW:
            state = GameEngine.step(state, Action(ActionType.PASS_NOPE, player=state.current_player))
        assert state.deck.cards[0] == CardType.NOPE
        assert state.deck.cards[-1] == CardType.ATTACK


class TestGameOver:
    def test_last_player_wins(self):
        state = make_simple_state(
            num_players=2,
            hands=[[CardType.SKIP], [CardType.SKIP]],
            deck_cards=[CardType.EXPLODING_KITTEN],
        )
        state = GameEngine.step(state, Action(ActionType.DRAW, player=0))
        assert state.players[0].alive is False
        assert state.is_game_over
        assert state.winner == 1

    def test_truncation(self):
        state = make_simple_state()
        state.turn_number = 500
        state.max_turns = 500
        state = GameEngine.step(state, Action(ActionType.DRAW, player=0))
        assert state.phase == GamePhase.GAME_OVER


class TestFullGameRandomPlay:
    def test_random_game_completes(self):
        """Play a full random game and verify it terminates."""
        rng = random.Random(42)
        state = GameEngine.create_initial_state(num_players=4, seed=42)

        steps = 0
        max_steps = 5000
        while not state.is_game_over and steps < max_steps:
            actions = GameEngine.get_legal_actions(state)
            if not actions:
                break
            action = rng.choice(actions)
            state = GameEngine.step(state, action, rng=rng)
            steps += 1

        assert state.is_game_over or steps == max_steps
        if state.is_game_over:
            assert state.num_alive <= 1 or state.turn_number >= state.max_turns

    @pytest.mark.parametrize("seed", range(10))
    def test_multiple_random_games(self, seed):
        """Test 10 random games with different seeds."""
        rng = random.Random(seed)
        state = GameEngine.create_initial_state(num_players=4, seed=seed)

        steps = 0
        while not state.is_game_over and steps < 5000:
            actions = GameEngine.get_legal_actions(state)
            if not actions:
                break
            action = rng.choice(actions)
            state = GameEngine.step(state, action, rng=rng)
            steps += 1

        # Game should complete
        assert state.is_game_over or len(GameEngine.get_legal_actions(state)) == 0
