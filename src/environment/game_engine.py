"""Game engine implementing Exploding Kittens rules as a pure state machine."""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from enum import IntEnum, auto
from typing import Optional

from src.environment.cards import (
    CardType, CAT_CARDS, NOPE_ELIGIBLE, Deck, requestable_card_types, setup_game_deck,
)
from src.environment.game_state import GamePhase, GameState, PendingAction, PlayerState


class ActionType(IntEnum):
    """Semantic action types the engine understands."""
    DRAW = auto()
    DRAW_BOTTOM = auto()
    PLAY_ATTACK = auto()
    PLAY_TARGETED_ATTACK = auto()
    PLAY_SKIP = auto()
    PLAY_SUPER_SKIP = auto()
    PLAY_FAVOR = auto()
    PLAY_SHUFFLE = auto()
    PLAY_SEE_THE_FUTURE = auto()
    PLAY_SEE_THE_FUTURE_5 = auto()
    PLAY_ALTER_THE_FUTURE = auto()
    PLAY_ALTER_THE_FUTURE_5 = auto()
    PLAY_SWAP_TOP_AND_BOTTOM = auto()
    PLAY_GARBAGE_COLLECTION = auto()
    PLAY_NOPE = auto()
    PASS_NOPE = auto()
    PLAY_CAT_PAIR = auto()
    PLAY_CAT_TRIPLE = auto()
    PLAY_FIVE_DIFFERENT = auto()
    DEFUSE_INSERT = auto()
    FAVOR_GIVE = auto()
    END_TURN = auto()
    # Second half of a cat triple: name the card you want. Appended last so the
    # integer values of every pre-existing member are unchanged.
    CAT_TRIPLE_NAME = auto()


@dataclass
class Action:
    """A concrete game action."""
    action_type: ActionType
    player: int = -1
    target_player: int = -1
    card_type: Optional[CardType] = None
    # For cat combos
    cat_cards: list[CardType] | None = None
    # For defuse insert position
    position: int = 0
    # For triple steal - requested card type
    requested_card: Optional[CardType] = None
    # For five different - which 5 cards to discard
    five_cards: list[CardType] | None = None
    # For favor give - which card to give
    favor_card: Optional[CardType] = None


class GameEngine:
    """Pure state machine: step(state, action) -> new_state.

    All methods are static/classmethod - no mutable instance state.
    """

    @staticmethod
    def create_initial_state(
        num_players: int = 2,
        max_turns: int = 500,
        nope_max_depth: int = 64,
        seed: int | None = None,
        base_game_only: bool = False,
    ) -> GameState:
        """Create a fresh game state."""
        rng = random.Random(seed) if seed is not None else random.Random()
        deck, hands = setup_game_deck(num_players, rng, base_game_only=base_game_only)

        players = []
        for i in range(num_players):
            players.append(PlayerState(hand=hands[i], alive=True, turns_remaining=1))

        return GameState(
            players=players,
            deck=deck,
            discard=[],
            current_player=0,
            phase=GamePhase.PLAY_CARDS,
            pending_action=None,
            turn_direction=1,
            turn_number=0,
            max_turns=max_turns,
            nope_max_depth=nope_max_depth,
            num_players=num_players,
            base_game_only=base_game_only,
        )

    @staticmethod
    def get_legal_actions(state: GameState) -> list[Action]:
        """Get all legal actions for the current game state."""
        if state.is_game_over:
            return []

        player_idx = state.current_player
        player = state.players[player_idx]
        hand = player.hand
        hand_counts = Counter(hand)
        actions: list[Action] = []

        if state.phase == GamePhase.NOPE_WINDOW:
            # Current player can nope or pass
            if hand_counts[CardType.NOPE] > 0:
                actions.append(Action(ActionType.PLAY_NOPE, player=player_idx))
            actions.append(Action(ActionType.PASS_NOPE, player=player_idx))
            return actions

        if state.phase == GamePhase.DEFUSE_INSERT:
            # Must choose where to insert the EK
            for pos in range(state.deck.size + 1):
                actions.append(Action(ActionType.DEFUSE_INSERT, player=player_idx, position=pos))
            return actions

        if state.phase == GamePhase.FAVOR_GIVE:
            # Target must give a card to the favor source
            pending = state.pending_action
            if pending and hand:
                for card_type in set(hand):
                    actions.append(Action(
                        ActionType.FAVOR_GIVE,
                        player=player_idx,
                        favor_card=card_type,
                    ))
            return actions

        if state.phase == GamePhase.CAT_TRIPLE_NAME:
            # Blind guess: any holdable card type in the active ruleset, NOT
            # just what the target happens to hold.
            pending = state.pending_action
            if pending:
                for card_type in requestable_card_types(state.base_game_only):
                    actions.append(Action(
                        ActionType.CAT_TRIPLE_NAME,
                        player=player_idx,
                        requested_card=card_type,
                    ))
            return actions

        if state.phase == GamePhase.MUST_DRAW:
            actions.append(Action(ActionType.DRAW, player=player_idx))
            if hand_counts.get(CardType.DRAW_FROM_BOTTOM, 0) > 0:
                actions.append(Action(ActionType.DRAW_BOTTOM, player=player_idx))
            # Can still play cards before drawing
            GameEngine._add_playable_card_actions(state, player_idx, hand_counts, actions)
            return actions

        if state.phase == GamePhase.PLAY_CARDS:
            # Can play cards or end turn (which triggers draw)
            GameEngine._add_playable_card_actions(state, player_idx, hand_counts, actions)
            # End turn = draw a card
            actions.append(Action(ActionType.DRAW, player=player_idx))
            if hand_counts.get(CardType.DRAW_FROM_BOTTOM, 0) > 0:
                actions.append(Action(ActionType.DRAW_BOTTOM, player=player_idx))
            return actions

        return actions

    @staticmethod
    def _add_playable_card_actions(
        state: GameState,
        player_idx: int,
        hand_counts: Counter,
        actions: list[Action],
    ) -> None:
        """Add all card-play actions to the actions list."""
        hand = state.players[player_idx].hand
        alive_opponents = [i for i in state.alive_players if i != player_idx]

        # Attack
        if hand_counts[CardType.ATTACK] > 0:
            actions.append(Action(ActionType.PLAY_ATTACK, player=player_idx))

        # Targeted Attack
        if hand_counts[CardType.TARGETED_ATTACK] > 0:
            for target in alive_opponents:
                actions.append(Action(
                    ActionType.PLAY_TARGETED_ATTACK,
                    player=player_idx,
                    target_player=target,
                ))

        # Skip
        if hand_counts[CardType.SKIP] > 0:
            actions.append(Action(ActionType.PLAY_SKIP, player=player_idx))

        # Super Skip
        if hand_counts[CardType.SUPER_SKIP] > 0:
            actions.append(Action(ActionType.PLAY_SUPER_SKIP, player=player_idx))

        # Favor
        if hand_counts[CardType.FAVOR] > 0:
            for target in alive_opponents:
                if state.players[target].hand:  # target must have cards
                    actions.append(Action(
                        ActionType.PLAY_FAVOR,
                        player=player_idx,
                        target_player=target,
                    ))

        # Shuffle
        if hand_counts[CardType.SHUFFLE] > 0:
            actions.append(Action(ActionType.PLAY_SHUFFLE, player=player_idx))

        # See the Future (3)
        if hand_counts[CardType.SEE_THE_FUTURE] > 0:
            actions.append(Action(ActionType.PLAY_SEE_THE_FUTURE, player=player_idx))

        # See the Future (5)
        if hand_counts[CardType.SEE_THE_FUTURE_5] > 0:
            actions.append(Action(ActionType.PLAY_SEE_THE_FUTURE_5, player=player_idx))

        # Alter the Future (3)
        if hand_counts[CardType.ALTER_THE_FUTURE] > 0:
            actions.append(Action(ActionType.PLAY_ALTER_THE_FUTURE, player=player_idx))

        # Alter the Future (5)
        if hand_counts[CardType.ALTER_THE_FUTURE_5] > 0:
            actions.append(Action(ActionType.PLAY_ALTER_THE_FUTURE_5, player=player_idx))

        # Swap Top and Bottom
        if hand_counts[CardType.SWAP_TOP_AND_BOTTOM] > 0:
            actions.append(Action(ActionType.PLAY_SWAP_TOP_AND_BOTTOM, player=player_idx))

        # Garbage Collection
        if hand_counts[CardType.GARBAGE_COLLECTION] > 0:
            actions.append(Action(ActionType.PLAY_GARBAGE_COLLECTION, player=player_idx))

        # Cat pairs (blind steal)
        cat_types_in_hand = [ct for ct in CAT_CARDS if hand_counts[ct] >= 2]
        for cat_type in cat_types_in_hand:
            for target in alive_opponents:
                if state.players[target].hand:
                    actions.append(Action(
                        ActionType.PLAY_CAT_PAIR,
                        player=player_idx,
                        target_player=target,
                        cat_cards=[cat_type, cat_type],
                    ))

        # Cat triples (named steal). The card to name is NOT chosen here: that
        # is a separate decision taken in GamePhase.CAT_TRIPLE_NAME once the
        # three cats are committed. Enumerating req_card over the target's
        # actual hand (as this used to) made the steal a guaranteed hit and
        # took the only interesting choice on the card away from the agent.
        cat_types_triple = [ct for ct in CAT_CARDS if hand_counts[ct] >= 3]
        for cat_type in cat_types_triple:
            for target in alive_opponents:
                if state.players[target].hand:
                    actions.append(Action(
                        ActionType.PLAY_CAT_TRIPLE,
                        player=player_idx,
                        target_player=target,
                        cat_cards=[cat_type, cat_type, cat_type],
                    ))

        # Five different cards (pick from discard).
        # Not part of the official 2022 Original Edition rules (it appears in
        # the 2017 printing and the Party Pack), so it is disabled in
        # base_game_only mode.
        if state.base_game_only:
            return
        if len(set(hand)) >= 5 and state.discard:
            unique_cards = sorted(set(hand), key=lambda c: c.value)
            # Generate one combo of 5 different cards
            five = list(unique_cards[:5])
            for discard_card in set(state.discard):
                actions.append(Action(
                    ActionType.PLAY_FIVE_DIFFERENT,
                    player=player_idx,
                    five_cards=five,
                    requested_card=discard_card,
                ))

    # Which action types are valid in which phase. Guarding here (not only in
    # get_legal_actions) matters because the drawn Exploding Kitten exists only
    # implicitly while phase == DEFUSE_INSERT: an out-of-phase action slipping
    # through would silently destroy it (or, for a stray DEFUSE_INSERT, mint a
    # new one). Masked agents never hit this; scripted/human/replayed actions can.
    _PHASE_ALLOWED: dict[GamePhase, frozenset[ActionType]] = {
        GamePhase.NOPE_WINDOW: frozenset({ActionType.PLAY_NOPE, ActionType.PASS_NOPE}),
        GamePhase.DEFUSE_INSERT: frozenset({ActionType.DEFUSE_INSERT}),
        GamePhase.FAVOR_GIVE: frozenset({ActionType.FAVOR_GIVE}),
        GamePhase.CAT_TRIPLE_NAME: frozenset({ActionType.CAT_TRIPLE_NAME}),
    }
    _PLAY_PHASE_FORBIDDEN = frozenset({
        ActionType.PLAY_NOPE, ActionType.PASS_NOPE,
        ActionType.DEFUSE_INSERT, ActionType.FAVOR_GIVE,
        ActionType.CAT_TRIPLE_NAME,
    })

    @classmethod
    def _is_action_allowed_in_phase(cls, state: GameState, action: Action) -> bool:
        # Seat guard. Every phase hands the decision to exactly one seat
        # (current_player): the nope window to whoever is being polled,
        # FAVOR_GIVE to the target, DEFUSE_INSERT / CAT_TRIPLE_NAME to the
        # source. Without this, an action submitted for the wrong player was
        # applied anyway: a bystander could burn a Nope out of turn and flip
        # a chain's parity. Masked agents always act for current_player, so
        # this only bites scripted, human, or replayed input.
        if action.player != state.current_player:
            return False
        allowed = cls._PHASE_ALLOWED.get(state.phase)
        if allowed is not None:
            return action.action_type in allowed
        if state.phase in (GamePhase.PLAY_CARDS, GamePhase.MUST_DRAW):
            return action.action_type not in cls._PLAY_PHASE_FORBIDDEN
        return False

    @staticmethod
    def step(state: GameState, action: Action, rng: random.Random | None = None) -> GameState:
        """Apply an action to a state, returning a new state."""
        new_state = state.copy()
        _rng = rng or random.Random()

        if new_state.is_game_over:
            return new_state

        # Phase guard: an action that is illegal for the current phase is a
        # no-op (state returned unchanged) rather than silently corrupting
        # pending state such as an in-flight defused kitten.
        if not GameEngine._is_action_allowed_in_phase(new_state, action):
            return new_state

        match action.action_type:
            case ActionType.DRAW:
                GameEngine._handle_draw(new_state, action.player, from_bottom=False)
            case ActionType.DRAW_BOTTOM:
                GameEngine._handle_draw_from_bottom(new_state, action)
            case ActionType.PLAY_ATTACK:
                GameEngine._handle_attack(new_state, action)
            case ActionType.PLAY_TARGETED_ATTACK:
                GameEngine._handle_targeted_attack(new_state, action)
            case ActionType.PLAY_SKIP:
                GameEngine._handle_skip(new_state, action)
            case ActionType.PLAY_SUPER_SKIP:
                GameEngine._handle_super_skip(new_state, action)
            case ActionType.PLAY_FAVOR:
                GameEngine._handle_favor(new_state, action)
            case ActionType.PLAY_SHUFFLE:
                GameEngine._handle_shuffle(new_state, action, _rng)
            case ActionType.PLAY_SEE_THE_FUTURE:
                GameEngine._handle_see_the_future(new_state, action, n=3)
            case ActionType.PLAY_SEE_THE_FUTURE_5:
                GameEngine._handle_see_the_future(new_state, action, n=5)
            case ActionType.PLAY_ALTER_THE_FUTURE:
                GameEngine._handle_alter_the_future(new_state, action, n=3, rng=_rng)
            case ActionType.PLAY_ALTER_THE_FUTURE_5:
                GameEngine._handle_alter_the_future(new_state, action, n=5, rng=_rng)
            case ActionType.PLAY_SWAP_TOP_AND_BOTTOM:
                GameEngine._handle_swap_top_bottom(new_state, action)
            case ActionType.PLAY_GARBAGE_COLLECTION:
                GameEngine._handle_garbage_collection(new_state, action, _rng)
            case ActionType.PLAY_NOPE:
                GameEngine._handle_nope(new_state, action, _rng)
            case ActionType.PASS_NOPE:
                GameEngine._handle_pass_nope(new_state, action, _rng)
            case ActionType.PLAY_CAT_PAIR:
                GameEngine._handle_cat_pair(new_state, action, _rng)
            case ActionType.PLAY_CAT_TRIPLE:
                GameEngine._handle_cat_triple(new_state, action)
            case ActionType.PLAY_FIVE_DIFFERENT:
                GameEngine._handle_five_different(new_state, action)
            case ActionType.DEFUSE_INSERT:
                GameEngine._handle_defuse_insert(new_state, action)
            case ActionType.FAVOR_GIVE:
                GameEngine._handle_favor_give(new_state, action)
            case ActionType.CAT_TRIPLE_NAME:
                GameEngine._handle_cat_triple_name(new_state, action, _rng)

        # Check truncation
        if new_state.turn_number >= new_state.max_turns and not new_state.is_game_over:
            new_state.phase = GamePhase.GAME_OVER

        return new_state

    # ---- Card action handlers ----

    @staticmethod
    def _remove_card_from_hand(state: GameState, player_idx: int, card: CardType) -> None:
        """Remove one card from player's hand and add to discard."""
        state.players[player_idx].hand.remove(card)
        state.discard.append(card)

    @staticmethod
    def _handle_draw(state: GameState, player_idx: int, from_bottom: bool = False) -> None:
        """Player draws a card (ends their turn action)."""
        if from_bottom:
            card = state.deck.draw_bottom()
        else:
            card = state.deck.draw_top()

        if card is None:
            # Empty deck - skip turn
            GameEngine._end_turn(state, player_idx)
            return

        # Clear known top cards for all players (deck changed)
        state.known_top_cards.clear()

        if card == CardType.EXPLODING_KITTEN:
            # Check for defuse
            if CardType.DEFUSE in state.players[player_idx].hand:
                state.players[player_idx].hand.remove(CardType.DEFUSE)
                state.discard.append(CardType.DEFUSE)
                state.phase = GamePhase.DEFUSE_INSERT
                state.pending_action = PendingAction(
                    action_type="defuse_insert",
                    source_player=player_idx,
                )
            else:
                # Player eliminated
                GameEngine._eliminate_player(state, player_idx)
                state.discard.append(CardType.EXPLODING_KITTEN)
                GameEngine._check_game_over(state)
                if not state.is_game_over:
                    GameEngine._advance_to_next_player(state)
        else:
            state.players[player_idx].hand.append(card)
            GameEngine._end_turn(state, player_idx)

    @staticmethod
    def _handle_draw_from_bottom(state: GameState, action: Action) -> None:
        """Play draw-from-bottom card, then draw from bottom."""
        GameEngine._remove_card_from_hand(state, action.player, CardType.DRAW_FROM_BOTTOM)
        # Enter nope window
        GameEngine._start_nope_window(state, action)

    @staticmethod
    def _handle_attack(state: GameState, action: Action) -> None:
        """Attack: next player gets current_turns + 2."""
        GameEngine._remove_card_from_hand(state, action.player, CardType.ATTACK)
        GameEngine._start_nope_window(state, action)

    @staticmethod
    def _handle_targeted_attack(state: GameState, action: Action) -> None:
        """Targeted attack: specific player gets current_turns + 2."""
        GameEngine._remove_card_from_hand(state, action.player, CardType.TARGETED_ATTACK)
        GameEngine._start_nope_window(state, action)

    @staticmethod
    def _handle_skip(state: GameState, action: Action) -> None:
        """Skip: end current turn without drawing."""
        GameEngine._remove_card_from_hand(state, action.player, CardType.SKIP)
        GameEngine._start_nope_window(state, action)

    @staticmethod
    def _handle_super_skip(state: GameState, action: Action) -> None:
        """Super skip: end all remaining turns without drawing."""
        GameEngine._remove_card_from_hand(state, action.player, CardType.SUPER_SKIP)
        GameEngine._start_nope_window(state, action)

    @staticmethod
    def _handle_favor(state: GameState, action: Action) -> None:
        """Favor: target must give you a card."""
        GameEngine._remove_card_from_hand(state, action.player, CardType.FAVOR)
        GameEngine._start_nope_window(state, action)

    @staticmethod
    def _handle_shuffle(state: GameState, action: Action, rng: random.Random) -> None:
        """Shuffle the deck."""
        GameEngine._remove_card_from_hand(state, action.player, CardType.SHUFFLE)
        # Immediate effect before nope window for simplicity,
        # but we use nope window to potentially cancel
        GameEngine._start_nope_window(state, action, rng=rng)

    @staticmethod
    def _handle_see_the_future(state: GameState, action: Action, n: int) -> None:
        """See the top n cards."""
        card_type = CardType.SEE_THE_FUTURE if n == 3 else CardType.SEE_THE_FUTURE_5
        GameEngine._remove_card_from_hand(state, action.player, card_type)
        GameEngine._start_nope_window(state, action)

    @staticmethod
    def _handle_alter_the_future(state: GameState, action: Action, n: int, rng: random.Random) -> None:
        """Alter the top n cards (simplified: shuffle top n)."""
        card_type = CardType.ALTER_THE_FUTURE if n == 3 else CardType.ALTER_THE_FUTURE_5
        GameEngine._remove_card_from_hand(state, action.player, card_type)
        GameEngine._start_nope_window(state, action, rng=rng)

    @staticmethod
    def _handle_swap_top_bottom(state: GameState, action: Action) -> None:
        """Swap top and bottom cards of the deck."""
        GameEngine._remove_card_from_hand(state, action.player, CardType.SWAP_TOP_AND_BOTTOM)
        GameEngine._start_nope_window(state, action)

    @staticmethod
    def _handle_garbage_collection(state: GameState, action: Action, rng: random.Random) -> None:
        """All players put hand into deck, shuffle, deal back same count."""
        GameEngine._remove_card_from_hand(state, action.player, CardType.GARBAGE_COLLECTION)
        GameEngine._start_nope_window(state, action, rng=rng)

    @staticmethod
    def _handle_nope(state: GameState, action: Action, rng: random.Random | None = None) -> None:
        """Play a nope card during nope window."""
        GameEngine._remove_card_from_hand(state, action.player, CardType.NOPE)
        pending = state.pending_action
        if pending:
            pending.nope_chain_depth += 1
            pending.nope_active = not pending.nope_active
            # Reset nope window for new nope chain. The player who just noped
            # stays "asked" so they cannot immediately nope their own nope;
            # everyone else gets a fresh chance to counter-nope.
            if pending.nope_chain_depth < state.nope_max_depth:
                pending.nope_players_asked = [action.player]
                pending.current_nope_player = -1
                GameEngine._advance_nope_window(state, rng)
            else:
                # Max depth reached, resolve
                GameEngine._resolve_nope_window(state, rng)

    @staticmethod
    def _handle_pass_nope(state: GameState, action: Action, rng: random.Random | None = None) -> None:
        """Pass on playing a nope."""
        pending = state.pending_action
        if pending:
            pending.nope_players_asked.append(action.player)
            GameEngine._advance_nope_window(state, rng)

    @staticmethod
    def _handle_cat_pair(state: GameState, action: Action, rng: random.Random) -> None:
        """Play a pair of cat cards for blind steal."""
        cards = action.cat_cards
        if cards:
            hand = state.players[action.player].hand
            # Defensive: verify all cards are in hand before removing
            from collections import Counter
            needed = Counter(cards)
            have = Counter(hand)
            if not all(have[c] >= needed[c] for c in needed):
                return  # Invalid action — cards not in hand, skip silently
            for c in cards:
                hand.remove(c)
                state.discard.append(c)
        GameEngine._start_nope_window(state, action, rng=rng)

    @staticmethod
    def _handle_cat_triple(state: GameState, action: Action) -> None:
        """Play triple cat cards, then go name the card you want.

        Official flow: you commit the three cats and announce a card ("I'd
        like your Defuse, please"), and the whole combo is nope-eligible. So
        the naming happens BEFORE the nope window, not after, and a nope kills
        the named steal along with the three cats (which stay in the discard:
        "Any cards that have been noped are lost").
        """
        cards = action.cat_cards
        if not cards:
            return
        hand = state.players[action.player].hand
        # Defensive: verify all cards are in hand before removing
        from collections import Counter
        needed = Counter(cards)
        have = Counter(hand)
        if not all(have[c] >= needed[c] for c in needed):
            return  # Invalid action — cards not in hand, skip silently
        for c in cards:
            hand.remove(c)
            state.discard.append(c)

        if action.requested_card is not None:
            # Caller already named a card (scripted/replayed action): skip the
            # extra decision step and go straight to the nope window.
            GameEngine._start_nope_window(state, action)
            return

        state.pending_action = PendingAction(
            action_type="cat_triple_name",
            source_player=action.player,
            target_player=action.target_player,
            card_played=cards[0],
            combo_type="triple",
        )
        state.phase = GamePhase.CAT_TRIPLE_NAME
        state.current_player = action.player

    @staticmethod
    def _handle_cat_triple_name(
        state: GameState, action: Action, rng: random.Random | None = None
    ) -> None:
        """Name the card the cat triple is asking for, then open the nope window."""
        pending = state.pending_action
        if not pending or action.requested_card is None:
            return
        cat_type = pending.card_played
        GameEngine._start_nope_window(
            state,
            Action(
                ActionType.PLAY_CAT_TRIPLE,
                player=pending.source_player,
                target_player=pending.target_player,
                cat_cards=[cat_type, cat_type, cat_type],
                requested_card=action.requested_card,
            ),
            rng=rng,
        )

    @staticmethod
    def _handle_five_different(state: GameState, action: Action) -> None:
        """Play 5 different cards to pick from discard."""
        if action.five_cards:
            hand = state.players[action.player].hand
            # Defensive: verify all cards are in hand before removing
            from collections import Counter
            needed = Counter(action.five_cards)
            have = Counter(hand)
            if not all(have[c] >= needed[c] for c in needed):
                return  # Invalid action — cards not in hand, skip silently
            for c in action.five_cards:
                hand.remove(c)
                state.discard.append(c)
        GameEngine._start_nope_window(state, action)

    @staticmethod
    def _handle_defuse_insert(state: GameState, action: Action) -> None:
        """Insert exploding kitten back into deck."""
        state.deck.insert_at(CardType.EXPLODING_KITTEN, action.position)
        state.known_top_cards.clear()
        state.pending_action = None
        GameEngine._end_turn(state, action.player)

    @staticmethod
    def _handle_favor_give(state: GameState, action: Action) -> None:
        """Target gives a card during favor resolution."""
        pending = state.pending_action
        if pending and action.favor_card is not None:
            giver = action.player
            receiver = pending.source_player
            if action.favor_card in state.players[giver].hand:
                state.players[giver].hand.remove(action.favor_card)
                state.players[receiver].hand.append(action.favor_card)
        state.pending_action = None
        state.phase = GamePhase.PLAY_CARDS
        state.current_player = pending.source_player if pending else state.current_player

    # ---- Nope window management ----

    @staticmethod
    def _start_nope_window(state: GameState, action: Action, rng: random.Random | None = None) -> None:
        """Start a nope window after a nope-eligible action."""
        source = action.player

        # Store rng info on pending action for later resolution
        state.pending_action = PendingAction(
            action_type=action.action_type.name.lower(),
            source_player=source,
            target_player=action.target_player,
            card_played=action.card_type,
            nope_chain_depth=0,
            nope_active=True,
            combo_type=("pair" if action.action_type == ActionType.PLAY_CAT_PAIR
                        else "triple" if action.action_type == ActionType.PLAY_CAT_TRIPLE
                        else "five_different" if action.action_type == ActionType.PLAY_FIVE_DIFFERENT
                        else ""),
            requested_card=action.requested_card,
            nope_players_asked=[],
            current_nope_player=-1,
        )
        # Store additional info
        if action.action_type in (ActionType.PLAY_SEE_THE_FUTURE, ActionType.PLAY_SEE_THE_FUTURE_5):
            n = 3 if action.action_type == ActionType.PLAY_SEE_THE_FUTURE else 5
            state.pending_action.action_type = f"see_the_future_{n}"
        elif action.action_type in (ActionType.PLAY_ALTER_THE_FUTURE, ActionType.PLAY_ALTER_THE_FUTURE_5):
            n = 3 if action.action_type == ActionType.PLAY_ALTER_THE_FUTURE else 5
            state.pending_action.action_type = f"alter_the_future_{n}"

        # Check if any opponent can nope
        opponents_with_nope = [
            i for i in state.alive_players
            if i != source and CardType.NOPE in state.players[i].hand
        ]

        if not opponents_with_nope:
            # No one can nope, resolve immediately
            GameEngine._resolve_action(state, state.pending_action, rng)
        else:
            state.phase = GamePhase.NOPE_WINDOW
            GameEngine._advance_nope_window(state, rng)

    @staticmethod
    def _advance_nope_window(state: GameState, rng: random.Random | None = None) -> None:
        """Advance to the next player who can nope."""
        pending = state.pending_action
        if not pending:
            return

        source = pending.source_player
        # Who may respond?
        #
        # Depth 0 (nothing noped yet): everyone except the player who just
        # played the card. You do not nope your own fresh play.
        #
        # Depth >= 1 (a nope is on the table): EVERYONE except whoever played
        # the most recent nope, and that explicitly includes the original
        # source. The official rules say "You can also play a Nope on another
        # Nope to negate it and create a Yup, and so on" - the player whose
        # card was noped is the single most likely person to want the Yup, and
        # heads-up they are the ONLY person who can supply it.
        #
        # This used to read `if i != source and ...`, excluding the source from
        # every round. In a 2-player game that capped every chain at depth 1:
        # the first nope always won and the Yup did not exist. _handle_nope
        # already resets nope_players_asked to [the player who just noped], so
        # that list alone is the correct exclusion once a chain is underway.
        for i in state.alive_players:
            if pending.nope_chain_depth == 0 and i == source:
                continue
            if i in pending.nope_players_asked:
                continue
            # Check if they have a nope card
            if CardType.NOPE in state.players[i].hand:
                pending.current_nope_player = i
                state.current_player = i
                return
            else:
                # Auto-pass players without nope
                pending.nope_players_asked.append(i)

        # Everyone has been asked or can't nope - resolve
        GameEngine._resolve_nope_window(state, rng)

    @staticmethod
    def _resolve_nope_window(state: GameState, rng: random.Random | None = None) -> None:
        """Resolve the nope chain."""
        pending = state.pending_action
        if not pending:
            return

        # The window moved current_player around to poll potential nopers.
        # Restore the seat to the player who played the card BEFORE resolving,
        # so turn-ending resolutions (skip/attack/super skip) advance from the
        # correct player instead of from whoever was last asked about noping.
        state.current_player = pending.source_player

        if pending.nope_active:
            # Action goes through
            GameEngine._resolve_action(state, pending, rng)
        else:
            # Action was noped - return to play phase
            state.pending_action = None
            state.phase = GamePhase.PLAY_CARDS
            state.current_player = pending.source_player

    @staticmethod
    def _resolve_action(state: GameState, pending: PendingAction, rng: random.Random | None = None) -> None:
        """Execute the actual effect of an action after nope window."""
        _rng = rng or random.Random()
        action_type = pending.action_type

        if action_type == "play_attack":
            target = state.next_alive_player(pending.source_player)
            GameEngine._apply_attack_turns(state, pending.source_player, target)

        elif action_type == "play_targeted_attack":
            target = pending.target_player
            GameEngine._apply_attack_turns(state, pending.source_player, target)

        elif action_type == "play_skip":
            state.pending_action = None
            state.players[pending.source_player].turns_remaining -= 1
            if state.players[pending.source_player].turns_remaining <= 0:
                GameEngine._advance_to_next_player(state)
            else:
                state.phase = GamePhase.PLAY_CARDS
                state.current_player = pending.source_player

        elif action_type == "play_super_skip":
            state.pending_action = None
            state.players[pending.source_player].turns_remaining = 0
            GameEngine._advance_to_next_player(state)

        elif action_type == "play_favor":
            # The target must hand over a card. If their hand is empty the
            # Favor simply fizzles: without this guard FAVOR_GIVE yields an
            # empty legal-action set, the all-zero mask falls back to action 0
            # (DRAW), the phase guard rejects it as out-of-phase, and the state
            # never changes. turn_number then never increments, so even the
            # max_turns truncation cannot fire and the game deadlocks until the
            # external step cap. This caused all 77 of the 77 draws observed in
            # 1.25M Phase-1 games (always: Favor, two NOPEs so it resolves, the
            # target having spent its last card on one of them).
            if not state.players[pending.target_player].hand:
                state.pending_action = None
                state.phase = GamePhase.PLAY_CARDS
                state.current_player = pending.source_player
            else:
                state.phase = GamePhase.FAVOR_GIVE
                state.current_player = pending.target_player
                # pending stays for favor resolution

        elif action_type == "play_shuffle":
            state.deck.shuffle(_rng)
            state.known_top_cards.clear()
            state.pending_action = None
            state.phase = GamePhase.PLAY_CARDS
            state.current_player = pending.source_player

        elif action_type.startswith("see_the_future"):
            n = int(action_type.split("_")[-1])
            top = state.deck.peek_top(n)
            state.known_top_cards[pending.source_player] = top
            state.pending_action = None
            state.phase = GamePhase.PLAY_CARDS
            state.current_player = pending.source_player

        elif action_type.startswith("alter_the_future"):
            n = int(action_type.split("_")[-1])
            # Simplified: shuffle top n cards
            top_cards = []
            for _ in range(min(n, state.deck.size)):
                c = state.deck.draw_top()
                if c is not None:
                    top_cards.append(c)
            _rng.shuffle(top_cards)
            for c in reversed(top_cards):
                state.deck.insert_at(c, 0)
            state.known_top_cards.clear()
            state.pending_action = None
            state.phase = GamePhase.PLAY_CARDS
            state.current_player = pending.source_player

        elif action_type == "play_swap_top_and_bottom":
            if state.deck.size >= 2:
                top = state.deck.draw_top()
                bottom = state.deck.draw_bottom()
                if top is not None and bottom is not None:
                    state.deck.insert_at(bottom, 0)  # new top
                    state.deck.add_cards([top])  # new bottom
            state.known_top_cards.clear()
            state.pending_action = None
            state.phase = GamePhase.PLAY_CARDS
            state.current_player = pending.source_player

        elif action_type == "play_garbage_collection":
            # Official rule (Streaking Kittens): every player who has cards,
            # including the one who played it, chooses 1 card from their hand
            # to secretly insert into the draw pile; then shuffle the pile.
            # Approximation: the contributed card is chosen at random rather
            # than by the player (avoids a multi-player pending phase), and
            # kitten-class cards are never contributed (no Streaking Kitten
            # hold-an-EK mechanic is implemented). Expansion-only card; not
            # legal in base_game_only mode.
            contributable = {
                CardType.EXPLODING_KITTEN,
                CardType.IMPLODING_KITTEN,
                CardType.STREAKING_KITTEN,
            }
            for p in state.players:
                if p.alive and p.hand:
                    candidates = [c for c in p.hand if c not in contributable]
                    if candidates:
                        chosen = _rng.choice(candidates)
                        p.hand.remove(chosen)
                        state.deck.add_cards([chosen])
            state.deck.shuffle(_rng)
            state.known_top_cards.clear()
            state.pending_action = None
            state.phase = GamePhase.PLAY_CARDS
            state.current_player = pending.source_player

        # NOTE: _start_nope_window stores ActionType.DRAW_BOTTOM.name.lower()
        # == "draw_bottom"; the old check for "play_draw_bottom" never matched,
        # so the card was discarded and no draw ever happened.
        elif action_type in ("draw_bottom", "play_draw_bottom"):
            state.pending_action = None
            GameEngine._handle_draw(state, pending.source_player, from_bottom=True)

        elif pending.combo_type == "pair":
            # Blind steal
            target = pending.target_player
            target_hand = state.players[target].hand
            if target_hand:
                stolen = _rng.choice(target_hand)
                state.players[target].hand.remove(stolen)
                state.players[pending.source_player].hand.append(stolen)
            state.pending_action = None
            state.phase = GamePhase.PLAY_CARDS
            state.current_player = pending.source_player

        elif pending.combo_type == "triple":
            # Named steal
            target = pending.target_player
            if pending.requested_card is not None and pending.requested_card in state.players[target].hand:
                state.players[target].hand.remove(pending.requested_card)
                state.players[pending.source_player].hand.append(pending.requested_card)
            state.pending_action = None
            state.phase = GamePhase.PLAY_CARDS
            state.current_player = pending.source_player

        elif pending.combo_type == "five_different":
            # Pick from discard
            if pending.requested_card is not None and pending.requested_card in state.discard:
                state.discard.remove(pending.requested_card)
                state.players[pending.source_player].hand.append(pending.requested_card)
            state.pending_action = None
            state.phase = GamePhase.PLAY_CARDS
            state.current_player = pending.source_player

        else:
            # Unknown action, just return to play
            state.pending_action = None
            state.phase = GamePhase.PLAY_CARDS
            state.current_player = pending.source_player

    # ---- Turn management ----

    @staticmethod
    def _apply_attack_turns(state: GameState, source: int, target: int) -> None:
        """Transfer turns via an Attack / Targeted Attack (official semantics).

        A fresh attack forces the target to take exactly 2 turns. If the
        attacker was themselves under attack (turns_remaining >= 2), the
        attacks stack: the target takes the attacker's remaining turns plus 2.
        The attacker's turn ends without drawing; play passes to the target.
        """
        source_remaining = state.players[source].turns_remaining
        if source_remaining <= 1:
            state.players[target].turns_remaining = 2
        else:
            state.players[target].turns_remaining = source_remaining + 2
        state.players[source].turns_remaining = 0
        state.pending_action = None
        state.current_player = target
        state.phase = GamePhase.PLAY_CARDS
        state.turn_number += 1

    @staticmethod
    def _end_turn(state: GameState, player_idx: int) -> None:
        """End the current player's turn."""
        state.players[player_idx].turns_remaining -= 1
        if state.players[player_idx].turns_remaining > 0:
            state.phase = GamePhase.PLAY_CARDS
            state.current_player = player_idx
        else:
            GameEngine._advance_to_next_player(state)

    @staticmethod
    def _advance_to_next_player(state: GameState) -> None:
        """Advance to the next alive player."""
        if state.num_alive <= 1:
            state.phase = GamePhase.GAME_OVER
            return

        next_player = state.next_alive_player()
        state.current_player = next_player
        state.players[next_player].turns_remaining = max(1, state.players[next_player].turns_remaining)
        state.phase = GamePhase.PLAY_CARDS
        state.turn_number += 1
        state.pending_action = None

    @staticmethod
    def _eliminate_player(state: GameState, player_idx: int) -> None:
        """Eliminate a player."""
        state.players[player_idx].alive = False
        # Discard their remaining hand
        state.discard.extend(state.players[player_idx].hand)
        state.players[player_idx].hand = []
        state.players[player_idx].turns_remaining = 0

    @staticmethod
    def _check_game_over(state: GameState) -> None:
        """Check if the game is over."""
        if state.num_alive <= 1:
            state.phase = GamePhase.GAME_OVER
