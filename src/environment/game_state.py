"""Game state representation for Exploding Kittens."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

from src.environment.cards import CardType, Deck


class GamePhase(IntEnum):
    PLAY_CARDS = 0
    MUST_DRAW = 1
    DEFUSE_INSERT = 2
    NOPE_WINDOW = 3
    FAVOR_GIVE = 4
    # Slot 5 was an unused SELECT_TARGET placeholder. Reusing it for the cat
    # triple's "name the card you want" step keeps len(GamePhase) == 7, so the
    # observation's phase one-hot (and everything laid out after it) does not
    # move. See ObservationEncoder's layout comment.
    CAT_TRIPLE_NAME = 5
    GAME_OVER = 6


@dataclass
class PlayerState:
    hand: list[CardType] = field(default_factory=list)
    alive: bool = True
    turns_remaining: int = 1

    def copy(self) -> PlayerState:
        return PlayerState(
            hand=list(self.hand),
            alive=self.alive,
            turns_remaining=self.turns_remaining,
        )


@dataclass
class PendingAction:
    """Tracks in-progress actions that need resolution."""
    action_type: str = ""  # e.g., "nope_window", "favor", "defuse_insert"
    source_player: int = -1
    target_player: int = -1
    card_played: Optional[CardType] = None
    # For nope chains
    original_action: Optional[PendingAction] = None
    nope_chain_depth: int = 0
    nope_active: bool = True  # Is the original action currently active?
    # For favor
    favor_card: Optional[CardType] = None
    # For cat combos
    combo_type: str = ""  # "pair", "triple", "five_different"
    requested_card: Optional[CardType] = None
    # Nope window tracking
    nope_players_asked: list[int] = field(default_factory=list)
    current_nope_player: int = -1

    def copy(self) -> PendingAction:
        return PendingAction(
            action_type=self.action_type,
            source_player=self.source_player,
            target_player=self.target_player,
            card_played=self.card_played,
            original_action=self.original_action.copy() if self.original_action else None,
            nope_chain_depth=self.nope_chain_depth,
            nope_active=self.nope_active,
            favor_card=self.favor_card,
            combo_type=self.combo_type,
            requested_card=self.requested_card,
            nope_players_asked=list(self.nope_players_asked),
            current_nope_player=self.current_nope_player,
        )


@dataclass
class GameState:
    """Complete game state - immutable operations return new states."""
    players: list[PlayerState] = field(default_factory=list)
    deck: Deck = field(default_factory=Deck)
    discard: list[CardType] = field(default_factory=list)
    current_player: int = 0
    phase: GamePhase = GamePhase.PLAY_CARDS
    pending_action: Optional[PendingAction] = None
    turn_direction: int = 1  # 1 = clockwise, -1 = counter-clockwise
    turn_number: int = 0
    max_turns: int = 500
    # The official rules put NO limit on a nope chain ("You can also play a Nope
    # on another Nope to negate it and create a Yup, and so on"); the supply of
    # Nope cards bounds it (5 in the base deck). This is a runaway guard only,
    # set above anything physically reachable so it never binds. It used to be
    # 3, which silently truncated legal chains.
    nope_max_depth: int = 64
    num_players: int = 2
    # Official 2022 base game only (no expansion cards, no five-different combo)
    base_game_only: bool = False
    # Known info from see-the-future (per player)
    known_top_cards: dict[int, list[CardType]] = field(default_factory=dict)

    @property
    def alive_players(self) -> list[int]:
        return [i for i, p in enumerate(self.players) if p.alive]

    @property
    def num_alive(self) -> int:
        return sum(1 for p in self.players if p.alive)

    @property
    def is_game_over(self) -> bool:
        return self.phase == GamePhase.GAME_OVER or self.num_alive <= 1

    @property
    def winner(self) -> Optional[int]:
        alive = self.alive_players
        if len(alive) == 1:
            return alive[0]
        return None

    def copy(self) -> GameState:
        return GameState(
            players=[p.copy() for p in self.players],
            deck=self.deck.copy(),
            discard=list(self.discard),
            current_player=self.current_player,
            phase=self.phase,
            pending_action=self.pending_action.copy() if self.pending_action else None,
            turn_direction=self.turn_direction,
            turn_number=self.turn_number,
            max_turns=self.max_turns,
            nope_max_depth=self.nope_max_depth,
            num_players=self.num_players,
            base_game_only=self.base_game_only,
            known_top_cards={k: list(v) for k, v in self.known_top_cards.items()},
        )

    def next_alive_player(self, from_player: Optional[int] = None) -> int:
        """Get the next alive player in turn order."""
        start = from_player if from_player is not None else self.current_player
        idx = start
        for _ in range(self.num_players):
            idx = (idx + self.turn_direction) % self.num_players
            if self.players[idx].alive:
                return idx
        return start  # Shouldn't happen unless game over
