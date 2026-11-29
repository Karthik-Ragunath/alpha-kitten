"""Move-level game logging: every action of every game, in plain text files.

Used by Phase 1 training (self-play episodes), Phase 2 training (league
games), inference/eval matches, and the Elo tournament, so any game from any
stage can be replayed move-by-move after the fact.

Format (one block per game, mirroring the style of the July analysis logs):

    === GAME 12345 | seed=987 | P0=super_agent P1=snapshot_10000 ===
    [P0 super_agent] Play SKIP
    [P1 snapshot_10000] Draw from top
    ...
    --- GAME 12345 OVER in 68 steps | winner=P0 super_agent ---

Files are chunked (default 1000 games per file) and named
<prefix>-games_<first>-<last>-<run timestamp>.log, e.g.
phase_1-ppo-games_0001000-0001999-20260922_101500.log, so a million-game
run produces ~1000 manageable files instead of a million tiny ones. Writes are buffered per game and
flushed atomically, so interleaved (vectorized) games stay contiguous.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.environment.action_space import (
    CAT_PAIR_START,
    CAT_TRIPLE_START,
    CAT_TRIPLE_END,
    DEFUSE_INSERT_START,
    DRAW_BOTTOM_IDX,
    DRAW_IDX,
    FAVOR_GIVE_START,
    FAVOR_START,
    FIVE_DIFF_START,
    FIVE_DIFF_END,
    NOPE_IDX,
    PASS_NOPE_IDX,
    REQUESTED_CARD_START,
    REQUESTED_CARD_END,
    SINGLE_ACTION_CARDS,
    SINGLE_ACTION_START,
    TARGETED_ATTACK_START,
)
from src.environment.cards import CardType


def action_to_readable(action_idx: int) -> str:
    """Convert a flat action index to a human-readable move description."""
    if action_idx == DRAW_IDX:
        return "Draw from top"
    if action_idx == DRAW_BOTTOM_IDX:
        return "Draw from bottom"
    if action_idx == NOPE_IDX:
        return "Play NOPE!"
    if action_idx == PASS_NOPE_IDX:
        return "Pass (no nope)"
    if SINGLE_ACTION_START <= action_idx < SINGLE_ACTION_START + len(SINGLE_ACTION_CARDS):
        card = SINGLE_ACTION_CARDS[action_idx - SINGLE_ACTION_START]
        return f"Play {card.name}"
    if TARGETED_ATTACK_START <= action_idx < TARGETED_ATTACK_START + 5:
        return f"Targeted Attack -> Player {action_idx - TARGETED_ATTACK_START}"
    if FAVOR_START <= action_idx < FAVOR_START + 5:
        return f"Play Favor -> Player {action_idx - FAVOR_START}"
    if CAT_PAIR_START <= action_idx < CAT_TRIPLE_START:
        return "Play Cat Pair combo"
    if CAT_TRIPLE_START <= action_idx < CAT_TRIPLE_END:
        return f"Play Cat Triple -> Player {(action_idx - CAT_TRIPLE_START) % 5}"
    if REQUESTED_CARD_START <= action_idx < REQUESTED_CARD_END:
        card = CardType(action_idx - REQUESTED_CARD_START)
        return f"Ask for {card.name} (cat triple)"
    if FIVE_DIFF_START <= action_idx < FIVE_DIFF_END:
        card = CardType(action_idx - FIVE_DIFF_START)
        return f"Play Five-Different -> take {card.name}"
    if DEFUSE_INSERT_START <= action_idx < DEFUSE_INSERT_START + 30:
        return f"Insert EK at slot {action_idx - DEFUSE_INSERT_START}"
    if FAVOR_GIVE_START <= action_idx < FAVOR_GIVE_START + 24:
        card = CardType(action_idx - FAVOR_GIVE_START)
        return f"Give {card.name} (favor)"
    return f"Action #{action_idx}"


class MoveLogger:
    """Chunked plain-text move logger.

    Args:
        log_dir: directory for chunk files (created if missing). If
            ``single_file`` is set, log_dir is treated as one file path.
        games_per_file: rotate to a new chunk after this many games.
        prefix: chunk filename prefix.
        single_file: write everything into one file (for evals/tournaments
            where volumes are small).
    """

    def __init__(
        self,
        log_dir: str | Path,
        games_per_file: int = 1000,
        prefix: str = "games",
        single_file: bool = False,
    ):
        from datetime import datetime
        self._single_file = single_file
        self._games_per_file = max(1, games_per_file)
        self._prefix = prefix
        self._run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._games_logged = 0
        self._fh = None
        self._current_chunk = -1
        if single_file:
            self._path = Path(log_dir)
            self._path.parent.mkdir(parents=True, exist_ok=True)
        else:
            self._dir = Path(log_dir)
            self._dir.mkdir(parents=True, exist_ok=True)

    def _ensure_file(self, game_no: int) -> None:
        if self._single_file:
            if self._fh is None:
                self._fh = open(self._path, "a", buffering=1)
            return
        chunk = (game_no // self._games_per_file) * self._games_per_file
        if chunk != self._current_chunk or self._fh is None:
            if self._fh is not None:
                self._fh.close()
            self._current_chunk = chunk
            chunk_end = chunk + self._games_per_file - 1
            path = self._dir / (
                f"{self._prefix}-games_{chunk:07d}-{chunk_end:07d}"
                f"-{self._run_stamp}.log"
            )
            self._fh = open(path, "a", buffering=1)

    def log_game(
        self,
        game_no: int,
        player_names: dict[int, str],
        trajectory: list[dict],
        winner_idx: Optional[int],
        seed: Optional[int] = None,
        total_steps: Optional[int] = None,
    ) -> None:
        """Write one finished game from its trajectory (buffered, atomic).

        trajectory steps need ``player_idx`` and ``action`` keys (the format
        produced by self-play, league play, and the vectorized collector).
        """
        names = {i: str(n) for i, n in player_names.items()}
        head_players = " ".join(f"P{i}={names[i]}" for i in sorted(names))
        seed_txt = f"seed={seed}" if seed is not None else "seed=?"
        lines = [f"=== GAME {game_no} | {seed_txt} | {head_players} ==="]
        for step in trajectory:
            p = step["player_idx"]
            name = names.get(p, f"player_{p}")
            lines.append(f"[P{p} {name}] {action_to_readable(int(step['action']))}")
        steps = total_steps if total_steps is not None else len(trajectory)
        if winner_idx is not None:
            outcome = f"winner=P{winner_idx} {names.get(winner_idx, '')}".rstrip()
        else:
            outcome = "DRAW (no winner)"
        lines.append(f"--- GAME {game_no} OVER in {steps} steps | {outcome} ---\n")

        self._ensure_file(game_no)
        self._fh.write("\n".join(lines) + "\n")
        self._games_logged += 1

    @property
    def games_logged(self) -> int:
        return self._games_logged

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
