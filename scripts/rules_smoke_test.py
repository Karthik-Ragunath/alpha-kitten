#!/usr/bin/env python3
"""Exhaustive 2-player rules smoke test for the official 2022 base game.

Runs several hundred hand-built scenarios covering every card, every hand
size from empty to full, both starting seats, multi-card turns, nope chains
of every parity, attack stacking, and the degenerate states (empty hands,
empty deck, death). Each scenario is checked two ways:

  1. INVARIANTS, after every single step: card conservation, Exploding
     Kitten conservation, a non-empty legal-action set, a live seat, no
     negative turn counters, no out-of-ruleset card in a hand, and the
     phase/pending consistency rules.

  2. An ORACLE, written independently of the engine from the printed card
     text. The oracle predicts the post-state (who holds what, who is
     seated, who owes how many turns) and is compared against what the
     engine actually did. Invariants alone cannot catch a rule that is
     implemented consistently but wrongly; the oracle can.

Writes two markdown reports:
    docs/environment-rules-smoke-test.md           every scenario + move log
    docs/environment-rules-smoke-test-findings.md  anything that failed

Usage:
    PYTHONPATH=. python scripts/rules_smoke_test.py [--fuzz 20000]
"""
from __future__ import annotations

import argparse
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from src.environment import action_space as A
from src.environment.action_space import ActionEncoder
from src.environment.cards import (
    BASE_GAME_CARD_TYPES, CardType, requestable_card_types,
)
from src.environment.game_engine import Action, ActionType, GameEngine
from src.environment.game_state import GamePhase, GameState
from src.utils.move_logger import action_to_readable

REPO = Path(__file__).resolve().parent.parent
ENC = ActionEncoder()

# Short aliases for scenario construction
EK, DEF, AT, SK, FA, SH, STF, NO = (
    CardType.EXPLODING_KITTEN, CardType.DEFUSE, CardType.ATTACK, CardType.SKIP,
    CardType.FAVOR, CardType.SHUFFLE, CardType.SEE_THE_FUTURE, CardType.NOPE,
)
TC, RC, BC, CM, HP = (
    CardType.TACO_CAT, CardType.RAINBOW_RALPHING_CAT, CardType.BEARD_CAT,
    CardType.CATTERMELON, CardType.HAIRY_POTATO_CAT,
)
# Harmless filler that never triggers a window or a steal
FILLER = [SH, STF, BC, CM, HP, RC, SH, STF]


# --------------------------------------------------------------------------
# invariants
# --------------------------------------------------------------------------

def total_cards(s: GameState) -> Counter:
    c = Counter(s.deck.cards) + Counter(s.discard)
    for p in s.players:
        c += Counter(p.hand)
    if s.phase == GamePhase.DEFUSE_INSERT:
        c[EK] += 1  # the drawn kitten exists only implicitly
    return c


def check_invariants(s: GameState, baseline: Counter, label: str) -> list[str]:
    bad = []
    now = total_cards(s)
    if now != baseline:
        diff = {k.name: now[k] - baseline[k]
                for k in set(now) | set(baseline) if now[k] != baseline[k]}
        bad.append(f"card conservation broken: {diff}")
    if now[EK] != s.num_players - 1:
        bad.append(f"kitten count {now[EK]}, expected {s.num_players - 1}")
    if not s.is_game_over:
        if not GameEngine.get_legal_actions(s):
            bad.append(f"no legal actions in phase {s.phase.name}")
        if not ENC.get_action_mask(s).any():
            bad.append(f"all-zero action mask in phase {s.phase.name}")
        if not s.players[s.current_player].alive:
            bad.append(f"seated player P{s.current_player} is dead")
    for i, p in enumerate(s.players):
        if p.turns_remaining < 0:
            bad.append(f"P{i} has negative turns_remaining {p.turns_remaining}")
        if any(c not in BASE_GAME_CARD_TYPES for c in p.hand):
            bad.append(f"P{i} holds a non-base card")
        if EK in p.hand:
            bad.append(f"P{i} is holding an Exploding Kitten")
    if s.deck.size < 0:
        bad.append("negative deck size")
    if s.phase == GamePhase.FAVOR_GIVE and not s.players[s.current_player].hand:
        bad.append("FAVOR_GIVE with an empty-handed giver")
    if s.phase == GamePhase.CAT_TRIPLE_NAME:
        if not s.pending_action or s.pending_action.combo_type != "triple":
            bad.append("CAT_TRIPLE_NAME without a pending triple")
    if s.phase == GamePhase.NOPE_WINDOW:
        if not s.pending_action:
            bad.append("NOPE_WINDOW without a pending action")
        elif NO not in s.players[s.current_player].hand:
            bad.append("polled a player who holds no Nope")
    return [f"[{label}] {b}" for b in bad]


# --------------------------------------------------------------------------
# scenario plumbing
# --------------------------------------------------------------------------

@dataclass
class Scenario:
    sid: str
    family: str
    desc: str
    p0: list
    p1: list
    start: int = 0
    turns0: int = 1
    turns1: int = 1
    deck_top: Optional[list] = None
    deck_size: Optional[int] = None   # truncate the deck body to this many
    deck_exact: Optional[list] = None  # set the deck to exactly these cards
    discard: Optional[list] = None     # seed the discard pile
    # script(state) -> list of Action, evaluated lazily so it can branch
    script: Callable[[GameState], list] = field(default=lambda s: [])
    # oracle(before, after, log) -> list of complaint strings
    oracle: Callable[[GameState, GameState, list], list] = field(
        default=lambda b, a, l: [])
    rule: str = ""


def build(sc: Scenario) -> GameState:
    s = GameEngine.create_initial_state(num_players=2, seed=1234,
                                        base_game_only=True)
    if sc.deck_exact is not None:
        s.deck._cards = list(sc.deck_exact)
        s.discard = list(sc.discard or [])
        s.players[0].hand = list(sc.p0)
        s.players[1].hand = list(sc.p1)
        s.players[0].turns_remaining = sc.turns0
        s.players[1].turns_remaining = sc.turns1
        s.phase, s.current_player, s.pending_action = (
            GamePhase.PLAY_CARDS, sc.start, None)
        return s
    # Strip the deck to a known safe body, then plant a chosen top.
    body = [c for c in s.deck.cards if c != EK]
    top = list(sc.deck_top or [])
    # Exactly one kitten must exist somewhere; park it at the bottom unless
    # the scenario explicitly plants it.
    if EK not in top:
        body = body + [EK]
    if sc.deck_size is not None:
        # Keep the planted top, trim the body, but never lose the kitten.
        keep = max(0, sc.deck_size - len(top))
        body = body[:keep]
        if EK not in top and EK not in body:
            body = (body[:-1] if body else []) + [EK]
    s.deck._cards = top + body
    s.players[0].hand = list(sc.p0)
    s.players[1].hand = list(sc.p1)
    s.players[0].turns_remaining = sc.turns0
    s.players[1].turns_remaining = sc.turns1
    s.phase, s.current_player, s.pending_action = GamePhase.PLAY_CARDS, sc.start, None
    return s


def fmt_hand(h) -> str:
    return "[" + ", ".join(c.name for c in h) + "]" if h else "[]"


def run(sc: Scenario) -> tuple[GameState, list, list]:
    """Returns (final_state, move_log_lines, problems)."""
    s = build(sc)
    before = s.copy()
    baseline = total_cards(s)
    log, problems = [], []
    log.append(f"start            | seat P{s.current_player} | owes {s.players[0].turns_remaining}/"
               f"{s.players[1].turns_remaining} | deck {s.deck.size} | {s.phase.name}")
    log.append(f"                 | P0 {fmt_hand(s.players[0].hand)}")
    log.append(f"                 | P1 {fmt_hand(s.players[1].hand)}")
    problems += check_invariants(s, baseline, "start")

    for n, a in enumerate(sc.script(s) if callable(sc.script) else sc.script):
        if a is None:
            continue
        idx = ENC.encode(a, s)
        legal = ENC.get_action_mask(s)
        was_legal = bool(legal[idx]) if 0 <= idx < A.NUM_ACTIONS else False
        s = GameEngine.step(s, a, random.Random(7))
        extra = ""
        if a.requested_card is not None:
            extra = f" ({a.requested_card.name})"
        elif a.target_player >= 0 and a.action_type in (
                ActionType.PLAY_FAVOR, ActionType.PLAY_CAT_PAIR,
                ActionType.PLAY_CAT_TRIPLE):
            extra = f" -> P{a.target_player}"
        elif a.favor_card is not None:
            extra = f" ({a.favor_card.name})"
        elif a.action_type == ActionType.DEFUSE_INSERT:
            extra = f" (slot {a.position})"
        log.append(
            f"P{a.player} {a.action_type.name.replace('PLAY_','')}{extra}".ljust(17)
            + f"| seat P{s.current_player} | owes {s.players[0].turns_remaining}/"
              f"{s.players[1].turns_remaining} | deck {s.deck.size} | {s.phase.name}"
            + ("" if was_legal else "   <-- NOT IN LEGAL SET"))
        log.append(f"                 | P0 {fmt_hand(s.players[0].hand)}")
        log.append(f"                 | P1 {fmt_hand(s.players[1].hand)}")
        problems += check_invariants(s, baseline, f"step {n+1}")

    problems += [f"[oracle] {p}" for p in sc.oracle(before, s, log)]

    # Every scenario must still be playable to completion.
    t0, rng = s.turn_number, random.Random(11)
    walk = s
    for _ in range(3000):
        if walk.is_game_over:
            break
        acts = GameEngine.get_legal_actions(walk)
        if not acts:
            problems.append("[rollout] deadlocked: no legal actions")
            break
        walk = GameEngine.step(walk, rng.choice(acts), rng)
    else:
        if walk.turn_number <= t0:
            problems.append("[rollout] turn_number frozen (deadlock signature)")
    return s, log, problems


# --------------------------------------------------------------------------
# nope-window helper: drive a window with an explicit plan
# --------------------------------------------------------------------------

def drive_window(s: GameState, plan: list) -> list:
    """plan is a list of bools: nope (True) or pass (False), consumed in
    poll order. Returns the Actions. Re-simulates so the plan can branch."""
    out, cur, i = [], s, 0
    guard = 0
    while cur.phase == GamePhase.NOPE_WINDOW and guard < 40:
        p = cur.current_player
        want = plan[i] if i < len(plan) else False
        i += 1
        can = NO in cur.players[p].hand
        act = Action(ActionType.PLAY_NOPE if (want and can) else ActionType.PASS_NOPE,
                     player=p)
        out.append(act)
        cur = GameEngine.step(cur, act, random.Random(7))
        guard += 1
    return out


def nopes_actually_played(p0_nopes: int, p1_nopes: int, plan: list,
                          source: int) -> int:
    """Independent model of how many nopes a plan really gets to play:
    the two seats alternate, starting with the non-source seat, and each
    needs a Nope card in hand."""
    supply = {0: p0_nopes, 1: p1_nopes}
    seat, played, i = 1 - source, 0, 0
    while i < len(plan):
        if not plan[i]:
            break           # someone declined -> chain over
        if supply[seat] <= 0:
            break           # out of Nopes -> chain over
        supply[seat] -= 1
        played += 1
        seat = 1 - seat
        i += 1
    return played


def remove_n(hand: list, card: CardType, n: int) -> list:
    out = list(hand)
    for _ in range(n):
        if card in out:
            out.remove(card)
    return out


def split_nopes(n: int, source: int) -> tuple[int, int]:
    """Of n nopes played, how many came from the source and how many from
    the other seat. Poll order starts with the non-source seat."""
    other = (n + 1) // 2
    src = n // 2
    return (src, other) if source == 0 else (src, other)


# --------------------------------------------------------------------------
# oracles, written from the printed card text
# --------------------------------------------------------------------------

def steal_oracle(kind: str, plan: list, source: int, named=None, n_cards: int = 1):
    """kind in {favor, pair, triple}. Predicts whether a card moves."""
    def f(before, after, log):
        bad = []
        tgt = 1 - source
        n = nopes_actually_played(before.players[0].hand.count(NO),
                                  before.players[1].hand.count(NO), plan, source)
        src_nopes, tgt_nopes = split_nopes(n, source)
        tgt_at_res = remove_n(before.players[tgt].hand, NO, tgt_nopes)
        resolved = (n % 2 == 0)

        if kind == "favor":
            steal = resolved and len(tgt_at_res) > 0
        elif kind == "pair":
            steal = resolved and len(tgt_at_res) > 0
        else:
            steal = resolved and named in tgt_at_res

        exp_src = len(before.players[source].hand) - n_cards - src_nopes + (1 if steal else 0)
        exp_tgt = len(before.players[tgt].hand) - tgt_nopes - (1 if steal else 0)
        got_src = len(after.players[source].hand)
        got_tgt = len(after.players[tgt].hand)
        if got_src != exp_src:
            bad.append(f"source hand {got_src}, oracle says {exp_src} "
                       f"(nopes={n}, steal={steal})")
        if got_tgt != exp_tgt:
            bad.append(f"target hand {got_tgt}, oracle says {exp_tgt} "
                       f"(nopes={n}, steal={steal})")
        if after.discard.count(NO) - before.discard.count(NO) != n:
            bad.append(f"{after.discard.count(NO) - before.discard.count(NO)} "
                       f"nopes discarded, oracle says {n}")
        if kind == "triple" and named is not None:
            # Check the TARGET lost it, not that the source gained it: when
            # the named card is the same type as the cats being burned, the
            # source's own count goes down even on a successful steal.
            exp = tgt_at_res.count(named) - (1 if steal else 0)
            got = after.players[tgt].hand.count(named)
            if got != exp:
                bad.append(f"target holds {got}x {named.name}, oracle says {exp} "
                           f"(steal={steal})")
        if not after.is_game_over:
            if after.current_player != source:
                bad.append(f"seat P{after.current_player}, oracle says P{source} "
                           f"(a steal never ends your turn)")
            if after.phase != GamePhase.PLAY_CARDS:
                bad.append(f"phase {after.phase.name}, oracle says PLAY_CARDS")
        # a steal must never touch the deck
        if after.deck.size != before.deck.size:
            bad.append(f"deck moved {before.deck.size} -> {after.deck.size}")
        return bad
    return f


def attack_oracle(plan: list, source: int):
    def f(before, after, log):
        bad = []
        tgt = 1 - source
        n = nopes_actually_played(before.players[0].hand.count(NO),
                                  before.players[1].hand.count(NO), plan, source)
        resolved = (n % 2 == 0)
        src_owed = before.players[source].turns_remaining
        if resolved:
            exp_tgt_turns = 2 if src_owed <= 1 else src_owed + 2
            exp_src_turns, exp_seat = 0, tgt
        else:
            exp_tgt_turns = before.players[tgt].turns_remaining
            exp_src_turns, exp_seat = src_owed, source
        if after.players[tgt].turns_remaining != exp_tgt_turns:
            bad.append(f"victim owes {after.players[tgt].turns_remaining}, "
                       f"oracle says {exp_tgt_turns} (nopes={n})")
        if after.players[source].turns_remaining != exp_src_turns:
            bad.append(f"attacker owes {after.players[source].turns_remaining}, "
                       f"oracle says {exp_src_turns}")
        if after.current_player != exp_seat:
            bad.append(f"seat P{after.current_player}, oracle says P{exp_seat}")
        if after.deck.size != before.deck.size:
            bad.append("attack touched the deck (it must not: no draw)")
        return bad
    return f


def skip_oracle(plan: list, source: int):
    def f(before, after, log):
        bad = []
        tgt = 1 - source
        n = nopes_actually_played(before.players[0].hand.count(NO),
                                  before.players[1].hand.count(NO), plan, source)
        resolved = (n % 2 == 0)
        owed = before.players[source].turns_remaining
        if not resolved:
            exp_seat, exp_src = source, owed
        elif owed - 1 > 0:
            exp_seat, exp_src = source, owed - 1   # clears ONE turn only
        else:
            exp_seat, exp_src = tgt, 0
        if after.current_player != exp_seat:
            bad.append(f"seat P{after.current_player}, oracle says P{exp_seat} "
                       f"(owed {owed}, nopes {n})")
        if after.players[source].turns_remaining != exp_src:
            bad.append(f"source owes {after.players[source].turns_remaining}, "
                       f"oracle says {exp_src}")
        if after.deck.size != before.deck.size:
            bad.append("skip touched the deck (it must not: no draw)")
        return bad
    return f


def no_op_oracle(source: int, cards_spent: int, deck_same: bool = True):
    """For Shuffle / See The Future: turn continues, deck size unchanged."""
    def f(before, after, log):
        bad = []
        if after.current_player != source:
            bad.append(f"seat P{after.current_player}, oracle says P{source} "
                       f"(this card does not end your turn)")
        if after.phase != GamePhase.PLAY_CARDS:
            bad.append(f"phase {after.phase.name}, oracle says PLAY_CARDS")
        if deck_same and after.deck.size != before.deck.size:
            bad.append(f"deck size changed {before.deck.size} -> {after.deck.size}")
        if Counter(after.deck.cards) != Counter(before.deck.cards):
            bad.append("deck multiset changed (shuffle must only reorder)")
        return bad
    return f


# --------------------------------------------------------------------------
# scenario families
# --------------------------------------------------------------------------

def pad(core: list, size: int) -> list:
    out = list(core)
    i = 0
    while len(out) < size:
        out.append(FILLER[i % len(FILLER)])
        i += 1
    return out


def nope_split_for(plan_len: int) -> tuple[int, int]:
    """(source needs, other needs) to make a plan of this length happen."""
    return plan_len // 2, (plan_len + 1) // 2


def play_then_window(build_play, plan, after_resolve=None):
    """Generic script: one play, drive the nope window, optional follow-up."""
    def f(s):
        acts, cur = [], s
        a = build_play(cur)
        acts.append(a)
        cur = GameEngine.step(cur, a, random.Random(7))
        for x in drive_window(cur, plan):
            acts.append(x)
            cur = GameEngine.step(cur, x, random.Random(7))
        if after_resolve:
            extra = after_resolve(cur)
            for x in extra:
                acts.append(x)
                cur = GameEngine.step(cur, x, random.Random(7))
        return acts
    return f


def give_first_card(cur):
    if cur.phase == GamePhase.FAVOR_GIVE:
        return [Action(ActionType.FAVOR_GIVE, player=cur.current_player,
                       favor_card=cur.players[cur.current_player].hand[0])]
    return []


def name_card(named):
    def f(cur):
        if cur.phase == GamePhase.CAT_TRIPLE_NAME:
            return [Action(ActionType.CAT_TRIPLE_NAME, player=cur.current_player,
                           requested_card=named)]
        return []
    return f


def triple_script(named, plan, src):
    """3 cats -> name a card -> nope window -> resolve."""
    def f(s):
        acts, cur = [], s
        a = Action(ActionType.PLAY_CAT_TRIPLE, player=src, target_player=1 - src,
                   cat_cards=[TC, TC, TC])
        acts.append(a); cur = GameEngine.step(cur, a, random.Random(7))
        for x in name_card(named)(cur):
            acts.append(x); cur = GameEngine.step(cur, x, random.Random(7))
        for x in drive_window(cur, plan):
            acts.append(x); cur = GameEngine.step(cur, x, random.Random(7))
        return acts
    return f


PLANS = {0: [], 1: [True], 2: [True, True], 3: [True] * 3, 4: [True] * 4}


def scenarios() -> list:
    out = []

    # ---- F1: cards that do NOT end your turn --------------------------
    for src in (0, 1):
        for card, at in ((SH, ActionType.PLAY_SHUFFLE),
                         (STF, ActionType.PLAY_SEE_THE_FUTURE)):
            for hs in (1, 2, 3, 8):
                for ohs in (0, 1, 5):
                    out.append(Scenario(
                        sid=f"F1-{card.name}-src{src}-h{hs}-o{ohs}",
                        family="F1 non-terminal cards",
                        desc=f"P{src} plays {card.name} with {hs} card(s) in hand, "
                             f"opponent holds {ohs}",
                        p0=pad([card], hs) if src == 0 else pad([], ohs),
                        p1=pad([card], hs) if src == 1 else pad([], ohs),
                        start=src,
                        script=play_then_window(
                            lambda s, _at=at: Action(_at, player=s.current_player), []),
                        oracle=no_op_oracle(src, 1),
                        rule="Neither card says 'end your turn', so play continues.",
                    ))

    # ---- F2: Favor x nope parity x target hand size -------------------
    for src in (0, 1):
        for k, plan in PLANS.items():
            sn, on = nope_split_for(k)
            for tsize in (0, 1, 2, 3, 5):
                if tsize < on:
                    continue          # target cannot supply that many nopes
                src_hand = pad([FA] + [NO] * sn, max(1 + sn, 2))
                tgt_hand = pad([NO] * on, tsize)
                out.append(Scenario(
                    sid=f"F2-favor-src{src}-nopes{k}-t{tsize}",
                    family="F2 Favor",
                    desc=f"P{src} plays FAVOR into a {k}-nope chain; target holds "
                         f"{tsize} card(s)",
                    p0=src_hand if src == 0 else tgt_hand,
                    p1=src_hand if src == 1 else tgt_hand,
                    start=src,
                    script=play_then_window(
                        lambda s, _src=src: Action(ActionType.PLAY_FAVOR,
                                                   player=_src, target_player=1 - _src),
                        plan, give_first_card),
                    oracle=steal_oracle("favor", plan, src, n_cards=1),
                    rule="Force any other player to give you 1 card. Odd nopes "
                         "cancel; an empty-handed target gives nothing.",
                ))

    # ---- F3: Cat pair x nope parity x target hand size ----------------
    for src in (0, 1):
        for k, plan in PLANS.items():
            sn, on = nope_split_for(k)
            for tsize in (0, 1, 2, 5):
                if tsize < on:
                    continue
                src_hand = pad([TC, TC] + [NO] * sn, 2 + sn)
                tgt_hand = pad([NO] * on, tsize)
                out.append(Scenario(
                    sid=f"F3-pair-src{src}-nopes{k}-t{tsize}",
                    family="F3 Cat pair",
                    desc=f"P{src} plays a cat PAIR into a {k}-nope chain; target "
                         f"holds {tsize} card(s)",
                    p0=src_hand if src == 0 else tgt_hand,
                    p1=src_hand if src == 1 else tgt_hand,
                    start=src,
                    script=play_then_window(
                        lambda s, _src=src: Action(ActionType.PLAY_CAT_PAIR,
                                                   player=_src, target_player=1 - _src,
                                                   cat_cards=[TC, TC]), plan),
                    oracle=steal_oracle("pair", plan, src, n_cards=2),
                    rule="Two matching cats steal 1 RANDOM card. Nothing to steal "
                         "from an empty hand.",
                ))

    # ---- F4: Cat triple, named card present vs absent -----------------
    for src in (0, 1):
        for k, plan in {0: [], 1: [True], 2: [True, True]}.items():
            sn, on = nope_split_for(k)
            for present in (True, False):
                for tsize in (1, 2, 5):
                    if tsize < on + (1 if present else 0):
                        continue
                    named = DEF
                    core = [NO] * on + ([named] if present else [SK])
                    tgt_hand = pad(core, max(tsize, len(core)))
                    if not present:
                        tgt_hand = [c for c in tgt_hand if c != named]
                    src_hand = pad([TC, TC, TC] + [NO] * sn, 3 + sn)
                    out.append(Scenario(
                        sid=f"F4-triple-src{src}-nopes{k}-"
                            f"{'hit' if present else 'miss'}-t{tsize}",
                        family="F4 Cat triple",
                        desc=f"P{src} plays a cat TRIPLE naming {named.name} "
                             f"({'target has it' if present else 'target does NOT have it'}), "
                             f"{k}-nope chain, target holds {len(tgt_hand)}",
                        p0=src_hand if src == 0 else tgt_hand,
                        p1=src_hand if src == 1 else tgt_hand,
                        start=src,
                        script=triple_script(named, plan, src),
                        oracle=steal_oracle("triple", plan, src, named=named, n_cards=3),
                        rule="Name the card you want. If they have it you take it. "
                             "If not, you get nothing.",
                    ))

    # ---- F5: Attack, fresh and stacked --------------------------------
    for src in (0, 1):
        for owed in (1, 2, 4, 6):
            for k, plan in {0: [], 1: [True], 2: [True, True]}.items():
                sn, on = nope_split_for(k)
                src_hand = pad([AT] + [NO] * sn, 1 + sn)
                tgt_hand = pad([NO] * on, max(on, 1))
                out.append(Scenario(
                    sid=f"F5-attack-src{src}-owed{owed}-nopes{k}",
                    family="F5 Attack / stacking",
                    desc=f"P{src} plays ATTACK while owing {owed} turn(s), "
                         f"{k}-nope chain",
                    p0=src_hand if src == 0 else tgt_hand,
                    p1=src_hand if src == 1 else tgt_hand,
                    start=src,
                    turns0=owed if src == 0 else 1,
                    turns1=owed if src == 1 else 1,
                    script=play_then_window(
                        lambda s, _src=src: Action(ActionType.PLAY_ATTACK, player=_src),
                        plan),
                    oracle=attack_oracle(plan, src),
                    rule="End your turn(s) without drawing; victim takes 2, or your "
                         "remaining turns + 2 if you were already under attack.",
                ))

    # ---- F6: Skip, plain and as a defence -----------------------------
    for src in (0, 1):
        for owed in (1, 2, 3, 4):
            for k, plan in {0: [], 1: [True], 2: [True, True]}.items():
                sn, on = nope_split_for(k)
                src_hand = pad([SK] + [NO] * sn, 1 + sn)
                tgt_hand = pad([NO] * on, max(on, 1))
                out.append(Scenario(
                    sid=f"F6-skip-src{src}-owed{owed}-nopes{k}",
                    family="F6 Skip",
                    desc=f"P{src} plays SKIP while owing {owed} turn(s), "
                         f"{k}-nope chain",
                    p0=src_hand if src == 0 else tgt_hand,
                    p1=src_hand if src == 1 else tgt_hand,
                    start=src,
                    turns0=owed if src == 0 else 1,
                    turns1=owed if src == 1 else 1,
                    script=play_then_window(
                        lambda s, _src=src: Action(ActionType.PLAY_SKIP, player=_src),
                        plan),
                    oracle=skip_oracle(plan, src),
                    rule="Immediately end your turn without drawing. As a defence "
                         "to an Attack it ends only 1 of the turns.",
                ))
    return out


def extra_scenarios() -> list:
    out = []

    # ---- F7: Defuse, insert depth, under attack ----------------------
    for src in (0, 1):
        for owed in (1, 2, 3):
            for slot in (0, 5, 29):
                def mk(s, _slot=slot):
                    return [Action(ActionType.DEFUSE_INSERT,
                                   player=s.current_player, position=_slot)]
                def orc(before, after, log, _src=src, _owed=owed):
                    bad = []
                    exp_seat = _src if _owed - 1 > 0 else 1 - _src
                    exp_owed = _owed - 1 if _owed - 1 > 0 else 0
                    if after.current_player != exp_seat:
                        bad.append(f"seat P{after.current_player}, oracle says P{exp_seat}")
                    if after.players[_src].turns_remaining != exp_owed:
                        bad.append(f"owes {after.players[_src].turns_remaining}, "
                                   f"oracle says {exp_owed} (defuse burns ONE turn)")
                    if after.deck.cards.count(EK) != 1:
                        bad.append("kitten was not returned to the deck")
                    if DEF in after.players[_src].hand and \
                            before.players[_src].hand.count(DEF) == 1:
                        bad.append("Defuse was not spent")
                    return bad
                out.append(Scenario(
                    sid=f"F7-defuse-src{src}-owed{owed}-slot{slot}",
                    family="F7 Defuse",
                    desc=f"P{src} draws the kitten while owing {owed} turn(s) and "
                         f"buries it at slot {slot}",
                    p0=pad([DEF], 3) if src == 0 else pad([], 2),
                    p1=pad([DEF], 3) if src == 1 else pad([], 2),
                    start=src, deck_top=[EK],
                    turns0=owed if src == 0 else 1,
                    turns1=owed if src == 1 else 1,
                    script=lambda s, _mk=mk: (
                        [Action(ActionType.DRAW, player=s.current_player)]
                        + _mk(GameEngine.step(s, Action(ActionType.DRAW,
                              player=s.current_player), random.Random(7)))),
                    oracle=orc,
                    rule="Play Defuse instead of dying, then secretly reinsert the "
                         "kitten anywhere. Under attack this ends only one turn.",
                ))

    # ---- F8: empty hands ---------------------------------------------
    for src in (0, 1):
        for other in (0, 1, 3):
            def orc(before, after, log, _src=src):
                bad = []
                if after.current_player == _src and not after.is_game_over:
                    bad.append("seat did not pass after the forced draw")
                if after.deck.size != before.deck.size - 1:
                    bad.append("the forced draw did not take a card")
                return bad
            out.append(Scenario(
                sid=f"F8-emptyhand-src{src}-other{other}",
                family="F8 Empty hand",
                desc=f"P{src} starts its turn with NO cards; opponent holds {other}",
                p0=[] if src == 0 else pad([], other),
                p1=[] if src == 1 else pad([], other),
                start=src,
                script=lambda s: [Action(ActionType.DRAW, player=s.current_player)],
                oracle=orc,
                rule="No special action. Keep playing: you draw at least 1 card "
                     "on your next turn. With no Skip/Attack the draw is forced.",
            ))

    # both empty
    out.append(Scenario(
        sid="F8-emptyhand-both", family="F8 Empty hand",
        desc="BOTH players empty-handed (the aftermath of a Favor nope war)",
        p0=[], p1=[], start=0,
        script=lambda s: [Action(ActionType.DRAW, player=0)],
        oracle=lambda b, a, l: ([] if a.current_player == 1 else ["seat did not pass"]),
        rule="An empty hand is a legal state for both seats at once.",
    ))

    # ---- F9: genuinely empty / nearly empty deck ---------------------
    # The kitten lives in the DISCARD here, so the deck really can be empty
    # while the one-kitten invariant still holds.
    for n, label in ((0, "completely empty"), (1, "one card"), (2, "two cards")):
        for src in (0, 1):
            def orc(before, after, log, _n=n, _src=src):
                bad = []
                if _n == 0:
                    if after.deck.size != 0:
                        bad.append(f"deck {after.deck.size}, oracle says 0")
                    if len(after.players[_src].hand) != len(before.players[_src].hand):
                        bad.append("a card appeared from an empty deck")
                else:
                    if after.deck.size != _n - 1:
                        bad.append(f"deck {after.deck.size}, oracle says {_n - 1}")
                    if len(after.players[_src].hand) != len(before.players[_src].hand) + 1:
                        bad.append("the drawn card did not land in hand")
                if after.current_player == _src and not after.is_game_over:
                    bad.append("seat did not pass after the draw")
                return bad
            out.append(Scenario(
                sid=f"F9-deck{n}-src{src}", family="F9 Deck exhaustion",
                desc=f"P{src} must draw with the draw pile {label} "
                     f"(the kitten is already in the discard)",
                p0=pad([], 2), p1=pad([], 2), start=src,
                deck_exact=[SH, STF][:n], discard=[EK, SK],
                script=lambda s: [Action(ActionType.DRAW, player=s.current_player)],
                oracle=orc,
                rule="You cannot truly run out in a real game (enough kittens are "
                     "inserted that someone dies first), but the engine must not "
                     "crash or deadlock if it happens.",
            ))

    # ---- F10: multi-card turns ---------------------------------------
    combos = [
        ("STF then SHUFFLE then SKIP", [STF, SH, SK],
         [ActionType.PLAY_SEE_THE_FUTURE, ActionType.PLAY_SHUFFLE, ActionType.PLAY_SKIP]),
        ("STF then FAVOR then DRAW", [STF, FA],
         [ActionType.PLAY_SEE_THE_FUTURE, ActionType.PLAY_FAVOR, ActionType.DRAW]),
        ("SHUFFLE then SHUFFLE then ATTACK", [SH, SH, AT],
         [ActionType.PLAY_SHUFFLE, ActionType.PLAY_SHUFFLE, ActionType.PLAY_ATTACK]),
        ("cat PAIR then cat PAIR then SKIP", [TC, TC, CM, CM, SK],
         [ActionType.PLAY_CAT_PAIR, ActionType.PLAY_CAT_PAIR, ActionType.PLAY_SKIP]),
    ]
    for src in (0, 1):
        for ci, (name, hand, seq) in enumerate(combos):
            def mk(s, _seq=seq, _src=src):
                acts, cur = [], s
                for at in _seq:
                    if cur.phase == GamePhase.NOPE_WINDOW:
                        for x in drive_window(cur, []):
                            acts.append(x); cur = GameEngine.step(cur, x, random.Random(7))
                    kw = {}
                    if at in (ActionType.PLAY_FAVOR, ActionType.PLAY_CAT_PAIR):
                        kw["target_player"] = 1 - _src
                    if at == ActionType.PLAY_CAT_PAIR:
                        cats = [c for c in (TC, CM)
                                if cur.players[_src].hand.count(c) >= 2]
                        if not cats:
                            continue
                        kw["cat_cards"] = [cats[0], cats[0]]
                    a = Action(at, player=_src, **kw)
                    acts.append(a); cur = GameEngine.step(cur, a, random.Random(7))
                    for x in drive_window(cur, []):
                        acts.append(x); cur = GameEngine.step(cur, x, random.Random(7))
                    if cur.phase == GamePhase.FAVOR_GIVE:
                        g = give_first_card(cur)[0]
                        acts.append(g); cur = GameEngine.step(cur, g, random.Random(7))
                return acts
            def orc(before, after, log, _src=src):
                return [] if after.current_player == 1 - _src else \
                       [f"turn never ended: still seated at P{after.current_player}"]
            out.append(Scenario(
                sid=f"F10-multi-src{src}-c{ci}-{len(seq)}plays",
                family="F10 Multi-card turns",
                desc=f"P{src} plays several cards in ONE turn: {name}",
                p0=pad(hand, len(hand) + 1) if src == 0 else pad([], 4),
                p1=pad(hand, len(hand) + 1) if src == 1 else pad([], 4),
                start=src, script=mk, oracle=orc,
                rule="Play as many cards as you'd like, then end the turn.",
            ))

    # ---- F11: death --------------------------------------------------
    for src in (0, 1):
        def orc(before, after, log, _src=src):
            bad = []
            if not after.is_game_over:
                bad.append("game did not end when the only opponent died")
            if after.players[_src].alive:
                bad.append("player survived without a Defuse")
            if after.players[_src].hand:
                bad.append("dead player kept their hand")
            return bad
        out.append(Scenario(
            sid=f"F11-death-src{src}", family="F11 Death",
            desc=f"P{src} draws the kitten holding NO Defuse",
            p0=pad([SK], 3) if src == 0 else pad([], 2),
            p1=pad([SK], 3) if src == 1 else pad([], 2),
            start=src, deck_top=[EK],
            script=lambda s: [Action(ActionType.DRAW, player=s.current_player)],
            oracle=orc,
            rule="Unless you have a Defuse you're dead. Discard all of your cards.",
        ))

    # ---- F12: plain draws over every hand size -----------------------
    for src in (0, 1):
        for hs in (0, 1, 2, 3, 8):
            def orc(before, after, log, _src=src):
                bad = []
                if after.current_player != 1 - _src:
                    bad.append("seat did not pass")
                if len(after.players[_src].hand) != len(before.players[_src].hand) + 1:
                    bad.append("the drawn card did not land in hand")
                if after.deck.size != before.deck.size - 1:
                    bad.append("deck did not shrink by exactly 1")
                return bad
            out.append(Scenario(
                sid=f"F12-draw-src{src}-h{hs}", family="F12 Draw",
                desc=f"P{src} ends its turn by drawing, holding {hs} card(s)",
                p0=pad([], hs) if src == 0 else pad([], 2),
                p1=pad([], hs) if src == 1 else pad([], 2),
                start=src, deck_top=[SH],
                script=lambda s: [Action(ActionType.DRAW, player=s.current_player)],
                oracle=orc,
                rule="END YOUR TURN by drawing a card.",
            ))

    # ---- F13: cat triple naming EVERY nameable card ------------------
    for named in requestable_card_types(True):
        for present in (True, False):
            tgt_core = [named, SH] if present else [SK, SH]
            if not present and named in (SK, SH):
                tgt_core = [BC, CM]
            out.append(Scenario(
                sid=f"F13-triple-name-{named.name}-{'hit' if present else 'miss'}",
                family="F13 Cat triple: every nameable card",
                desc=f"Cat TRIPLE naming {named.name}; target "
                     f"{'holds it' if present else 'does NOT hold it'}",
                p0=[TC, TC, TC], p1=list(tgt_core), start=0,
                script=triple_script(named, [], 0),
                oracle=steal_oracle("triple", [], 0, named=named, n_cards=3),
                rule="The named card is a BLIND guess over the whole ruleset, not "
                     "a pick from the target's actual hand.",
            ))

    # ---- F14: long nope chains, every parity up to 6 -----------------
    for src in (0, 1):
        for k in range(7):
            sn, on = nope_split_for(k)
            out.append(Scenario(
                sid=f"F14-chain{k}-src{src}",
                family="F14 Long nope chains",
                desc=f"P{src} plays FAVOR into a {k}-nope chain "
                     f"({'even: it lands' if k % 2 == 0 else 'odd: cancelled'})",
                p0=([FA] + [NO] * sn) if src == 0 else ([NO] * on + [SK, SH]),
                p1=([FA] + [NO] * sn) if src == 1 else ([NO] * on + [SK, SH]),
                start=src,
                script=play_then_window(
                    lambda s, _src=src: Action(ActionType.PLAY_FAVOR, player=_src,
                                               target_player=1 - _src),
                    PLANS.get(k, [True] * k), give_first_card),
                oracle=steal_oracle("favor", [True] * k, src, n_cards=1),
                rule="A Nope on a Nope makes a Yup, and so on. Odd cancels, even "
                     "lands. The only limit is the supply of Nope cards.",
            ))

    # ---- F15: source hand size varied for Favor and cat pair ---------
    for src in (0, 1):
        for shs in (1, 2, 3, 5, 8):
            for ths in (1, 3, 8):
                out.append(Scenario(
                    sid=f"F15-favor-src{src}-s{shs}-t{ths}",
                    family="F15 Hand-size sweep",
                    desc=f"P{src} plays FAVOR holding {shs} card(s) against an "
                         f"opponent holding {ths}",
                    p0=pad([FA], shs) if src == 0 else pad([], ths),
                    p1=pad([FA], shs) if src == 1 else pad([], ths),
                    start=src,
                    script=play_then_window(
                        lambda s, _src=src: Action(ActionType.PLAY_FAVOR, player=_src,
                                                   target_player=1 - _src),
                        [], give_first_card),
                    oracle=steal_oracle("favor", [], src, n_cards=1),
                    rule="Hand size changes nothing about how Favor resolves.",
                ))
                out.append(Scenario(
                    sid=f"F15-pair-src{src}-s{shs}-t{ths}",
                    family="F15 Hand-size sweep",
                    desc=f"P{src} plays a cat PAIR holding {max(shs, 2)} card(s) "
                         f"against an opponent holding {ths}",
                    p0=pad([TC, TC], shs) if src == 0 else pad([], ths),
                    p1=pad([TC, TC], shs) if src == 1 else pad([], ths),
                    start=src,
                    script=play_then_window(
                        lambda s, _src=src: Action(ActionType.PLAY_CAT_PAIR,
                                                   player=_src, target_player=1 - _src,
                                                   cat_cards=[TC, TC]), []),
                    oracle=steal_oracle("pair", [], src, n_cards=2),
                    rule="Hand size changes nothing about how a cat pair resolves.",
                ))

    # ---- F16: information handling (See The Future / Shuffle) --------
    for src in (0, 1):
        def stf_orc(before, after, log, _src=src):
            bad = []
            known = after.known_top_cards.get(_src)
            if not known:
                bad.append("See The Future stored nothing")
            elif list(known) != list(after.deck.cards[:len(known)]):
                bad.append(f"peeked {[c.name for c in known]} but the deck top is "
                           f"{[c.name for c in after.deck.cards[:len(known)]]}")
            if len(known or []) != 3:
                bad.append(f"peeked {len(known or [])} cards, the card says 3")
            if 1 - _src in after.known_top_cards:
                bad.append("the opponent also learned the top of the deck")
            return bad
        out.append(Scenario(
            sid=f"F16-stf-src{src}", family="F16 Information handling",
            desc=f"P{src} plays SEE THE FUTURE and must privately learn the top 3",
            p0=[STF, SH] if src == 0 else [BC, CM], p1=[STF, SH] if src == 1 else [BC, CM],
            start=src,
            script=play_then_window(
                lambda s: Action(ActionType.PLAY_SEE_THE_FUTURE,
                                 player=s.current_player), []),
            oracle=stf_orc,
            rule="Peek at the top 3 cards and put them back in the same order. "
                 "Don't show the cards to the other players.",
        ))

        def shuf_orc(before, after, log, _src=src):
            bad = []
            if after.known_top_cards:
                bad.append("Shuffle did not invalidate See The Future knowledge")
            if Counter(after.deck.cards) != Counter(before.deck.cards):
                bad.append("Shuffle changed the deck contents, not just the order")
            return bad
        out.append(Scenario(
            sid=f"F16-stf-then-shuffle-src{src}", family="F16 Information handling",
            desc=f"P{src} peeks, then shuffles: the peek must become worthless",
            p0=[STF, SH] if src == 0 else [BC, CM], p1=[STF, SH] if src == 1 else [BC, CM],
            start=src,
            script=lambda s, _src=src: [
                Action(ActionType.PLAY_SEE_THE_FUTURE, player=_src),
                Action(ActionType.PLAY_SHUFFLE, player=_src)],
            oracle=shuf_orc,
            rule="Shuffle the Draw Pile without viewing the cards.",
        ))

        def draw_known_orc(before, after, log, _src=src):
            top = before.deck.cards[0]
            if after.players[_src].hand.count(top) <= before.players[_src].hand.count(top):
                return [f"peeked {top.name} on top but drew something else"]
            return []
        out.append(Scenario(
            sid=f"F16-peek-then-draw-src{src}", family="F16 Information handling",
            desc=f"P{src} peeks then draws: the card drawn must be the card seen",
            p0=[STF] if src == 0 else [BC], p1=[STF] if src == 1 else [BC],
            start=src, deck_top=[SK, FA, AT],
            script=lambda s, _src=src: [
                Action(ActionType.PLAY_SEE_THE_FUTURE, player=_src),
                Action(ActionType.DRAW, player=_src)],
            oracle=draw_known_orc,
            rule="Put them back in the SAME ORDER: the peek must be truthful.",
        ))


    # ---- F17: REAL attack wars (compositional, not hand-set counters) ----
    # F5 sets turns_remaining by hand and plays ONE attack, which assumes the
    # accumulation the engine is supposed to compute. These play the actual
    # bounce sequence and check the running total at every hop.
    SAFE = [SH, STF, BC, CM, HP, RC] * 4

    def war_oracle(kinds, src):
        """Independent model of the turn ledger over a whole exchange."""
        def f(before, after, log):
            owed, seat = {0: 1, 1: 1}, src
            for kind in kinds:
                if kind == "attack":
                    t = 1 - seat
                    owed[t] = 2 if owed[seat] <= 1 else owed[seat] + 2
                    owed[seat] = 0
                    seat = t
                else:                       # draw or skip: clears ONE turn
                    owed[seat] -= 1
                    if owed[seat] <= 0:
                        owed[seat] = 0
                        seat = 1 - seat
                        owed[seat] = max(1, owed[seat])
            bad = []
            got = (after.players[0].turns_remaining, after.players[1].turns_remaining)
            if after.current_player != seat:
                bad.append(f"seat P{after.current_player}, oracle says P{seat}")
            if got != (owed[0], owed[1]):
                bad.append(f"owed {got[0]}/{got[1]}, oracle says {owed[0]}/{owed[1]}")
            return bad
        return f

    def war_script(kinds):
        def f(s):
            acts, cur = [], s
            for kind in kinds:
                p = cur.current_player          # take the seat FROM the engine
                a = (Action(ActionType.PLAY_ATTACK, player=p) if kind == "attack"
                     else Action(ActionType.PLAY_SKIP, player=p) if kind == "skip"
                     else Action(ActionType.DRAW, player=p))
                acts.append(a); cur = GameEngine.step(cur, a, random.Random(7))
                for x in drive_window(cur, []):
                    acts.append(x); cur = GameEngine.step(cur, x, random.Random(7))
            return acts
        return f

    WARS = [
        ("1 bounce   2->4",            ["attack", "attack"]),
        ("2 bounces  2->4->6",         ["attack"] * 3),
        ("3 bounces  2->4->6->8",      ["attack"] * 4),
        ("4 bounces  2->4->6->8->10",  ["attack"] * 5),
        ("bounce, pay one, bounce",    ["attack", "attack", "draw", "attack"]),
        ("bounce, skip one, bounce",   ["attack", "attack", "skip", "attack"]),
        ("victim just pays the 2",     ["attack", "draw", "draw"]),
        ("pay off a 6-stack in full",  ["attack"] * 3 + ["draw"] * 6),
        ("skip out of a 4-stack",      ["attack", "attack", "skip", "skip", "skip", "skip"]),
    ]
    for src in (0, 1):
        for wi, (name, kinds) in enumerate(WARS):
            hand = [AT] * 6 + [SK] * 5 + [DEF]
            out.append(Scenario(
                sid=f"F17-war-src{src}-w{wi}-{len(kinds)}steps",
                family="F17 Attack wars (real sequences)",
                desc=f"P{src} opens an attack war: {name}  "
                     f"[{' -> '.join(kinds)}]",
                p0=list(hand), p1=list(hand), start=src,
                deck_exact=list(SAFE), discard=[EK],
                script=war_script(kinds),
                oracle=war_oracle(kinds, src),
                rule="Attack ends ALL your turns without drawing and passes your "
                     "remaining turns + 2 to the victim. A draw or a Skip clears "
                     "only ONE of them.",
            ))

    return out


# --------------------------------------------------------------------------
# randomized fuzz with the same invariants
# --------------------------------------------------------------------------

def fuzz(n_games: int, seed: int = 0) -> dict:
    rng = random.Random(seed)
    stats = {"games": 0, "steps": 0, "dead_mask": 0, "frozen": 0,
             "invariant_breaks": [], "phases": set(), "actions": set(),
             "wins": Counter(), "lengths": []}
    for ep in range(n_games):
        s = GameEngine.create_initial_state(num_players=2, seed=ep,
                                            base_game_only=True)
        baseline = total_cards(s)
        stats["games"] += 1
        steps = 0
        last_turn, same = -1, 0
        while not s.is_game_over and steps < 2000:
            stats["phases"].add(s.phase.name)
            m = ENC.get_action_mask(s)
            if not m.any():
                stats["dead_mask"] += 1
                break
            idxs = np.flatnonzero(m)
            # bias toward the interesting machinery
            hot = [i for i in idxs if i == A.NOPE_IDX
                   or A.FAVOR_START <= i < A.REQUESTED_CARD_END]
            pick = int(rng.choice(hot)) if (hot and rng.random() < 0.6) \
                else int(rng.choice(idxs))
            stats["actions"].add(pick)
            s = GameEngine.step(s, ENC.decode(pick, s), rng)
            steps += 1
            if len(stats["invariant_breaks"]) < 20:
                bad = check_invariants(s, baseline, f"fuzz ep{ep} step{steps}")
                stats["invariant_breaks"] += bad
            if s.turn_number == last_turn:
                same += 1
                if same > 500:
                    stats["frozen"] += 1
                    break
            else:
                last_turn, same = s.turn_number, 0
        stats["steps"] += steps
        stats["lengths"].append(steps)
        alive = [i for i, p in enumerate(s.players) if p.alive]
        stats["wins"][alive[0] if len(alive) == 1 else "none"] += 1
    return stats


# --------------------------------------------------------------------------
# reports
# --------------------------------------------------------------------------


DEFECTS_FIXED = """
## Part 2: defects this audit found and fixed

These are real bugs in the engine and the training setup, found while
building the test above. All are fixed; the scenarios that lock each one
down are named.

### 1. Nope chains were capped at 1 in a 2-player game

`_advance_nope_window` excluded the player who played the card from *every*
round of the window, not just the first. Heads-up that is one of only two
seats, so after the opponent Noped there was nobody left to poll and the
chain resolved at depth 1. The "Yup" did not exist in 2-player play.

> "You can also play a Nope on another Nope to negate it and create a Yup,
> and so on."

Severity: high. It removed an entire mechanic from the game we train on,
and it silently changed the parity of every contested action heads-up: the
first Nope always won. Covered by `F14-chain*`.

### 2. `nope_max_depth` was 3, in the code AND in every training config

The official chain has no limit; the supply of Nope cards (5 in the base
deck) is the real bound. In the completed 4-player campaign, **532 of
19,206 chains across 5,000 late-training games reached exactly that cap**,
so it was truncating legal play, not sitting unused. Raised to 64 (a
runaway guard, not a rule) in the code and in all six YAMLs.

Note the config half mattered independently: raising only the code default
would have been undone the moment a real run loaded a YAML that still said
3. Covered by `F14-chain4` through `F14-chain6`.

### 3. Cat triple read the opponent's hand and could never miss

The action decoder filled `requested_card` with `target_hand[0]`, so the
named card was always one the target actually held. Two problems: the steal
could never fail, and the agent never made the naming decision at all (the
encoder collapsed every variant to one action id).

> "You get to name the card you want from the other player. If they have
> it, you get to take it. **If not, you get nothing.**"

Fixed as a genuine two-step decision: play the three cats, then name a card
from the whole ruleset in the new `CAT_TRIPLE_NAME` phase, using the 24
action slots that had been reserved for exactly this and left dead. Covered
by `F13-*` (every nameable card, hit and miss) and `F4-*`.

### 4. Favor against an empty-handed target deadlocked the game

A Favor that resolves (even nope count) against a target who spent their
last card noping left the engine in `FAVOR_GIVE` with no legal action. The
all-zero mask fell back to action 0 (DRAW), the phase guard rejected it as
out-of-phase, the state never changed, and `turn_number` froze so even the
`max_turns` truncation could not fire.

**This accounted for all 77 draws in 1.25M Phase-1 games.** It needed three
or more players at the time. Fixing defect 1 makes it reachable heads-up
too, so the guard matters more now, not less. Covered by
`F2-favor-*-t0` and the regression tests in
`tests/test_environment/test_rules_conformance.py`.

### 5. The phase guard checked the phase but not the seat

An action submitted for a player who was not `current_player` was applied
anyway, so a bystander could burn a Nope out of turn and flip a chain's
parity. Masked agents always act for `current_player`, so training was
never affected, but scripted, human and replayed input could hit it. I hit
it myself writing this harness (see Part 3).

### 6. Phase 1 trained at 4 players and was graded at 2

`configs/*.yaml` said `num_players: 4`, while Phase 2, the evals, the
tournament and inference all hardcode 2. Worse, `trainer.py` hardcoded
`num_players=2` for its own eval, so the reported
`eval/win_rate_vs_random` curves for the completed campaign are heads-up
measurements of agents that had never played a heads-up game. All set to 2.

### 7. `evaluate_agents` returned all zeros instead of erroring

It only seats `player_0`/`player_1` and gates its tally on
`num_players == 2`, so with 3+ players every win rate came back 0.0 with no
error. That is what the hardcoded 2 above was working around. It now
raises.
"""

HARNESS_MISTAKES = """
## Part 3: mistakes in the test harness itself

Recorded because a green result is only worth something if the thing
producing it was debugged. Every one of these produced a FAILING scenario
that looked like an engine bug and was not.

| # | Mistake | How it showed up |
|---|---|---|
| 1 | Python closure late-binding: a `mk` helper defined inside a `for` loop was referenced from a `lambda`, so by run time every Defuse scenario called the *last* `mk` defined anywhere in the function, which belonged to a different family. | All 18 `F7` scenarios submitted a `PLAY_SKIP` by P1 during P0's `DEFUSE_INSERT`. The engine correctly no-op'd it (the harness prints `<-- NOT IN LEGAL SET`), and the oracle then reported three "failures" per scenario. |
| 2 | The empty-deck family never actually truncated the deck. | `F9-deck0` claimed "0 cards left" while the log plainly showed `deck 1`, and the oracle passed it by arithmetic coincidence (`max(0, n-1) == 0`). It was silently testing death-on-last-card instead. Rebuilt to put the kitten in the discard so the deck can genuinely be empty. |
| 3 | The cat-triple oracle checked that the *source* gained the named card. | When the named card is the same type as the cats being burned (`F13-triple-name-TACO_CAT-hit`), the source's count of that type goes *down* on a successful steal. Now checks that the target lost it. |
| 4 | Earlier ad-hoc traces (before this script existed) threaded state wrongly and scripted illegal sequences, e.g. playing an Attack *during* an open nope window. | Produced three bogus "WRONG" rows that I had to chase. Replaced by the sequential tracer in this script, which re-simulates and flags any action outside the legal set. |

The lesson that shaped the final design: **an oracle that disagrees with
the engine is not evidence the engine is wrong.** Every disagreement here
was investigated against the printed rules before anything was changed, and
in 4 of 4 cases during harness development the engine was right.
"""

AMBIGUITIES = """
## Part 4: rules the rulebook does not settle, and what we chose

The official rulebooks are silent on these. Each ruling below is derived
from the rulebook's own precedent rather than invented, but a different
table could reasonably rule otherwise.

| Situation | Rulebook | Our ruling | Why |
|---|---|---|---|
| Favor resolves against a player with no cards | silent | the Favor fizzles, nothing moves, play returns to the source who still owes an exit | Three of a Kind is the one steal the rulebook *does* spell out an empty case for: "If not, **you get nothing**." And "If you run out of cards in your hand, there's no special action to take" makes an empty hand a legal state, not an error. |
| Cat pair / triple played *at* an empty-handed player | silent | not offered as a legal play at all | Harmless: the opponent's hand size is public, so nothing is hidden by removing an option that could only ever fizzle. |
| Naming a card nobody can hold (Exploding Kitten) | silent | excluded from the 12 nameable options | A guaranteed miss with no strategic content. |
| Attack stacking arithmetic | the two editions **disagree** | stacking (2, 4, 6, ...) | The original-edition base rulebook says the bounced attack is a flat "2 turns"; the 2-player edition and the newer printings say "any remaining turns plus the number of attacks ... (e.g. 4 turns, then 6)". We use the stacking version, which is what the 2-player edition prescribes and what current printings use. |
| Nope played out of turn by a non-polled player | silent | rejected | Implied by the window being a poll, and by "before an action has begun". |
"""

HEADER = """# Environment rules smoke test: 2-player base game

Generated by `scripts/rules_smoke_test.py`. Every scenario below was run
against the live engine and checked two ways.

**Invariants**, re-checked after every single step: card conservation,
Exploding Kitten conservation, a non-empty legal-action set, a live seated
player, no negative turn counters, no out-of-ruleset card in a hand, and
phase/pending consistency. Each scenario is then rolled out to completion
with random legal play to prove it cannot deadlock.

**An oracle**, written separately from the engine using the printed card
text from the official rulebooks, which predicts the resulting hand sizes,
seat, turn counters and deck size. Invariants alone cannot catch a rule
that is implemented consistently but wrongly; the oracle can.

Ruleset: official 2022 Original Edition, `base_game_only`, 2 players
(1 Exploding Kitten, 4 Defuses in play). Rules quoted from the
[2-5 player rulebook](https://cdn.1j1ju.com/medias/e7/ec/08-exploding-kittens-rules.pdf)
and the [2-player edition rulebook](https://cdn.svc.asmodee.net/staging-asmodeeca/uploads/2023/04/ek2p-English.pdf).

Move-log columns: the action played, then the resulting seat, the turns each
player still owes, the deck size, and the phase. Both hands are printed after
every step.

"""


def write_reports(results, fz, out_main: Path, out_find: Path):
    fams = {}
    for sc, log, probs in results:
        fams.setdefault(sc.family, []).append((sc, log, probs))

    lines = [HEADER]
    total = len(results)
    failed = [r for r in results if r[2]]
    lines.append(f"## Summary\n")
    lines.append(f"- Scenarios run: **{total}**")
    lines.append(f"- Scenarios clean: **{total - len(failed)}**")
    lines.append(f"- Scenarios with problems: **{len(failed)}**")
    lines.append(f"- Random fuzz: **{fz['games']:,} games / {fz['steps']:,} steps**, "
                 f"dead masks {fz['dead_mask']}, frozen games {fz['frozen']}, "
                 f"invariant breaks {len(fz['invariant_breaks'])}")
    lines.append(f"- Phases exercised by fuzz: {', '.join(sorted(fz['phases']))}")
    lines.append(f"- Distinct action ids reached: {len(fz['actions'])}\n")
    lines.append("| family | scenarios | clean | problems |")
    lines.append("|---|---:|---:|---:|")
    for fam in sorted(fams):
        rs = fams[fam]
        nbad = sum(1 for r in rs if r[2])
        lines.append(f"| {fam} | {len(rs)} | {len(rs) - nbad} | {nbad} |")
    lines.append("")

    for fam in sorted(fams):
        lines.append(f"\n---\n\n## {fam}\n")
        rule = next((sc.rule for sc, _, _ in fams[fam] if sc.rule), "")
        if rule:
            lines.append(f"> **Rule.** {rule}\n")
        for sc, log, probs in fams[fam]:
            status = "PASS" if not probs else "**FAIL**"
            lines.append(f"### `{sc.sid}` {status}\n")
            lines.append(f"{sc.desc}\n")
            lines.append("```")
            lines += log
            lines.append("```")
            if probs:
                lines.append("\nProblems:\n")
                for p in probs:
                    lines.append(f"- {p}")
            lines.append("")
    out_main.write_text("\n".join(lines) + "\n")

    # findings file
    f = ["# Environment rules smoke test: findings\n",
         f"Generated by `scripts/rules_smoke_test.py` over {total} scenarios "
         f"and {fz['games']:,} fuzz games.\n",
         "## Part 1: results of this run\n"]
    if not failed and not fz["invariant_breaks"] and not fz["dead_mask"] \
            and not fz["frozen"]:
        f.append(f"**No problems.** All {total} scenarios matched the oracle and "
                 f"held every invariant at every step, and {fz['games']:,} "
                 f"randomized games ran to completion with no deadlock, no "
                 f"all-zero action mask, and no conservation break.\n")
        f.append("This is the state the engine is in *after* the fixes in Part 2. "
                 "It is not a claim that the engine was always correct.\n")
    else:
        f.append(f"**{len(failed)} scenario(s) failed.**\n")
        for sc, log, probs in failed:
            f.append(f"### `{sc.sid}` ({sc.family})\n")
            f.append(f"{sc.desc}\n")
            if sc.rule:
                f.append(f"> **Rule.** {sc.rule}\n")
            for p in probs:
                f.append(f"- {p}")
            f.append("\n<details><summary>move log</summary>\n\n```")
            f += log
            f.append("```\n</details>\n")
        if fz["invariant_breaks"]:
            f.append("### Fuzz invariant breaks\n")
            for b in fz["invariant_breaks"][:20]:
                f.append(f"- {b}")
        if fz["dead_mask"] or fz["frozen"]:
            f.append("\n### Fuzz structural failures\n")
            f.append(f"- all-zero action masks: {fz['dead_mask']}")
            f.append(f"- frozen `turn_number` games: {fz['frozen']}")
    f.append(DEFECTS_FIXED)
    f.append(HARNESS_MISTAKES)
    f.append(AMBIGUITIES)
    out_find.write_text("\n".join(f) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fuzz", type=int, default=20000)
    ap.add_argument("--out-dir", type=Path, default=REPO / "docs")
    args = ap.parse_args()

    scs = scenarios() + extra_scenarios()
    print(f"running {len(scs)} scenarios...")
    results = []
    for i, sc in enumerate(scs):
        st, log, probs = run(sc)
        results.append((sc, log, probs))
        if probs:
            print(f"  FAIL {sc.sid}")
            for p in probs:
                print(f"        {p}")
    print(f"  {sum(1 for r in results if not r[2])}/{len(results)} clean")

    print(f"fuzzing {args.fuzz} games...")
    fz = fuzz(args.fuzz)
    print(f"  dead masks {fz['dead_mask']}, frozen {fz['frozen']}, "
          f"invariant breaks {len(fz['invariant_breaks'])}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_reports(results, fz,
                  args.out_dir / "environment-rules-smoke-test.md",
                  args.out_dir / "environment-rules-smoke-test-findings.md")
    print(f"wrote {args.out_dir / 'environment-rules-smoke-test.md'}")
    print(f"wrote {args.out_dir / 'environment-rules-smoke-test-findings.md'}")


if __name__ == "__main__":
    main()
