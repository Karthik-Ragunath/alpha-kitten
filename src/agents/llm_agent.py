"""LLM agent - plays via an OpenAI-compatible chat endpoint (SGLang/vLLM).

FAIRNESS: the LLM sees EXACTLY what every RL entrant sees - the same 512-dim
observation and the same legal-action mask - just rendered as text. It gets no
privileged state. `ObservationEncoder` documents the layout slot by slot
(src/environment/observation.py), so the vector decodes losslessly back into
the semantic features it was built from. Nothing is added.

A reply that cannot be parsed, or that names an illegal action, falls back to a
UNIFORM RANDOM LEGAL ACTION and is counted as a failure. It is not retried:
silently re-prompting until the model produces something legal would flatter it
and would make the result depend on how many retries we allowed.
"""
from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
import re
import urllib.error
import urllib.request

import numpy as np

from src.agents.base_agent import BaseAgent
from src.environment.cards import CardType, NUM_CARD_TYPES
from src.environment.game_state import GamePhase
from src.utils.move_logger import action_to_readable

PHASE_HELP = {
    GamePhase.PLAY_CARDS: "You may play a card or draw to end your turn.",
    GamePhase.MUST_DRAW: "You must draw.",
    GamePhase.DEFUSE_INSERT: "You defused an Exploding Kitten. Choose where to "
                             "reinsert it (slot 0 = top of deck).",
    GamePhase.NOPE_WINDOW: "An action is pending. You may NOPE it or pass.",
    GamePhase.FAVOR_GIVE: "You must give an opponent a card.",
    GamePhase.CAT_TRIPLE_NAME: "Name the card to demand with your cat triple.",
}

RULES = """EXPLODING KITTENS - 2 player base game. You are one of two players.

DECK: 51 cards in the whole game. 8 are dealt to each player, leaving 35 in
the draw pile. Full composition (verified against the engine):
5 NOPE, 5 SEE_THE_FUTURE, 4 ATTACK, 4 SKIP, 4 FAVOR, 4 SHUFFLE, 4 DEFUSE,
4 TACO_CAT, 4 BEARD_CAT, 4 CATTERMELON, 4 RAINBOW_RALPHING_CAT,
4 HAIRY_POTATO_CAT, and EXACTLY 1 EXPLODING_KITTEN.

HOW YOU LOSE: you draw the single EXPLODING_KITTEN and hold no DEFUSE.
There is only one of it in the whole deck, and the game ends the moment
someone draws it undefused. The other player wins.

A TURN: you may play any number of cards, then you DRAW, which ends your turn.
Drawing is the only risk you ever take, so cards that avoid drawing are the
core of the game.

CARDS:
- SKIP: end your turn immediately without drawing.
- ATTACK: end your turn without drawing AND the opponent must take 2 turns.
  Attacks stack: if you currently owe 2 or more turns, playing ATTACK gives
  the opponent your remaining turns plus 2. This is the strongest tempo card.
- FAVOR: the opponent must give you one card of THEIR choosing.
- SHUFFLE: shuffle the deck. Use this to destroy knowledge - your own
  SEE_THE_FUTURE knowledge, or to scramble a kitten you know is near the top.
- SEE_THE_FUTURE: privately look at the top 3 cards of the deck.
- NOPE: cancels the opponent's pending action. IMPORTANT: you are NOT shown
  which card is pending - you are told only that an action was played. It is
  just as likely to be a harmless SHUFFLE or SEE_THE_FUTURE as an ATTACK or a
  card-stealing cat combo. NOPE is scarce (5 in the game), so decide from your
  hand, the deck size and the discard pile whether cancelling an UNKNOWN
  action is worth spending one. A NOPE can itself be NOPEd back.
- DEFUSE: if you draw the EXPLODING_KITTEN while holding a DEFUSE you survive,
  and you then choose where to secretly reinsert the kitten in the deck
  (slot 0 = very top, higher = deeper). Reinserting near the top kills the
  opponent soon if they must draw; reinserting deep is safer if you must draw.
- CAT CARDS (TACO_CAT, BEARD_CAT, CATTERMELON, RAINBOW_RALPHING_CAT,
  HAIRY_POTATO_CAT): no effect alone. Combos:
    * 2 matching cats -> steal 1 RANDOM card from the opponent
    * 3 matching cats -> name a card type; take it if the opponent has it
    * 5 all-different cards -> take any one named card from the discard pile

KEY STRATEGY:
- Count the deck. You see the discard pile, so you know what is gone. If the
  kitten has not appeared, it is still in the deck and the odds you draw it
  rise as the deck shrinks.
- Hold DEFUSE. Never give it away to a FAVOR if you can avoid it.
- SKIP and ATTACK are most valuable when the deck is small and the kitten is
  likely near the top.
- Late game with no DEFUSE, avoid drawing at almost any cost.
"""

SYSTEM = (
    RULES + "\n"
    "You will be shown the current state and a numbered list of LEGAL moves. "
    "Only those moves are available - choose from them. Reason in AT MOST "
    "two short sentences, then "
    "END your reply with the move number alone on the final line, "
    "written exactly as: ANSWER: <number>"
)

# Reasoning models emit a long trace before the answer. Two consequences:
#  1. max_tokens must be large enough for the trace, or the answer is cut off
#     and every single move falls back to random.
#  2. the FIRST integer in the reply is some number from the reasoning, not
#     the choice - so the answer is extracted from the END, after any
#     </think> block and preferring an explicit "ANSWER: n".
THINK_END = re.compile(r"</think>|</thinking>|<\|end_of_thought\|>", re.I)
ANSWER_RE = re.compile(r"ANSWER\s*[:=]?\s*(-?\d+)", re.I)


def extract_choice(reply: str) -> int | None:
    """Pull the chosen index out of a possibly-reasoning reply."""
    tail = THINK_END.split(reply)[-1]        # drop the reasoning trace
    m = list(ANSWER_RE.finditer(tail)) or list(ANSWER_RE.finditer(reply))
    if m:
        return int(m[-1].group(1))
    nums = re.findall(r"-?\d+", tail)        # else: LAST integer after think
    if nums:
        return int(nums[-1])
    nums = re.findall(r"-?\d+", reply)
    return int(nums[-1]) if nums else None


def describe_observation(obs: np.ndarray, num_players: int = 2) -> str:
    """Decode the 512-dim observation back to text.

    Scalings taken from ObservationEncoder.encode, NOT from its docstring -
    the docstring calls obs[163] a "current player index" but the code writes
    a binary is-it-my-turn flag. Verified slot by slot:
      hand /10, discard /10, opp alive binary, opp hand /20, deck /60,
      phase one-hot, turns_remaining /5, direction (d+1)/2, alive/num_players,
      my_turn binary, known-top 3x24 one-hot.
    [56:152] (per-opponent play history) is never written by the encoder - it
    is left at zero - so there is nothing to render and the agents genuinely
    have no opponent-modelling signal.
    """
    L = []
    hand = {CardType(i).name: round(float(obs[i]) * 10)
            for i in range(NUM_CARD_TYPES) if obs[i] > 0}
    L.append("YOUR HAND: " + (", ".join(f"{v}x {k}" for k, v in hand.items())
                              if hand else "(empty)"))

    disc = {CardType(i).name: round(float(obs[24 + i]) * 10)
            for i in range(NUM_CARD_TYPES) if obs[24 + i] > 0}
    L.append("DISCARD PILE: " + (", ".join(f"{v}x {k}" for k, v in disc.items())
                                 if disc else "(empty)"))

    alive = [i for i in range(4) if obs[48 + i] > 0]
    if num_players == 2 and len(alive) == 1:
        # Only one opponent exists, so every "-> Player N" move targets them.
        L.append(f"OPPONENT: {round(float(obs[52 + alive[0]]) * 20)} cards in "
                 f"hand (all targeting moves below refer to this opponent)")
    else:
        L.append("OPPONENTS: " + ("; ".join(
            f"opponent {i}: {round(float(obs[52 + i]) * 20)} cards"
            for i in alive) if alive else "(none alive)"))

    L.append(f"DECK: {round(float(obs[152]) * 60)} cards remaining")

    ph = int(np.argmax(obs[153:160]))
    try:
        phase = GamePhase(ph)
        L.append(f"PHASE: {phase.name} - {PHASE_HELP.get(phase, '')}")
    except ValueError:
        L.append(f"PHASE: {ph}")

    turns = round(float(obs[160]) * 5)
    if turns > 1:
        L.append(f"TURNS YOU MUST STILL TAKE: {turns} (you were attacked)")

    known = []
    for s_i in range(3):
        blk = obs[164 + s_i * NUM_CARD_TYPES: 164 + (s_i + 1) * NUM_CARD_TYPES]
        if blk.max() > 0:
            known.append(f"position {s_i + 1}: {CardType(int(np.argmax(blk))).name}")
    if known:
        L.append("YOU KNOW THE TOP OF THE DECK - " + ", ".join(known))

    return "\n".join(L)


class LLMAgent(BaseAgent):
    """Chat-completions agent. Stateless between calls."""

    def __init__(self, num_actions: int, obs_dim: int, agent_id: str = "llm",
                 base_url: str | None = None, model: str = "default",
                 temperature: float = 0.0, max_tokens: int = 1024,
                 timeout: float = 60.0, seed: int | None = None,
                 num_players: int = 2, max_concurrency: int = 64):
        super().__init__(num_actions, obs_dim, agent_id)
        self.base_url = (base_url or os.environ.get(
            "LLM_BASE_URL", "http://127.0.0.1:30000")).rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.num_players = num_players
        self.max_concurrency = max_concurrency
        self._rng = np.random.RandomState(seed)
        # select_actions_batch runs select_action on several threads at once.
        # np.random.RandomState is NOT thread-safe and the counters are not
        # atomic, so every mutation of either goes through this lock.
        self._lock = threading.Lock()
        # Diagnostics - report these alongside any win rate.
        self.n_calls = 0
        self.n_parse_fail = 0
        self.n_illegal = 0
        self.n_http_fail = 0

    # -- prompt -----------------------------------------------------------
    def build_prompt(self, obs: np.ndarray, legal: list[int]) -> str:
        moves = "\n".join(f"{i}. {action_to_readable(a)}"
                          for i, a in enumerate(legal))
        return (f"{describe_observation(obs, self.num_players)}\n\n"
                f"LEGAL MOVES:\n{moves}\n\n"
                f"Choose one move (0-{len(legal) - 1}). End your reply with "
                f"exactly: ANSWER: <number>")

    # -- transport --------------------------------------------------------
    def _chat(self, prompt: str) -> str | None:
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }).encode()
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                ch = json.loads(r.read())["choices"][0]
                msg = ch["message"]
                if ch.get("finish_reason") == "length":
                    # Cut off mid-reasoning: there is no ANSWER line, and the
                    # last integer in the trace is a deck size or a card
                    # count, not a choice. Guessing from it produced most of
                    # the illegal picks in the first smoke run.
                    return None
                return msg.get("content") or msg.get("reasoning_content") or ""
        except (urllib.error.URLError, OSError, KeyError, ValueError,
                json.JSONDecodeError):
            with self._lock:
                self.n_http_fail += 1
            return None

    # -- policy -----------------------------------------------------------
    def select_action(self, obs: np.ndarray, action_mask: np.ndarray,
                      **kwargs) -> int:
        legal = np.where(action_mask)[0].tolist()
        if not legal:
            return 0
        if len(legal) == 1:
            return int(legal[0])   # no decision to make; don't spend a call

        with self._lock:
            self.n_calls += 1
        reply = self._chat(self.build_prompt(obs, legal))
        if reply is None:
            return self._fallback(legal)

        k = extract_choice(reply)
        if k is None:
            return self._fallback(legal, parse_fail=True)
        if not (0 <= k < len(legal)):
            return self._fallback(legal, illegal=True)
        return int(legal[k])

    def _fallback(self, legal: list[int], parse_fail: bool = False,
                  illegal: bool = False) -> int:
        with self._lock:
            if parse_fail:
                self.n_parse_fail += 1
            if illegal:
                self.n_illegal += 1
            return int(self._rng.choice(legal))

    def select_actions_batch(self, obs: np.ndarray,
                             action_masks: np.ndarray) -> list[int]:
        """Decide for a whole batch of games at once.

        play_pair_batched calls this when several games are waiting on the
        same agent. WITHOUT it the harness falls back to a serial loop, which
        would issue one HTTP request at a time and leave the server almost
        idle - the batch exists precisely so these requests can be in flight
        together. Order of the returned list matches the input rows.
        """
        n = len(obs)
        if n == 1:
            return [self.select_action(obs[0], action_masks[0])]
        with ThreadPoolExecutor(max_workers=min(n, self.max_concurrency)) as ex:
            return list(ex.map(lambda i: self.select_action(obs[i],
                                                            action_masks[i]),
                               range(n)))

    def stats(self) -> dict:
        n = max(self.n_calls, 1)
        return {"calls": self.n_calls, "parse_fail": self.n_parse_fail,
                "illegal": self.n_illegal, "http_fail": self.n_http_fail,
                "fallback_rate": (self.n_parse_fail + self.n_illegal
                                  + self.n_http_fail) / n}

    def load(self, path):   # no weights
        pass
