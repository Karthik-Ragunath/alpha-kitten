#!/usr/bin/env python3
"""Play an LLM (served over an OpenAI-compatible endpoint) against entrants.

The LLM sees EXACTLY the same 512-dim observation and legal-action mask as
every RL entrant, rendered as text (see src/agents/llm_agent.py). It is given
a rules primer because, unlike the RL agents, it never played 1.25M training
games - withholding the rules would measure its prior knowledge of Exploding
Kittens rather than its ability to play.

Reports win rate AND fallback_rate. The second number is not optional: a model
that fails to produce a legal choice falls back to a uniform random legal move,
so a 40% fallback rate means 40% of its moves were random and the win rate
describes a hybrid, not the model.

  python scripts/rerun/score_llm.py --opponents opp.tsv --games 200 \
      --base-url http://127.0.0.1:30000 --model qwen3-30b --out $ABL/vs-llm
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from scripts.elo_tournament import create_agent, play_pair_batched  # noqa: E402
from src.agents.llm_agent import LLMAgent  # noqa: E402
from src.environment.exploding_kittens_env import (  # noqa: E402
    set_default_base_game_only,
)


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(max(p * (1 - p) / n + z * z / (4 * n * n), 0.0)) / d
    return (max(c - h, 0.0), min(c + h, 1.0))


def elo_gap(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return max(min(400.0 * math.log10(p / (1 - p)), 1200.0), -1200.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--opponents", required=True, type=Path,
                    help="TSV: name<TAB>type<TAB>ckpt (ckpt blank for "
                         "random/rule_based)")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--base-url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default="default")
    ap.add_argument("--llm-name", default="llm")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--batch-games", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-turns", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--full-game", action="store_true")
    ap.add_argument("--no-log-moves", action="store_true",
                    help="skip per-game move logs (they are what lets you ask "
                         "what the model actually PLAYED, e.g. whether it ever "
                         "stacks ATTACKs - on by default for that reason)")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    base_only = not args.full_game
    set_default_base_game_only(base_only)
    print(f"game variant: {'base-game-only' if base_only else 'FULL GAME'}")

    opps = []
    for ln in args.opponents.read_text().splitlines():
        if not ln.strip() or ln.startswith("#"):
            continue
        f = ln.split("\t")
        opps.append((f[0].strip(), f[1].strip(),
                     f[2].strip() if len(f) > 2 and f[2].strip() else None))
    print(f"{len(opps)} opponents x {args.games} games")

    args.out.mkdir(parents=True, exist_ok=True)
    results_path = args.out / "results.jsonl"
    done = set()
    if results_path.exists():
        for ln in results_path.read_text().splitlines():
            if ln.strip():
                done.add(json.loads(ln)["opponent"])
        print(f"  resuming: {len(done)} already done")

    rows = []
    with results_path.open("a") as fh:
        for k, (name, atype, ckpt) in enumerate(opps, 1):
            if name in done:
                continue
            opp = create_agent(atype, ckpt, name, args.device)
            seed = args.seed + k * 100000
            # Fresh LLM agent per matchup so its fallback RNG and its counters
            # describe this matchup alone, exactly as in score_vs_random.py.
            llm = LLMAgent(186, 512, agent_id=args.llm_name,
                           base_url=args.base_url, model=args.model,
                           temperature=args.temperature,
                           max_tokens=args.max_tokens,
                           seed=seed, max_concurrency=args.concurrency)
            mlog = None
            if not args.no_log_moves:
                from src.utils.move_logger import MoveLogger
                mlog = MoveLogger(
                    args.out / "game-moves" / f"{args.llm_name}_vs_{name}.log",
                    single_file=True)
            t0 = time.time()
            res = play_pair_batched(llm, opp, args.games, seed=seed,
                                    max_turns=args.max_turns,
                                    batch_size=args.batch_games,
                                    move_logger=mlog,
                                    label_a=args.llm_name, label_b=name)
            el = time.time() - t0
            n = res["games"]
            score = (res["a_wins"] + 0.5 * res["draws"]) / n
            lo, hi = wilson(res["a_wins"] + 0.5 * res["draws"], n)
            st = llm.stats()
            row = {"opponent": name, "opponent_type": atype, "games": n,
                   "wins": res["a_wins"], "losses": res["b_wins"],
                   "draws": res["draws"], "score": score,
                   "score_lo": lo, "score_hi": hi, "elo_gap": elo_gap(score),
                   "avg_steps": res["avg_steps"], "seconds": el,
                   "decisions_per_s": st["calls"] / el if el else 0,
                   "seed": seed, **{f"llm_{a}": b for a, b in st.items()}}
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            # Also emit the line in elo_tournament.py's own schema, so these
            # pairs can be merged straight into a tournament's results.jsonl
            # and fitted as one field. The LLM's 20 matchups plus the
            # playoff's 190 make a COMPLETE 21-entrant round-robin.
            with (args.out / "elo_pairs.jsonl").open("a") as eh:
                eh.write(json.dumps({
                    "a": args.llm_name, "b": name,
                    "a_wins": res["a_wins"], "b_wins": res["b_wins"],
                    "draws": res["draws"], "games": n,
                    "avg_steps": res["avg_steps"], "seed": seed}) + "\n")
            rows.append(row)
            print(f"  [{k}/{len(opps)}] vs {name}: "
                  f"{res['a_wins']}-{res['b_wins']} ({100*score:.1f}%) "
                  f"| fallback {100*st['fallback_rate']:.1f}% "
                  f"| {el/60:.1f} min, {row['decisions_per_s']:.1f} dec/s")

    rows = [json.loads(l) for l in results_path.read_text().splitlines()
            if l.strip()]
    md = args.out / "llm_results.md"
    with md.open("w") as fh:
        fh.write(f"# {args.llm_name} vs trained entrants\n\n")
        fh.write(f"{args.games} games per matchup, seat-alternating, "
                 f"base-game-only, temperature {args.temperature}. "
                 f"The LLM sees the same observation and legal-action mask as "
                 f"every RL entrant. Score counts draws as 0.5; intervals are "
                 f"Wilson 95%.\n\n")
        fh.write("**fallback%** is the share of decisions where the model "
                 "failed to return a legal choice and a uniform random legal "
                 "move was substituted. Read every win rate next to it.\n\n")
        fh.write("| opponent | W / L | score% | 95% CI | implied Elo | "
                 "fallback% | dec/s |\n|---|---|---:|---|---:|---:|---:|\n")
        for r in sorted(rows, key=lambda r: -r["score"]):
            fh.write(f"| `{r['opponent']}` | {r['wins']} / {r['losses']} | "
                     f"**{100*r['score']:.1f}%** | "
                     f"[{100*r['score_lo']:.1f}, {100*r['score_hi']:.1f}] | "
                     f"{r['elo_gap']:+.0f} | "
                     f"{100*r['llm_fallback_rate']:.1f}% | "
                     f"{r['decisions_per_s']:.1f} |\n")
    print(f"\nwrote {md}")


if __name__ == "__main__":
    main()
