#!/usr/bin/env python3
"""Score the top-N super-Elo checkpoints against a fixed baseline.

The super Elo is a closed field: all 50 entrants are trained Phase-2
checkpoints, so every rating is relative to the field mean and says nothing
about absolute strength. This plays each of the top N head-to-head against
`random` (or any other registry agent) to put a floor under the table.

This is a STAR topology, not a round robin: every entrant plays the baseline
and nobody plays anybody else. A Bradley-Terry fit over a star is just a
monotone transform of each entrant's own win rate, so no Elo is fitted here -
the win rate IS the measurement, and the implied Elo gap is reported as a
derived convenience with a Wilson interval behind it.

Reuses elo_tournament.py's agent construction and batched play so the games
are drawn the same way as the tournament they are anchoring.

  python scripts/rerun/score_vs_random.py \
      --table   $ABL/RESULTS/super-elo-elo_table.md \
      --entrants $ABL/super-entrants.tsv \
      --top 20 --games 1000 --device cuda --batch-games 50 \
      --out $ABL/vs-random
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from scripts.elo_tournament import (  # noqa: E402
    create_agent,
    play_pair_batched,
)


def read_top(table: Path, top: int) -> list[tuple[int, str]]:
    """Rank-ordered (rank, label) from an elo_table.md."""
    out = []
    for ln in table.read_text().splitlines():
        m = re.match(r"^\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|", ln)
        if m:
            out.append((int(m.group(1)), m.group(2).strip()))
    if not out:
        sys.exit(f"no ranked rows parsed from {table}")
    out.sort(key=lambda r: r[0])
    return out[:top]


def read_entrants(path: Path) -> dict[str, str]:
    """label -> checkpoint path, from a two-column TSV."""
    m = {}
    for ln in path.read_text().splitlines():
        if not ln.strip():
            continue
        parts = ln.split("\t")
        if len(parts) >= 2:
            m[parts[0].strip()] = parts[1].strip()
    return m


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval. k may be fractional (draws count 0.5)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(max(p * (1 - p) / n + z * z / (4 * n * n), 0.0)) / d
    return (max(c - h, 0.0), min(c + h, 1.0))


def elo_gap(p: float) -> float:
    """Elo difference implied by a score rate, clamped at +/-1200."""
    p = min(max(p, 1e-6), 1 - 1e-6)
    return max(min(400.0 * math.log10(p / (1 - p)), 1200.0), -1200.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True, type=Path)
    ap.add_argument("--entrants", required=True, type=Path)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--baseline", default="random",
                    help="comma-separated registry agent types")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-games", type=int, default=50)
    ap.add_argument("--max-turns", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard", default=None, metavar="I/N")
    # Every ablation tournament ran with --base-game-only, and these agents
    # were trained on the base game. Running the full game here silently
    # measures a different game: the first version of this script did exactly
    # that and reported a top-ranked agent at 54% against random, when on the
    # base game it scores 88%. Default ON; opting out has to be deliberate.
    ap.add_argument("--full-game", action="store_true",
                    help="play the FULL game instead of base-only. Results "
                         "will NOT be comparable to the ablation tables.")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    from src.environment.exploding_kittens_env import set_default_base_game_only
    base_game_only = not args.full_game
    set_default_base_game_only(base_game_only)
    print(f"game variant: {'base-game-only' if base_game_only else 'FULL GAME'}")
    if not base_game_only:
        print("  WARNING: not comparable to the ablation Elo tables.")

    shard_i = shard_n = None
    if args.shard:
        shard_i, shard_n = (int(x) for x in args.shard.split("/"))
        if not (0 <= shard_i < shard_n):
            sys.exit(f"--shard {args.shard}: need 0 <= I < N")

    top = read_top(args.table, args.top)
    ckpts = read_entrants(args.entrants)
    missing = [lab for _, lab in top if lab not in ckpts]
    if missing:
        sys.exit(f"no checkpoint path for: {missing}")

    baselines = [b.strip() for b in args.baseline.split(",") if b.strip()]
    args.out.mkdir(parents=True, exist_ok=True)

    # Matchup list is built identically in every shard, so slicing it by
    # (k-1) % N tiles it exactly: no matchup missed, none duplicated.
    matchups = [(rank, lab, b) for (rank, lab) in top for b in baselines]
    mine = [k for k in range(1, len(matchups) + 1)
            if shard_n is None or (k - 1) % shard_n == shard_i]

    print(f"{len(top)} entrants x {len(baselines)} baseline(s) = "
          f"{len(matchups)} matchups, {args.games} games each")
    print(f"  device={args.device} batch={args.batch_games} "
          f"shard={args.shard or 'none'} -> {len(mine)} matchups here")

    results_path = args.out / "results.jsonl"
    done = set()
    if results_path.exists():
        for ln in results_path.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                done.add((r["entrant"], r["baseline"]))
        print(f"  resuming: {len(done)} already on disk")

    # Entrant agents are stateless across matchups (SuperAgent samples from
    # the process-wide torch RNG, which play_pair_batched reseeds per pair),
    # so they are built once. The BASELINE is rebuilt per matchup: RandomAgent
    # owns a private np.random.RandomState that nothing else reseeds, so a
    # shared instance would make each matchup depend on the ones before it.
    agents: dict[str, object] = {}
    t0 = time.time()
    with results_path.open("a") as fh:
        for k, (rank, lab, base) in enumerate(matchups, 1):
            if shard_n is not None and (k - 1) % shard_n != shard_i:
                continue
            if (lab, base) in done:
                continue
            if lab not in agents:
                agents[lab] = create_agent("super_agent", ckpts[lab], lab,
                                           args.device)
            seed = args.seed + k * 100000
            opp = create_agent(base, None, f"{base}@{k}")
            opp._rng = np.random.RandomState(seed % (2**32))  # noqa: SLF001

            res = play_pair_batched(
                agents[lab], opp, args.games, seed=seed,
                max_turns=args.max_turns, batch_size=args.batch_games,
                label_a=lab, label_b=base)

            n = res["games"]
            score = (res["a_wins"] + 0.5 * res["draws"]) / n
            lo, hi = wilson(res["a_wins"] + 0.5 * res["draws"], n)
            row = {
                "rank": rank, "entrant": lab, "baseline": base,
                "games": n, "wins": res["a_wins"], "losses": res["b_wins"],
                "draws": res["draws"], "score": score,
                "score_lo": lo, "score_hi": hi,
                "elo_gap": elo_gap(score),
                "elo_gap_lo": elo_gap(lo), "elo_gap_hi": elo_gap(hi),
                "avg_steps": res["avg_steps"], "seed": seed,
            }
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(f"  [{k:3d}/{len(matchups)}] {lab} vs {base}: "
                  f"{res['a_wins']}-{res['b_wins']}-{res['draws']} "
                  f"({100*score:.1f}%, {row['elo_gap']:+.0f} Elo)")

    elapsed = time.time() - t0
    if shard_n is not None:
        print(f"\nShard {shard_i}/{shard_n} done: {len(mine)} matchups in "
              f"{elapsed/60:.1f} min -> {results_path}\n"
              f"Merge shards into the parent --out and re-run without "
              f"--shard to write the table.")
        return

    rows = [json.loads(l) for l in results_path.read_text().splitlines() if l.strip()]
    rows.sort(key=lambda r: (r["baseline"], r["rank"]))
    md = args.out / "vs_baseline.md"
    with md.open("w") as fh:
        fh.write(f"# Top-{args.top} super-Elo checkpoints vs baseline\n\n")
        fh.write(f"{args.games} games per matchup, seat-alternating, "
                 f"batch={args.batch_games}, device={args.device}, "
                 f"{'base-game-only' if base_game_only else 'FULL GAME'}. "
                 f"Score counts draws as 0.5. Intervals are Wilson 95%. "
                 f"Elo gap is implied by the score rate "
                 f"(400*log10(p/(1-p))), not a Bradley-Terry fit: this is a "
                 f"star topology, so each gap rests only on that matchup.\n\n")
        for base in baselines:
            sub = [r for r in rows if r["baseline"] == base]
            if not sub:
                continue
            fh.write(f"## vs `{base}`\n\n")
            fh.write("| super rank | entrant | W / L / D | score% | "
                     "95% CI | implied Elo gap |\n")
            fh.write("|---:|---|---|---:|---|---:|\n")
            for r in sub:
                fh.write(f"| {r['rank']} | `{r['entrant']}` | "
                         f"{r['wins']} / {r['losses']} / {r['draws']} | "
                         f"**{100*r['score']:.1f}%** | "
                         f"[{100*r['score_lo']:.1f}, {100*r['score_hi']:.1f}] | "
                         f"{r['elo_gap']:+.0f} "
                         f"[{r['elo_gap_lo']:.0f}, {r['elo_gap_hi']:.0f}] |\n")
            s = [r["score"] for r in sub]
            fh.write(f"\nField: min {100*min(s):.1f}%, max {100*max(s):.1f}%, "
                     f"mean {100*sum(s)/len(s):.1f}%\n\n")
    print(f"\n{len(rows)} matchups in {elapsed/60:.1f} min -> {md}")


if __name__ == "__main__":
    main()
