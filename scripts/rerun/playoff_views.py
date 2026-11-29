#!/usr/bin/env python3
"""Emit the playoff's two ranking views from a finished round-robin.

View 1 - Bradley-Terry (already written by elo_tournament.py as elo_table.md).
View 2 - direct win rate: each entrant's total score over the closed field.

In a BALANCED round-robin these two agree exactly: every entrant faces the
same schedule, so BT's only job (correcting for opponent strength) has nothing
to correct and it reduces to a monotone transform of total score. Measured on
the super-Elo top 20: Spearman +1.0000, zero rank disagreement. They are
printed side by side so a reader can see the agreement rather than wonder,
and because they DO diverge if the design is ever unbalanced - a missing pair,
an uneven resume - in which case BT is the one to trust and the disagreement
is a warning that the table is incomplete.

Also writes the full head-to-head matrix, which is the primitive both views
are computed from.

  python scripts/rerun/playoff_views.py <playoff_dir>
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(max(p * (1 - p) / n + z * z / (4 * n * n), 0.0)) / d
    return (max(c - h, 0.0), min(c + h, 1.0))


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    d = Path(sys.argv[1])
    res = d / "results.jsonl"
    tbl = d / "elo_table.md"
    if not res.exists():
        print(f"no results.jsonl in {d}", file=sys.stderr)
        return 2

    rows = [json.loads(l) for l in res.read_text().splitlines() if l.strip()]
    labels = sorted({r["a"] for r in rows} | {r["b"] for r in rows})
    n = len(labels)
    expected = n * (n - 1) // 2
    if len(rows) != expected:
        print(f"WARNING: {len(rows)} pairs, expected {expected} for {n} "
              f"entrants - the field is NOT balanced, so BT and win rate "
              f"may disagree. Trust BT.", file=sys.stderr)

    H = {}
    for r in rows:
        H[(r["a"], r["b"])] = (r["a_wins"], r["draws"], r["games"])
        H[(r["b"], r["a"])] = (r["b_wins"], r["draws"], r["games"])

    # --- view 2: direct win rate over the closed field --------------------
    stats = {}
    for x in labels:
        tw = tg = 0.0
        W = L = D = 0
        for y in labels:
            if x == y or (x, y) not in H:
                continue
            w, dr, g = H[(x, y)]
            tw += w + 0.5 * dr
            tg += g
            if w > g / 2:
                W += 1
            elif w < g / 2:
                L += 1
            else:
                D += 1
        lo, hi = wilson(tw, int(tg))
        stats[x] = {"score": tw / tg if tg else 0.0, "games": int(tg),
                    "W": W, "L": L, "D": D, "lo": lo, "hi": hi}

    by_score = sorted(labels, key=lambda k: -stats[k]["score"])
    wr_rank = {k: i + 1 for i, k in enumerate(by_score)}

    # --- view 1: parse the BT table elo_tournament.py already wrote -------
    bt_rank, bt_elo = {}, {}
    if tbl.exists():
        for ln in tbl.read_text().splitlines():
            m = re.match(r"^\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|\s*\*{0,2}([\d.]+)",
                         ln)
            if m:
                bt_rank[m.group(2).strip()] = int(m.group(1))
                bt_elo[m.group(2).strip()] = float(m.group(3))

    agree = None
    if len(bt_rank) == n:
        d2 = sum((bt_rank[k] - wr_rank[k]) ** 2 for k in labels)
        agree = 1 - 6 * d2 / (n * (n * n - 1)) if n > 1 else 1.0

    out = d / "rankings.md"
    gp = rows[0]["games"] if rows else 0
    with out.open("w") as fh:
        fh.write(f"# Playoff rankings - {n} entrants, {len(rows)} pairs, "
                 f"{gp} games per pair\n\n")
        fh.write("Two views of the same closed round-robin.\n\n"
                 "**Bradley-Terry** is the maximum-likelihood rating fitted "
                 "over the whole win matrix (bootstrap 95% CIs). **Direct win "
                 "rate** is each entrant's raw score over the field, with a "
                 "Wilson 95% interval.\n\n"
                 "In a balanced round-robin these agree by construction: every "
                 "entrant has the same schedule, so BT has no opponent-strength "
                 "correction to make. They are shown together as a consistency "
                 "check, not as independent evidence - a disagreement means the "
                 "table is incomplete, and BT is then the one to trust.\n\n")
        if agree is not None:
            fh.write(f"Spearman(BT, win rate) = **{agree:+.4f}**"
                     + (" - identical ordering.\n\n" if agree > 0.9999
                        else " - **they disagree; check coverage.**\n\n"))
        fh.write("| BT # | WR # | entrant | BT Elo | direct score% | "
                 "95% CI | W-L-D | games |\n")
        fh.write("|---:|---:|---|---:|---:|---|---|---:|\n")
        for k in sorted(labels, key=lambda k: bt_rank.get(k, wr_rank[k])):
            s = stats[k]
            fh.write(f"| {bt_rank.get(k,'-')} | {wr_rank[k]} | `{k}` | "
                     f"{bt_elo.get(k,float('nan')):.0f} | "
                     f"**{100*s['score']:.1f}%** | "
                     f"[{100*s['lo']:.1f}, {100*s['hi']:.1f}] | "
                     f"{s['W']}-{s['L']}-{s['D']} | {s['games']} |\n")

        fh.write(f"\n\n## Head-to-head (row's score% vs column)\n\n")
        short = {k: str(bt_rank.get(k, wr_rank[k])) for k in labels}
        ordered = sorted(labels, key=lambda k: bt_rank.get(k, wr_rank[k]))
        fh.write("| |" + "|".join(short[k] for k in ordered) + "|\n")
        fh.write("|---|" + "---|" * len(ordered) + "\n")
        for x in ordered:
            cells = []
            for y in ordered:
                if x == y:
                    cells.append("—")
                elif (x, y) in H:
                    w, dr, g = H[(x, y)]
                    cells.append(f"{round(100*(w+0.5*dr)/g)}")
                else:
                    cells.append("?")
            fh.write(f"| **{short[x]}** |" + "|".join(cells) + "|\n")
        fh.write("\n")
        for k in ordered:
            fh.write(f"- **{short[k]}** = `{k}`\n")

    print(f"wrote {out}")
    if agree is not None:
        print(f"Spearman(BT, win rate) = {agree:+.4f}")
    print(f"\nTop 5 by direct win rate:")
    for i, k in enumerate(by_score[:5], 1):
        s = stats[k]
        print(f"  {i}. {k:30s} {100*s['score']:5.1f}%  "
              f"{s['W']}-{s['L']}-{s['D']}  (BT #{bt_rank.get(k,'-')})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
