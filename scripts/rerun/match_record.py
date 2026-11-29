#!/usr/bin/env python3
"""Rank a tournament by MATCHES won instead of games won.

Every Elo table in this campaign ranks by total games won, because that is
what Bradley-Terry maximises - a game is a game, regardless of which matchup
it came from. That rewards MARGIN. An entrant that crushes a few opponents and
loses narrowly to many can outrank one that beats almost everybody slightly.

The playoff shows this plainly: A_grpo_final ranks 2nd on 53.89% while holding
an 8-11 match record, because its wins average 64.6% and its losses only 46.1%
- 379 more games won out of 38,000 than B-grpo_grpo_g1120000, which went 18-1.

Neither ranking is wrong. They answer different questions:
  "who wins the most games against this field?"  -> the Elo table
  "who beats the most opponents?"                -> this table
Report both; the disagreement between them IS the non-transitivity result.

  python scripts/rerun/match_record.py <tournament_dir> [out.md]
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
    if len(sys.argv) not in (2, 3):
        print(__doc__)
        return 2
    d = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) == 3 else d / "match_record.md"
    res = d / "results.jsonl"
    if not res.exists():
        print(f"no results.jsonl in {d}", file=sys.stderr)
        return 2

    rows = [json.loads(l) for l in res.read_text().splitlines() if l.strip()]
    labels = sorted({r["a"] for r in rows} | {r["b"] for r in rows})
    n = len(labels)
    expected = n * (n - 1) // 2
    if len(rows) != expected:
        print(f"WARNING: {len(rows)} pairs, expected {expected} for {n} "
              f"entrants - not a complete round robin", file=sys.stderr)

    # Elo ranking, for the side-by-side comparison
    elo_rank, elo_val = {}, {}
    tbl = d / "elo_table.md"
    if tbl.exists():
        for ln in tbl.read_text().splitlines():
            m = re.match(r"^\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|\s*\*{0,2}([\d.]+)",
                         ln)
            if m:
                elo_rank[m.group(2).strip()] = int(m.group(1))
                elo_val[m.group(2).strip()] = float(m.group(3))

    st = {k: {"W": 0, "L": 0, "T": 0, "gw": 0.0, "gn": 0,
              "best": 0.0, "worst": 1.0, "wm": [], "lm": []} for k in labels}
    for r in rows:
        for me, opp in ((r["a"], r["b"]), (r["b"], r["a"])):
            w = r["a_wins"] if r["a"] == me else r["b_wins"]
            g = r["games"]
            p = (w + 0.5 * r["draws"]) / g
            s = st[me]
            s["gw"] += w + 0.5 * r["draws"]
            s["gn"] += g
            s["best"] = max(s["best"], p)
            s["worst"] = min(s["worst"], p)
            if p > 0.5:
                s["W"] += 1
                s["wm"].append(p)
            elif p < 0.5:
                s["L"] += 1
                s["lm"].append(p)
            else:
                s["T"] += 1

    # Rank by matches won, then by games won as the tiebreak.
    order = sorted(labels, key=lambda k: (-st[k]["W"],
                                          -st[k]["gw"] / st[k]["gn"]))
    mrank = {k: i + 1 for i, k in enumerate(order)}

    gp = sorted({r["games"] for r in rows})
    with out.open("w") as fh:
        fh.write(f"# Ranked by MATCHES won - {n} entrants, {len(rows)} "
                 f"matchups, {gp} games per matchup\n\n")
        fh.write("A matchup is one win for whoever took more than half the "
                 "games in it. This ranks by **matches won**, tie-broken by "
                 "games won.\n\n"
                 "The Elo column ranks by **games** won (what Bradley-Terry "
                 "maximises), which rewards margin: an entrant that crushes a "
                 "few opponents and loses narrowly to many can outrank one "
                 "that beats almost everybody slightly. Where the two columns "
                 "disagree, the field is non-transitive and no single number "
                 "captures it.\n\n")
        fh.write("| M# | Elo# | shift | entrant | W-L-T | match win% | "
                 "games% | 95% CI | mean margin (win / loss) | best | worst |"
                 "\n|---:|---:|---:|---|---|---:|---:|---|---|---:|---:|\n")
        for k in order:
            s = st[k]
            played = s["W"] + s["L"] + s["T"]
            lo, hi = wilson(s["gw"], s["gn"])
            er = elo_rank.get(k)
            sh = f"{er - mrank[k]:+d}" if er else "-"
            wm = (f"{100*sum(s['wm'])/len(s['wm']):.1f}%" if s["wm"] else "-")
            lm = (f"{100*sum(s['lm'])/len(s['lm']):.1f}%" if s["lm"] else "-")
            fh.write(f"| {mrank[k]} | {er or '-'} | {sh} | `{k}` | "
                     f"**{s['W']}-{s['L']}-{s['T']}** | "
                     f"{100*s['W']/played:.0f}% | "
                     f"{100*s['gw']/s['gn']:.1f}% | "
                     f"[{100*lo:.1f}, {100*hi:.1f}] | {wm} / {lm} | "
                     f"{100*s['best']:.0f}% | {100*s['worst']:.0f}% |\n")

        moved = [(k, elo_rank[k] - mrank[k]) for k in labels if k in elo_rank]
        moved.sort(key=lambda x: -abs(x[1]))
        big = [m for m in moved if abs(m[1]) >= 2]
        fh.write(f"\n## Disagreement with the Elo ranking\n\n")
        if not elo_rank:
            fh.write("No elo_table.md found in this directory.\n")
        elif not big:
            fh.write("No entrant moves 2 or more places. The two rankings "
                     "essentially agree.\n")
        else:
            fh.write(f"{len(big)} of {n} entrants move 2+ places:\n\n")
            for k, sh in big[:15]:
                s = st[k]
                fh.write(f"- `{k}`: Elo #{elo_rank[k]} -> match #{mrank[k]} "
                         f"({sh:+d}), record {s['W']}-{s['L']}-{s['T']}, "
                         f"{100*s['gw']/s['gn']:.1f}% of games\n")
        undef = [k for k in labels if st[k]["L"] == 0 and st[k]["W"] > 0]
        winl = [k for k in labels if st[k]["W"] == 0 and st[k]["L"] > 0]
        fh.write(f"\n**Undefeated:** "
                 f"{', '.join('`'+k+'`' for k in undef) or 'none'}\n")
        fh.write(f"\n**Won no match:** "
                 f"{', '.join('`'+k+'`' for k in winl) or 'none'}\n")

    print(f"wrote {out}")
    for k in order[:5]:
        s = st[k]
        print(f"  M#{mrank[k]:<2d} (Elo #{elo_rank.get(k,'-'):<2}) {k:30s} "
              f"{s['W']}-{s['L']}-{s['T']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
