#!/usr/bin/env python3
"""Decide whether the super-Elo top group needs a deeper playoff.

The playoff exists to separate entrants the super Elo could not. If rank 1's
95%% CI does not overlap anyone else's in the top group, the ordering is
already settled and replaying those pairs at 2,000 games/pair buys nothing.

Overlap test: rank 1 is separated from entrant i iff
    lower_bound(rank 1) > upper_bound(i)
If that holds for every i in the top group, no playoff is needed.

Exit 0  -> playoff IS needed (and the top-N entrants are printed as TSV)
Exit 1  -> not needed
Exit 2  -> usage / parse error
"""
import re
import sys

ROW = re.compile(
    r"\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|\s*\*{0,2}([\d.]+)\*{0,2}\s*\|"
    r"\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]\s*\|"
)


def main() -> int:
    if len(sys.argv) not in (3, 4):
        print(__doc__)
        print("usage: playoff_needed.py <elo_table.md> <entrants.tsv> [top_n]")
        return 2
    tbl, man = sys.argv[1], sys.argv[2]
    top_n = int(sys.argv[3]) if len(sys.argv) == 4 else 7

    paths = dict(l.rstrip("\n").split("\t") for l in open(man) if l.strip())
    rows = []
    for line in open(tbl):
        m = ROW.match(line)
        if m and m.group(2) in paths:
            rows.append((m.group(2), float(m.group(3)),
                         float(m.group(4)), float(m.group(5))))
    if len(rows) < 2:
        print(f"could not parse >=2 ranked rows from {tbl}", file=sys.stderr)
        return 2

    top = rows[:top_n]
    leader, l_elo, l_lo, _ = top[0]
    contenders = [(n, e, lo, hi) for n, e, lo, hi in top[1:] if hi >= l_lo]

    if not contenders:
        runner = top[1]
        print(f"no playoff: {leader} ({l_elo:.0f}, CI lower {l_lo:.0f}) is clear "
              f"of {runner[0]} ({runner[1]:.0f}, CI upper {runner[3]:.0f})",
              file=sys.stderr)
        return 1

    print(f"playoff: {leader} (CI lower {l_lo:.0f}) overlaps "
          f"{len(contenders)} entrant(s): "
          + ", ".join(f"{n} (CI upper {hi:.0f})" for n, _, _, hi in contenders),
          file=sys.stderr)
    for name, _, _, _ in top:
        print(f"{name}\t{paths[name]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
