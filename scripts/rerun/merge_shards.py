#!/usr/bin/env python3
"""Merge sharded elo_tournament results into the parent output directory.

Each shard of a tournament writes its own results.jsonl (concurrent appends to
one file would interleave). This concatenates them, de-duplicating on the
(a, b) pair key, so the parent directory holds the complete win matrix and a
follow-up `--resume` run fits Elo without replaying anything.

Idempotent: the parent's own results.jsonl is folded in last, so re-running
the merge after a partial re-shard keeps whatever was already there.
"""
import glob
import json
import os
import sys


def main() -> int:
    if len(sys.argv) not in (2, 3):
        print(__doc__)
        print("usage: merge_shards.py <tournament-out-dir> [expected_pairs]")
        return 2
    out = sys.argv[1]
    expected = int(sys.argv[2]) if len(sys.argv) == 3 else None
    shard_files = sorted(glob.glob(os.path.join(out, "shard-*", "results.jsonl")))
    parent = os.path.join(out, "results.jsonl")

    seen: dict[tuple[str, str], str] = {}
    for path in shard_files + [parent]:
        if not os.path.exists(path):
            continue
        for line in open(path):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            seen[(rec["a"], rec["b"])] = line

    with open(parent, "w") as fh:
        for line in seen.values():
            fh.write(line + "\n")
    print(f"  merged {len(seen)} pairs from {len(shard_files)} shards -> {parent}")
    if expected is not None and len(seen) != expected:
        # A shard that died quietly, or a mis-specified --shard I/N, shows up
        # here as a short table. Fitting Elo on it would succeed and be wrong.
        print(f"  COVERAGE ERROR: expected {expected} pairs, have {len(seen)}",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
