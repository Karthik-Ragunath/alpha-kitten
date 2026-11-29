#!/usr/bin/env bash
# Playoff: a deep, CLOSED round-robin over the super Elo's top N.
#
# WHY THIS EXISTS, and how it differs from the super Elo:
#   The super Elo fits Bradley-Terry over all 50 entrants, so a rating is an
#   expected score against the WHOLE population - including the weak half.
#   A_grpo_final took rank 1 there largely on 61.8% against ranks 21-50, while
#   losing its direct match to ranks 2, 3, 11 and 14. Removing the weak field
#   from the fit answers a different and sharper question: who beats the
#   agents that are actually contenders.
#
#   super Elo : 50 entrants, 1,225 pairs,   500 games/pair,  612,500 games
#   playoff   : 20 entrants,   190 pairs, 2,000 games/pair,  380,000 games
#
#   Per-pair precision quadruples (+/-4.4pp -> +/-2.2pp at 95%), which is what
#   decides who-beats-whom. Note each entrant plays FEWER total games than in
#   the super Elo (38,000 vs 24,500 - actually more here, but at 7 entrants it
#   would have been fewer); the point of the playoff is the field composition
#   and the per-pair depth, not the per-entrant sample.
#
# Emits TWO views (scripts/rerun/playoff_views.py):
#   1. Bradley-Terry  - elo_table.md, as everywhere else
#   2. direct win rate over the closed field
#   In a balanced round-robin these agree exactly (Spearman +1.0000 measured
#   on the top-20 re-slice). They are printed together as a coverage check:
#   if they ever disagree, a pair is missing and BT is the one to trust.
#
# Reuses the SAME sharding + batching path as every other tournament
# (elo_tournament.py --shard/--batch-games, merge_shards.py coverage check),
# so results are comparable with the qualifiers and the super Elo.
#
# Usage (inside tmux):
#   bash scripts/rerun/run_playoff.sh
#   TOP=14 bash scripts/rerun/run_playoff.sh          # smaller field
#   TOP=5 GAMES=20 SHARDS=2 bash scripts/rerun/run_playoff.sh   # smoke
set -uo pipefail

cd "$(dirname "$0")/../.." || exit 1

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
RERUN="${RERUN:-$REPO/runs}"
CAMPAIGN=${CAMPAIGN:-$(cat "$RERUN/LATEST_CAMPAIGN")}
ABL=$CAMPAIGN/ablations

TOP=${TOP:-20}                 # how many of the super Elo's top to replay
GAMES=${GAMES:-2000}           # games per pair (super Elo used 500)
SHARDS=${SHARDS:-8}            # 8 is the top of the measured throughput curve
TDEVICE=${TDEVICE:-cuda}       # NEVER cpu - CPU play is ~60x slower
TBATCH=${TBATCH:-50}
TTHREADS=${TTHREADS:-2}
SUPER_TABLE=${SUPER_TABLE:-}   # default: this campaign's super Elo
SUPER_MAN=${SUPER_MAN:-$ABL/super-entrants.tsv}
OUTDIR=${OUTDIR:-$ABL/playoff}

STAMP=$(date +%Y%m%d_%H%M%S)
OUT=$OUTDIR/playoff-$STAMP
mkdir -p "$OUT"
# A smoke run (OUTDIR elsewhere) keeps its narration out of the campaign log.
if [ "$OUTDIR" = "$ABL/playoff" ]; then LOG=$ABL/playoff.log; else LOG=$OUT/playoff.log; fi

say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
hr()  { echo "==================================================================" | tee -a "$LOG"; }
die() { say "FATAL: $*"; exit 1; }

hr; say "PLAYOFF - closed round-robin over the super Elo top $TOP"
say "  campaign : $CAMPAIGN"
say "  out      : $OUT"
say "  git      : $(git rev-parse --short HEAD 2>/dev/null || echo '?')"

# ---- locate the super Elo table ------------------------------------------
if [ -z "$SUPER_TABLE" ]; then
    SUPER_TABLE=$ABL/RESULTS/super-elo-elo_table.md
    [ -f "$SUPER_TABLE" ] || SUPER_TABLE=$(ls -1t "$ABL"/super-elo/elo-*/elo_table.md 2>/dev/null | head -1)
fi
[ -f "$SUPER_TABLE" ] || die "no super Elo table found (set SUPER_TABLE=)"
[ -f "$SUPER_MAN" ]   || die "no entrant manifest at $SUPER_MAN"
say "  table    : $SUPER_TABLE"

# ---- build the field: top N by super Elo rank ----------------------------
MAN=$OUT/entrants.tsv
python3 - "$SUPER_TABLE" "$SUPER_MAN" "$TOP" "$MAN" <<'PY' || exit 1
import re, sys
tbl, man, top_n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
paths = dict(l.rstrip("\n").split("\t") for l in open(man) if l.strip())
rows = []
for line in open(tbl):
    m = re.match(r"^\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|\s*\*{0,2}([\d.]+)", line)
    if m and m.group(2).strip() in paths:
        rows.append((int(m.group(1)), m.group(2).strip()))
rows.sort()
sel = rows[:top_n]
if len(sel) < top_n:
    sys.exit(f"only {len(sel)} ranked entrants resolvable, need {top_n}")
with open(out, "w") as fh:
    for _, n in sel:
        fh.write(f"{n}\t{paths[n]}\n")
print(f"  field: {len(sel)} entrants, super ranks "
      f"{sel[0][0]}-{sel[-1][0]}")
PY
[ -s "$MAN" ] || die "empty entrant manifest"

# ---- guards: no duplicate names or paths, every checkpoint exists --------
n_entr=$(wc -l < "$MAN")
[ "$n_entr" -eq "$TOP" ] || die "manifest has $n_entr entrants, expected $TOP"
[ "$(cut -f1 "$MAN" | sort -u | wc -l)" -eq "$TOP" ] || die "duplicate entrant NAME in $MAN"
[ "$(cut -f2 "$MAN" | sort -u | wc -l)" -eq "$TOP" ] || die "duplicate checkpoint PATH in $MAN"
while IFS=$'\t' read -r name ckpt; do
    [ -f "$ckpt" ] || die "checkpoint missing for $name: $ckpt"
done < "$MAN"

EARGS=()
while IFS=$'\t' read -r name ckpt; do
    EARGS+=(--entrant "$name:super_agent:$ckpt")
done < "$MAN"

N_PAIRS=$(( TOP * (TOP - 1) / 2 ))
say "  $TOP entrants, $N_PAIRS pairs x $GAMES games = $(( N_PAIRS * GAMES )) games"
say "  device=$TDEVICE batch=$TBATCH shards=$SHARDS threads=$TTHREADS"
cut -f1 "$MAN" | tr '\n' ' ' | sed 's/^/  field: /' | tee -a "$LOG"; echo | tee -a "$LOG"

# ---- shard, wait for ALL, merge with coverage check, then one fit pass ----
pids=(); rc=0
if [ "$SHARDS" -gt 1 ]; then
    for i in $(seq 0 $((SHARDS - 1))); do
        ( OMP_NUM_THREADS=$TTHREADS PYTHONUNBUFFERED=1 PYTHONPATH=. \
          python scripts/elo_tournament.py --base-game-only --log-moves \
            --device "$TDEVICE" --batch-games "$TBATCH" \
            --resume --shard "$i/$SHARDS" \
            "${EARGS[@]}" --games "$GAMES" --out "$OUT/shard-$i" \
            > "$OUT/shard-$i.log" 2>&1 ) &
        pids+=($!)
    done
    say "  launched $SHARDS shards (pids: ${pids[*]})"
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    [ $rc -eq 0 ] || die "a shard failed - see $OUT/shard-*.log"
    python3 scripts/rerun/merge_shards.py "$OUT" "$N_PAIRS" \
        || die "merge/coverage check failed for $OUT"
    say "  all $SHARDS shards complete, $N_PAIRS pairs merged"
fi

# Fit pass: every pair is already in results.jsonl, so --resume skips all play
# and only fits Bradley-Terry + bootstrap CIs over the COMPLETE matrix.
say "  fitting Bradley-Terry over the complete win matrix"
OMP_NUM_THREADS=$TTHREADS PYTHONUNBUFFERED=1 PYTHONPATH=. \
  python scripts/elo_tournament.py --base-game-only \
    --device "$TDEVICE" --batch-games "$TBATCH" --resume "${EARGS[@]}" \
    --games "$GAMES" --out "$OUT" 2>&1 | tee -a "$LOG" | tail -30
[ -f "$OUT/elo_table.md" ] || die "no elo_table.md produced in $OUT"

# ---- the two views -------------------------------------------------------
python3 scripts/rerun/playoff_views.py "$OUT" 2>&1 | tee -a "$LOG" \
    || die "playoff_views.py failed"

# ---- collect ------------------------------------------------------------
# ONLY when writing to the campaign's real playoff dir. A smoke run points
# OUTDIR somewhere scratch, and must not drop 20-game tables into RESULTS/
# beside the real ones - which is exactly what the first version did.
if [ "$OUTDIR" != "$ABL/playoff" ]; then
    hr; say "SMOKE RUN (OUTDIR=$OUTDIR) - not collecting into RESULTS/"
    say "  tables   : $OUT/"
    say "  two views: $OUT/rankings.md"
    hr
    exit 0
fi

R=$ABL/RESULTS; mkdir -p "$R"
cp "$OUT/elo_table.md"   "$R/playoff-elo_table.md"
cp "$OUT/elo_table.csv"  "$R/playoff-elo_table.csv"  2>/dev/null
cp "$OUT/win_matrix.md"  "$R/playoff-win_matrix.md"  2>/dev/null
cp "$OUT/rankings.md"    "$R/playoff-rankings.md"
cp "$MAN"                "$R/playoff-entrants.tsv"

hr; say "PLAYOFF COMPLETE"
say "  two views  : $R/playoff-rankings.md"
say "  BT table   : $R/playoff-elo_table.md"
say "  win matrix : $R/playoff-win_matrix.md"
say "  raw        : $OUT/results.jsonl"
hr
