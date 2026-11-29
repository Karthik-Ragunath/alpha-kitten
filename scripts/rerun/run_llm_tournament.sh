#!/usr/bin/env bash
# LLM baseline: play a served LLM against the playoff's top 20, then fit the
# whole thing as ONE 21-entrant field.
#
# WHY THIS SHAPE: the playoff already holds 190 pairs among the top 20. Adding
# the LLM's 20 matchups completes a 21-entrant round-robin, so the LLM gets a
# real Bradley-Terry rating in the SAME table as the trained agents rather
# than a separate, incomparable number. The LLM plays fewer games per pair
# than the playoff did (it is ~1000x slower per move), which BT handles - it
# just gives the LLM a wider CI. That is honest and visible in the table.
#
# Separately it plays `random` and `rule_based`, which are NOT merged into the
# field (they never played the top 20 at this depth) and are reported as a
# standalone absolute anchor.
#
# Outputs, in the same formats as the playoff:
#   RESULTS/llm-elo_table.md        21-entrant Bradley-Terry
#   RESULTS/llm-rankings.md         BT + direct win rate + head-to-head matrix
#   RESULTS/llm-vs-baseline.md      LLM vs random / rule_based
#
# Usage (inside tmux), with the server already up:
#   bash scripts/rerun/run_llm_tournament.sh
#   GAMES=100 bash scripts/rerun/run_llm_tournament.sh        # faster
#   TOP=10 GAMES=40 OUTDIR=/tmp/smoke bash scripts/rerun/run_llm_tournament.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
RERUN="${RERUN:-$REPO/runs}"
CAMPAIGN=${CAMPAIGN:-$(cat "$RERUN/LATEST_CAMPAIGN")}
ABL=$CAMPAIGN/ablations

TOP=${TOP:-20}                 # must be <= the playoff's field size
GAMES=${GAMES:-200}            # per matchup; the playoff used 2000
BASE_URL=${BASE_URL:-http://127.0.0.1:30000}
MODEL=${MODEL:-qwen3-30b}
LLM_NAME=${LLM_NAME:-$MODEL}
BATCH=${BATCH:-64}
CONC=${CONC:-64}
MAXTOK=${MAXTOK:-1024}
TEMP=${TEMP:-0.0}
TDEVICE=${TDEVICE:-cuda}
OUTDIR=${OUTDIR:-$ABL/llm}

STAMP=$(date +%Y%m%d_%H%M%S)
# Name the run directory and every collected table after the MODEL. With more
# than one LLM benchmarked, a fixed "llm-" prefix silently overwrites the
# previous model's results.
OUT=$OUTDIR/$LLM_NAME-$STAMP
mkdir -p "$OUT"
if [ "$OUTDIR" = "$ABL/llm" ]; then LOG=$ABL/llm.log; else LOG=$OUT/llm.log; fi

say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
hr()  { echo "==================================================================" | tee -a "$LOG"; }
die() { say "FATAL: $*"; exit 1; }

hr; say "LLM BASELINE - $LLM_NAME vs the playoff top $TOP"
say "  campaign : $CAMPAIGN"
say "  out      : $OUT"
say "  server   : $BASE_URL  model=$MODEL temp=$TEMP max_tokens=$MAXTOK"
say "  git      : $(git rev-parse --short HEAD 2>/dev/null || echo '?')"

curl -s -m 5 "$BASE_URL/health" >/dev/null 2>&1 || die "no server at $BASE_URL"

# ---- locate the playoff we are extending ---------------------------------
PLAYOFF=${PLAYOFF:-$(ls -dt "$ABL"/playoff/playoff-*/ 2>/dev/null | head -1)}
[ -n "$PLAYOFF" ] && [ -f "${PLAYOFF%/}/results.jsonl" ] \
    || die "no playoff results.jsonl found (set PLAYOFF=<dir>)"
PLAYOFF=${PLAYOFF%/}
PF_PAIRS=$(wc -l < "$PLAYOFF/results.jsonl")
say "  playoff  : $PLAYOFF ($PF_PAIRS pairs)"

# ---- field: the playoff's own entrants -----------------------------------
MAN=$OUT/opponents.tsv
head -n "$TOP" "$PLAYOFF/entrants.tsv" \
  | awk -F'\t' '{printf "%s\tsuper_agent\t%s\n", $1, $2}' > "$MAN"
N=$(wc -l < "$MAN")
[ "$N" -eq "$TOP" ] || die "wanted $TOP opponents, manifest has $N"
while IFS=$'\t' read -r n _ c; do
    [ -f "$c" ] || die "checkpoint missing for $n: $c"
done < "$MAN"
EXP_PAIRS=$(( TOP * (TOP - 1) / 2 ))
[ "$PF_PAIRS" -ge "$EXP_PAIRS" ] \
    || die "playoff has $PF_PAIRS pairs, need $EXP_PAIRS for a top-$TOP field"
say "  field    : $TOP trained entrants, $GAMES games each"

# ---- 1. LLM vs the field -------------------------------------------------
say "STAGE 1: $LLM_NAME vs $TOP trained entrants"
PYTHONPATH=. python scripts/rerun/score_llm.py \
    --opponents "$MAN" --games "$GAMES" \
    --base-url "$BASE_URL" --model "$MODEL" --llm-name "$LLM_NAME" \
    --temperature "$TEMP" --max-tokens "$MAXTOK" \
    --batch-games "$BATCH" --concurrency "$CONC" --device "$TDEVICE" \
    --out "$OUT/vs-field" 2>&1 | tee -a "$LOG" | grep -E "^\s+\[|^wrote|variant"
[ -f "$OUT/vs-field/elo_pairs.jsonl" ] || die "stage 1 produced no pairs"
GOT=$(wc -l < "$OUT/vs-field/elo_pairs.jsonl")
[ "$GOT" -eq "$TOP" ] || die "stage 1 produced $GOT pairs, expected $TOP"

# ---- 2. LLM vs the fixed baselines (NOT merged into the field) ----------
say "STAGE 2: $LLM_NAME vs random and rule_based (absolute anchor)"
BMAN=$OUT/baselines.tsv
printf 'random\trandom\t\nrule_based\trule_based\t\n' > "$BMAN"
PYTHONPATH=. python scripts/rerun/score_llm.py \
    --opponents "$BMAN" --games "$GAMES" \
    --base-url "$BASE_URL" --model "$MODEL" --llm-name "$LLM_NAME" \
    --temperature "$TEMP" --max-tokens "$MAXTOK" \
    --batch-games "$BATCH" --concurrency "$CONC" --device "$TDEVICE" \
    --out "$OUT/vs-baseline" 2>&1 | tee -a "$LOG" | grep -E "^\s+\[|^wrote"

# ---- 3. merge into one 21-entrant field and fit --------------------------
say "STAGE 3: merging $EXP_PAIRS playoff pairs + $TOP LLM pairs -> one field"
FIT=$OUT/field
mkdir -p "$FIT"
python3 - "$PLAYOFF/results.jsonl" "$OUT/vs-field/elo_pairs.jsonl" \
         "$MAN" "$LLM_NAME" "$FIT/results.jsonl" <<'PY' || exit 1
import json, sys, itertools
pf, llm, man, name, out = sys.argv[1:6]
keep = {l.split("\t")[0] for l in open(man) if l.strip()}
rows = []
for ln in open(pf):
    r = json.loads(ln)
    if r["a"] in keep and r["b"] in keep:
        rows.append(r)
for ln in open(llm):
    rows.append(json.loads(ln))
labels = sorted(keep | {name})
seen = {frozenset((r["a"], r["b"])) for r in rows}
want = {frozenset(p) for p in itertools.combinations(labels, 2)}
missing = want - seen
if missing:
    sys.exit(f"field incomplete: {len(missing)} pair(s) missing, e.g. "
             f"{[tuple(m) for m in list(missing)[:3]]}")
if len(seen) != len(rows):
    sys.exit(f"duplicate pairs: {len(rows)} rows but {len(seen)} distinct")
with open(out, "w") as fh:
    for r in rows:
        fh.write(json.dumps(r) + "\n")
print(f"  merged {len(rows)} pairs over {len(labels)} entrants - complete")
PY

# Fit with the same Bradley-Terry code every other table uses.
PYTHONPATH=. python3 - "$FIT" "$LLM_NAME" <<'PY' || die "fit failed"
import json, sys
sys.path.insert(0, ".")
from scripts.elo_tournament import fit_elo_mle
d, name = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(f"{d}/results.jsonl") if l.strip()]
labels = sorted({r["a"] for r in rows} | {r["b"] for r in rows})
pr = {(r["a"], r["b"]): r for r in rows}
res = fit_elo_mle(labels, pr, n_bootstrap=500, rng_seed=42)
order = sorted(labels, key=lambda k: -res[k]["elo"])
gp = sorted({r["games"] for r in rows})
with open(f"{d}/elo_table.md", "w") as fh:
    fh.write(f"# LLM baseline - {len(labels)}-entrant field\n\n")
    fh.write(f"Bradley-Terry MLE with 500-sample bootstrap 95% CIs, centered "
             f"on mean 1200. Games per pair: {gp} (the LLM plays fewer than "
             f"the trained pairs, which widens its CI).\n\n")
    fh.write("| Rank | Entrant | Elo | 95% CI | W / D / L | Score% | |\n")
    fh.write("|---|---|---|---|---|---|---|\n")
    for i, k in enumerate(order, 1):
        v = res[k]
        w = sum((r["a_wins"] if r["a"] == k else r["b_wins"])
                for r in rows if k in (r["a"], r["b"]))
        g = sum(r["games"] for r in rows if k in (r["a"], r["b"]))
        # The marker goes in its own trailing column. Putting it inside the
        # NAME cell breaks every downstream parser that reads entrant names
        # out of this table (playoff_views.py did exactly that).
        star = " **<-- LLM**" if k == name else ""
        fh.write(f"| {i} | {k} | **{v['elo']:.0f}** | "
                 f"[{v['ci_low']:.0f}, {v['ci_high']:.0f}] | "
                 f"{w} / 0 / {g-w} | {100*w/g:.1f}% |{star}\n")
rank = order.index(name) + 1
print(f"  {name} ranks {rank} of {len(labels)}  "
      f"(Elo {res[name]['elo']:.0f} "
      f"[{res[name]['ci_low']:.0f}, {res[name]['ci_high']:.0f}])")
PY

python3 scripts/rerun/playoff_views.py "$FIT" 2>&1 | tee -a "$LOG"

# ---- collect -------------------------------------------------------------
if [ "$OUTDIR" != "$ABL/llm" ]; then
    hr; say "SMOKE RUN - not collecting into RESULTS/"; say "  $OUT"; hr; exit 0
fi
R=$ABL/RESULTS; mkdir -p "$R"
cp "$FIT/elo_table.md"               "$R/llm-$LLM_NAME-elo_table.md"
cp "$FIT/rankings.md"                "$R/llm-$LLM_NAME-rankings.md"
cp "$OUT/vs-baseline/llm_results.md" "$R/llm-$LLM_NAME-vs-baseline.md"
cp "$OUT/vs-field/llm_results.md"    "$R/llm-$LLM_NAME-vs-field.md"

hr; say "LLM BASELINE COMPLETE"
say "  21-entrant Elo : $R/llm-$LLM_NAME-elo_table.md"
say "  two views + H2H: $R/llm-$LLM_NAME-rankings.md"
say "  vs baselines   : $R/llm-$LLM_NAME-vs-baseline.md"
hr
