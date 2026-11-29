#!/usr/bin/env bash
# ============================================================================
# PHASE-2 ABLATION: 4 recipes x 2 league branches, then qualify, then rank
# ============================================================================
# Recipes (A is already trained; only its qualifier is re-run):
#
#   A        5 specialists + rule_based | 30 fixed opponents   [TRAINED]
#   A-plus   same as A, diversity SUSTAINED (--min-fixed-fraction 0.40)
#   B-grpo   6 GRPO stages as teachers  | GRPO ckpts only (26)
#   B-ppo    6 PPO  stages as teachers  | PPO  ckpts only (26)
#   D        random init                | random only (1)
#
# Phase 1 is NEVER retrained: every recipe reads the same
# $CAMPAIGN/phase1/checkpoints.
#
# SEQUENCING (the thing most likely to go wrong at high concurrency):
#   1. all 8 training runs must finish            <- hard barrier
#   2. a recipe's qualifier is gated on BOTH of ITS OWN branch finals
#   3. a qualifier's entrants are built ONLY from that recipe's own dirs,
#      from an explicit manifest, and asserted to contain no other recipe
#   4. only then the 50-entrant super Elo, then the playoff
#
# Usage (inside tmux), after derisk_concurrency.sh:
#   CONCURRENCY=6 bash scripts/rerun/run_ablation.sh
#   CONCURRENCY=6 RECIPES="D" bash scripts/rerun/run_ablation.sh     # subset
#   CONCURRENCY=6 STAGES=score bash scripts/rerun/run_ablation.sh    # scoring only
# ============================================================================
set -uo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
RERUN="${RERUN:-$REPO/runs}"
CAMPAIGN=${CAMPAIGN:-$(cat "$RERUN/LATEST_CAMPAIGN")}
ABL=$CAMPAIGN/ablations
P1=$CAMPAIGN/phase1/checkpoints

RECIPES=${RECIPES:-"A-plus B-grpo B-ppo D"}   # A is already trained
STAGES=${STAGES:-"train score"}
# Only the training stage schedules concurrent jobs. A scoring-only run has no
# use for it, so don't make STAGES=score fail on an unset training knob.
if [[ " $STAGES " == *" train "* ]]; then
    CONCURRENCY=${CONCURRENCY:?set CONCURRENCY from the derisk_concurrency.sh result}
else
    CONCURRENCY=${CONCURRENCY:-0}
fi
GAMES=${GAMES:-1250000}
SNAP=${SNAP:-10000}
EP=${EP:-ep250000}
QUAL_GAMES=${QUAL_GAMES:-300}      # games/pair in each recipe qualifier
SUPER_GAMES=${SUPER_GAMES:-500}    # games/pair in the 50-entrant super Elo
PLAYOFF_GAMES=${PLAYOFF_GAMES:-2000}
TOP_N=${TOP_N:-10}                 # checkpoints each recipe contributes
# Tournament execution. The scoring stage plays MoE super-agents.
#
# Measured on an idle box, one pair of 200 games, single process:
#   CPU, 1 game at a time          ~ 1,200 games/h   (what shipped originally)
#   GPU, 1 game at a time          ~23,600 games/h
#   GPU, --batch-games 50          ~73,500 games/h   <- default
# Batching advances B games in lockstep so each agent does ONE forward per
# step instead of B batch-1 forwards; the GPU costs almost the same for 50
# positions as for 1, so nearly all the saving is in not making the call.
#
# Batching also changes where the GPU saturates. Aggregate games/h at
# --batch-games 50 over concurrent processes: 1 -> 73.5k, 2 -> 74.6k,
# 3 -> 84.3k, 4 -> 87.2k, 6 -> 93.3k, 8 -> 96.2k. Eight processes buy only
# 31% over one, so shard counts are now LOW; sharding was mostly a way to
# keep a latency-bound GPU busy, and batching does that better.
TDEVICE=${TDEVICE:-cuda}           # torch device for super_agent entrants
TBATCH=${TBATCH:-50}               # games advanced in lockstep per pair
TTHREADS=${TTHREADS:-2}            # OMP threads per shard
QUAL_SHARDS=${QUAL_SHARDS:-2}      # per recipe; x5 recipes = 10 procs (~97k/h)
SUPER_SHARDS=${SUPER_SHARDS:-8}    # single job; 8 is the top of the curve
PLAYOFF_SHARDS=${PLAYOFF_SHARDS:-7}   # only 21 pairs; 7 is 3 pairs each
PLAYOFF=${PLAYOFF:-auto}
PLAYOFF_TOP=${PLAYOFF_TOP:-7}
DISTILL_S1=${DISTILL_S1:-2500}     # overridable so the chain can be smoke-tested
DISTILL_S2=${DISTILL_S2:-1250}
DISTILL_GAMES=${DISTILL_GAMES:-500}

# 10 checkpoints per branch, evenly spaced over 1.25M (all are multiples of
# the 10k checkpoint interval). Same grid for every recipe, so no recipe is
# advantaged by a luckier sampling of its own curve.
QUAL_GRID=${QUAL_GRID:-"120000 250000 370000 500000 620000 750000 870000 1000000 1120000"}

mkdir -p "$ABL"
LOG="$ABL/ablation.log"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
hr()  { echo "==================================================================" | tee -a "$LOG"; }
die() { say "FATAL: $*"; exit 1; }

hr; say "PHASE-2 ABLATION"
say "  campaign    : $CAMPAIGN"
say "  ablations   : $ABL"
say "  recipes     : $RECIPES    stages: $STAGES"
say "  concurrency : $CONCURRENCY    games/run: $GAMES"
say "  git         : $(cd "$REPO" && git rev-parse --short HEAD)"
hr

cd "$REPO"

# --------------------------------------------------------------- helpers ---
# Where a recipe's branch lives. Recipe A is the production run itself.
branch_dir() { # $1=recipe $2=algo
    if [ "$1" = "A" ]; then echo "$CAMPAIGN/phase2-$2"; else echo "$ABL/$1/phase2-$2"; fi
}
final_ckpt() { # $1=recipe $2=algo -> path or empty
    ls -t "$(branch_dir "$1" "$2")"/training-*/checkpoints/super_agent_"$2"_final.pt 2>/dev/null | head -1
}
distilled_ckpt() { # $1=recipe -> path or empty
    ls -t "$(branch_dir "$1" grpo)"/training-*/checkpoints/super_agent_distilled.pt 2>/dev/null | head -1
}
ckpt_at() { # $1=recipe $2=algo $3=game -> path or empty
    local d; d=$(dirname "$(final_ckpt "$1" "$2")" 2>/dev/null) || return 1
    [ -n "$d" ] && [ -f "$d/super_agent_$2_g$3.pt" ] && echo "$d/super_agent_$2_g$3.pt"
}

ALL_GRPO_GRID=$(seq 10000 10000 250000 | paste -sd,)

# Per-recipe training arguments. Keep every recipe identical except the one
# thing it varies, and assert the resolved pool size so a silent mismatch
# cannot slip through.
recipe_args() { # $1=recipe $2=algo
    local r=$1 algo=$2
    local common="--games $GAMES --algo $algo --block-size 64 --vectorized \
--concurrent-blocks 8 --drift-ceiling 2.0 --kl-target 0.05 --ewc-lambda 0 \
--snapshot-interval $SNAP --checkpoint-interval $SNAP --base-game-only --log-moves"
    [ "$algo" = grpo ] && common="$common --group-size 64"

    case "$r" in
      A-plus)
        echo "$common --d-model 512 --rule-based-expert --min-fixed-fraction 0.40 \
--ppo-ckpt $P1/ppo_$EP.pt --grpo-ckpt $P1/grpo_$EP.pt --dpo-ckpt $P1/dpo_$EP.pt \
--sac-ckpt $P1/sac_$EP.pt --dream-ckpt $P1/dream_$EP.pt --expect-pool-size 30" ;;
      B-grpo)
        echo "$common --d-model 512 \
--teacher-set grpo:grpo_s020:$P1/grpo_ep20000.pt \
--teacher-set grpo:grpo_s050:$P1/grpo_ep50000.pt \
--teacher-set grpo:grpo_s100:$P1/grpo_ep100000.pt \
--teacher-set grpo:grpo_s150:$P1/grpo_ep150000.pt \
--teacher-set grpo:grpo_s200:$P1/grpo_ep200000.pt \
--teacher-set grpo:grpo_s250:$P1/grpo_ep250000.pt \
--grpo-ckpt $P1/grpo_$EP.pt --league-algos grpo --no-rule-based-opponent \
--league-grid $ALL_GRPO_GRID --expect-pool-size 26" ;;
      B-ppo)
        echo "$common --d-model 512 \
--teacher-set ppo:ppo_s020:$P1/ppo_ep20000.pt \
--teacher-set ppo:ppo_s050:$P1/ppo_ep50000.pt \
--teacher-set ppo:ppo_s100:$P1/ppo_ep100000.pt \
--teacher-set ppo:ppo_s150:$P1/ppo_ep150000.pt \
--teacher-set ppo:ppo_s200:$P1/ppo_ep200000.pt \
--teacher-set ppo:ppo_s250:$P1/ppo_ep250000.pt \
--ppo-ckpt $P1/ppo_$EP.pt --league-algos ppo --no-rule-based-opponent \
--league-grid $ALL_GRPO_GRID --expect-pool-size 26" ;;
      D)
        # NOTE: $args is word-split unquoted at the launch site, so '' would
        # reach argparse as the literal two-character token "''", not as an
        # empty string. An explicit sentinel that matches no algorithm name
        # gives the same empty pool without relying on that accident.
        echo "$common --skip-distillation --init-ckpt $ABL/D/super_agent_random_init.pt \
--league-algos __none__ --no-rule-based-opponent --expect-pool-size 1" ;;
      *) die "unknown recipe $r" ;;
    esac
}

# The GRPO branch distills; the PPO branch reuses that distillation so both
# branches of a recipe start from byte-identical weights. D has no
# distillation, so both of its branches start from one minted random init.
distill_args() { # $1=recipe $2=algo
    local r=$1 algo=$2
    [ "$r" = "D" ] && { echo ""; return; }   # already has --skip-distillation
    if [ "$algo" = grpo ]; then
        echo "--distill-v2 --distill-stage1-steps $DISTILL_S1 --distill-stage2-steps $DISTILL_S2 --distill-games $DISTILL_GAMES"
    else
        echo "--skip-distillation --init-ckpt $(distilled_ckpt "$r")"
    fi
}

# =============================== TRAINING ==================================
if [[ " $STAGES " == *" train "* ]]; then
hr; say "STAGE 1: training"

# ---- preflight: every checkpoint every recipe needs must already exist ----
say "preflight"
for a in ppo grpo dpo sac dream; do
    [ -f "$P1/${a}_$EP.pt" ] || die "missing Phase-1 teacher $P1/${a}_$EP.pt"
done
for g in 20000 50000 100000 150000 200000 250000; do
    for a in grpo ppo; do
        [ -f "$P1/${a}_ep${g}.pt" ] || die "missing B-twin teacher $P1/${a}_ep${g}.pt"
    done
done
say "  all Phase-1 checkpoints present"

# ---- D's shared random init, minted once ----------------------------------
if [[ " $RECIPES " == *" D "* ]]; then
    mkdir -p "$ABL/D"
    if [ ! -f "$ABL/D/super_agent_random_init.pt" ]; then
        say "minting D's shared random init (BOTH D branches start from this one file)"
        PYTHONPATH=. python scripts/mint_random_init.py \
            --out "$ABL/D/super_agent_random_init.pt" --num-experts 6 --d-model 512 \
            2>&1 | grep -v Warning | tee -a "$LOG"
    else
        say "D random init already present, reusing it"
    fi
fi

# ---- build the job list ----------------------------------------------------
JOBS=()
for r in $RECIPES; do for algo in grpo ppo; do JOBS+=("$r:$algo"); done; done
say "jobs: ${JOBS[*]}"

declare -A PIDOF=()
launched=0; finished=0; failed=0

dep_ready() {  # $1 = recipe:algo
    local r=${1%%:*} algo=${1##*:}
    [ "$algo" = grpo ] && return 0            # grpo branches have no dependency
    [ "$r" = "D" ] && return 0                # D's branches are independent
    [ -n "$(distilled_ckpt "$r")" ]           # ppo waits for its OWN sibling
}

launch() {  # $1 = recipe:algo
    local job=$1 r=${job%%:*} algo=${job##*:}
    local out; out=$(branch_dir "$r" "$algo"); mkdir -p "$out/wandb"
    local args; args="$(recipe_args "$r" "$algo") $(distill_args "$r" "$algo")"
    say "  LAUNCH $job -> $out"
    # shellcheck disable=SC2086
    PYTHONUNBUFFERED=1 PYTHONPATH=. nohup python scripts/train_phase2.py $args \
        --output-base "$out" --experiment-name "abl-$r-$algo" \
        --wandb-project RL-Game --wandb-run-name "abl-$r-$algo" \
        --wandb-dir "$out/wandb" --device cuda \
        > "$out/train-stdout.log" 2>&1 &
    PIDOF[$job]=$!
}

QUEUE=("${JOBS[@]}")
while [ ${#QUEUE[@]} -gt 0 ] || [ ${#PIDOF[@]} -gt 0 ]; do
    # reap
    for job in "${!PIDOF[@]}"; do
        if ! kill -0 "${PIDOF[$job]}" 2>/dev/null; then
            wait "${PIDOF[$job]}" 2>/dev/null; rc=$?
            unset "PIDOF[$job]"
            if [ -n "$(final_ckpt "${job%%:*}" "${job##*:}")" ]; then
                finished=$((finished+1)); say "  DONE  $job"
            else
                failed=$((failed+1)); say "  FAIL  $job (rc=$rc) -> $(branch_dir "${job%%:*}" "${job##*:}")/train-stdout.log"
            fi
        fi
    done
    # launch
    progress=0
    for idx in "${!QUEUE[@]}"; do
        [ ${#PIDOF[@]} -ge "$CONCURRENCY" ] && break
        job=${QUEUE[$idx]}; r=${job%%:*}; algo=${job##*:}
        if [ -n "$(final_ckpt "$r" "$algo")" ]; then
            say "  SKIP  $job (final checkpoint already exists)"
            unset "QUEUE[$idx]"; QUEUE=("${QUEUE[@]}"); progress=1; break
        fi
        if dep_ready "$job"; then
            launch "$job"; launched=$((launched+1))
            unset "QUEUE[$idx]"; QUEUE=("${QUEUE[@]}"); progress=1; break
        fi
    done
    [ "$progress" = 0 ] && sleep 30
done

say "training finished: launched=$launched ok=$finished failed=$failed"
[ "$failed" -gt 0 ] && die "a training run failed; fix it and re-run (the script is resumable)"
fi

# ========================= HARD BARRIER + SCORING ==========================
# run_tournament <out> <games> <shards> <logfile> -- <entrant args...>
#
# Splits the pair list across `shards` concurrent processes, merges their
# results, then runs one fit pass over the merged win matrix.
#
# Safe to shard because elo_tournament.py reseeds torch+numpy from each pair's
# own seed, and that seed depends on the pair's index in the FULL pair list.
# Verified byte-identical: 4 entrants / 6 pairs, serial vs 3 shards.
run_tournament() {
    local out=$1 games=$2 shards=$3 logf=$4; shift 4; [ "$1" = "--" ] && shift
    local eargs=("$@") pids=() rc=0 i
    mkdir -p "$out"
    # every pair of entrants must appear exactly once in the merged results
    local n_entr=$(( ${#eargs[@]} / 2 ))
    local n_pairs=$(( n_entr * (n_entr - 1) / 2 ))

    if [ "$shards" -gt 1 ]; then
        say "  $(basename "$out"): $shards shards on $TDEVICE"
        for i in $(seq 0 $((shards - 1))); do
            ( OMP_NUM_THREADS=$TTHREADS PYTHONUNBUFFERED=1 PYTHONPATH=. \
              python scripts/elo_tournament.py --base-game-only --log-moves \
                --device "$TDEVICE" --batch-games "$TBATCH" \
                --resume --shard "$i/$shards" \
                "${eargs[@]}" --games "$games" --out "$out/shard-$i" \
                > "$out/shard-$i.log" 2>&1 ) &
            pids+=($!)
        done
        for i in "${pids[@]}"; do wait "$i" || rc=1; done
        [ $rc -eq 0 ] || die "a shard of $out failed - see $out/shard-*.log"
        python3 scripts/rerun/merge_shards.py "$out" "$n_pairs" \
            || die "merge/coverage check failed for $out"
    fi

    # Fit pass: every pair is already in results.jsonl, so --resume skips all
    # play and only fits Elo + bootstrap CIs over the complete matrix.
    OMP_NUM_THREADS=$TTHREADS PYTHONUNBUFFERED=1 PYTHONPATH=. \
      python scripts/elo_tournament.py --base-game-only \
        --device "$TDEVICE" --batch-games "$TBATCH" --resume "${eargs[@]}" \
        --games "$games" --out "$out" 2>&1 | tee -a "$logf" | tail -25
    [ -f "$out/elo_table.md" ] || die "no elo_table.md produced in $out"
}

if [[ " $STAGES " == *" score "* ]]; then
hr; say "STAGE 2: scoring"

ALL_RECIPES=${ALL_RECIPES:-"A $RECIPES"}

# ---- BARRIER: every recipe must have BOTH its branch finals ---------------
say "barrier: verifying both branches of every recipe are complete"
for r in $ALL_RECIPES; do
    g=$(final_ckpt "$r" grpo); p=$(final_ckpt "$r" ppo)
    [ -n "$g" ] || die "recipe $r: GRPO branch final missing - cannot qualify it"
    [ -n "$p" ] || die "recipe $r: PPO branch final missing - cannot qualify it"
    say "  $r: grpo OK  ppo OK"
done

# ---- per-recipe manifest: name -> checkpoint, ONLY that recipe's dirs -----
say "building per-recipe entrant manifests"
for r in $ALL_RECIPES; do
    mkdir -p "$ABL/$r/tournament"
    MAN="$ABL/$r/tournament/entrants.tsv"; : > "$MAN"
    for algo in grpo ppo; do
        bd=$(dirname "$(final_ckpt "$r" "$algo")")
        for g in $QUAL_GRID; do
            c=$(ckpt_at "$r" "$algo" "$g") && printf "%s\t%s\n" "${r}_${algo}_g${g}" "$c" >> "$MAN"
        done
        printf "%s\t%s\n" "${r}_${algo}_final" "$bd/super_agent_${algo}_final.pt" >> "$MAN"
    done
    # WHITELIST, not blacklist: every checkpoint must live under THIS recipe's
    # own branch dirs. The old check grepped for "/ablations/<other>/" and
    # skipped A entirely - but A's checkpoints are at $CAMPAIGN/phase2-*, so
    # an A leak into another recipe's manifest went undetected.
    ok_g=$(branch_dir "$r" grpo); ok_p=$(branch_dir "$r" ppo)
    while IFS=$'\t' read -r n c; do
        case "$c" in
            "$ok_g"/*|"$ok_p"/*) : ;;
            *) die "recipe $r: entrant '$n' points outside its own branches: $c" ;;
        esac
        case "$n" in
            "${r}_"*) : ;;
            *) die "recipe $r: entrant name '$n' is not prefixed with '${r}_'" ;;
        esac
    done < "$MAN"
    # every entrant appears once, and the count is what the grid implies
    dupes=$(cut -f1 "$MAN" | sort | uniq -d)
    [ -z "$dupes" ] || die "recipe $r: duplicate entrant names: $dupes"
    dupec=$(cut -f2 "$MAN" | sort | uniq -d)
    [ -z "$dupec" ] || die "recipe $r: same checkpoint entered twice: $dupec"
    want=$(( 2 * ($(echo $QUAL_GRID | wc -w) + 1) ))
    got=$(wc -l < "$MAN")
    [ "$got" -eq "$want" ] || die "recipe $r: $got entrants, expected $want (2 algos x ($(echo $QUAL_GRID | wc -w) grid + 1 final))"
    say "  $r: $got entrants, all under $(basename "$(dirname "$ok_g")")/"
done

# ---- qualifiers, one per recipe, run concurrently -------------------------
say "running $(echo $ALL_RECIPES | wc -w) qualifiers at ${QUAL_GAMES} games/pair"
say "  device=$TDEVICE batch=$TBATCH shards=$QUAL_SHARDS/recipe threads=$TTHREADS"
QSTAMP=${QSTAMP:-$(date +%Y%m%d_%H%M%S)}
qpids=()
for r in $ALL_RECIPES; do
    MAN="$ABL/$r/tournament/entrants.tsv"
    OUT="$ABL/$r/tournament/qualifier-$QSTAMP"
    args=(); while IFS=$'\t' read -r n c; do args+=(--entrant "$n:super_agent:$c"); done < "$MAN"
    ( run_tournament "$OUT" "$QUAL_GAMES" "$QUAL_SHARDS" \
        "$ABL/$r/tournament/qualifier.log" -- "${args[@]}" \
        > "$ABL/$r/tournament/qualifier-outer.log" 2>&1 ) &
    qpids+=($!); say "  qualifier $r -> $OUT"
done
qrc=0
for p in "${qpids[@]}"; do wait "$p" || qrc=1; done
[ $qrc -eq 0 ] || die "a qualifier failed - see $ABL/*/tournament/qualifier-outer.log"

# ---- take each recipe's top N --------------------------------------------
say "selecting top $TOP_N per recipe"
SUPER_ENTRANTS="$ABL/super-entrants.tsv"; : > "$SUPER_ENTRANTS"
for r in $ALL_RECIPES; do
    TBL="$ABL/$r/tournament/qualifier-$QSTAMP/elo_table.md"
    [ -f "$TBL" ] || die "recipe $r: no elo_table.md from its qualifier"
    python3 - "$TBL" "$ABL/$r/tournament/entrants.tsv" "$TOP_N" "$r" >> "$SUPER_ENTRANTS" <<'PY'
import sys, re
tbl, man, topn, recipe = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
paths = dict(l.rstrip("\n").split("\t") for l in open(man) if l.strip())
rows = []
for line in open(tbl):
    m = re.match(r"\|\s*\d+\s*\|\s*([^|]+?)\s*\|", line)
    if m and m.group(1) in paths:
        rows.append(m.group(1))
assert rows, f"no entrants parsed from {tbl}"
for name in rows[:topn]:
    print(f"{name}\t{paths[name]}")
PY
    n=$(grep -c "^${r}_" "$SUPER_ENTRANTS")
    say "  $r contributed $n"
done
TOTAL=$(wc -l < "$SUPER_ENTRANTS")
# the super field must be exactly TOP_N from each recipe, no repeats
want_total=$(( TOP_N * $(echo $ALL_RECIPES | wc -w) ))
[ "$TOTAL" -eq "$want_total" ] || die "super field has $TOTAL entrants, expected $want_total"
sdupes=$(cut -f1 "$SUPER_ENTRANTS" | sort | uniq -d)
[ -z "$sdupes" ] || die "super field has duplicate entrant names: $sdupes"
sdupec=$(cut -f2 "$SUPER_ENTRANTS" | sort | uniq -d)
[ -z "$sdupec" ] || die "super field enters the same checkpoint twice: $sdupec"
for r in $ALL_RECIPES; do
    n=$(cut -f1 "$SUPER_ENTRANTS" | grep -c "^${r}_") || true
    [ "$n" -eq "$TOP_N" ] || die "recipe $r contributed $n to the super field, expected $TOP_N"
done
say "super Elo field: $TOTAL entrants ($TOP_N from each of $(echo $ALL_RECIPES | wc -w) recipes)"

# ---- super Elo ------------------------------------------------------------
SOUT="$ABL/super-elo/elo-$(date +%Y%m%d_%H%M%S)"; mkdir -p "$(dirname "$SOUT")"
say "super Elo: $TOTAL entrants at $SUPER_GAMES games/pair -> $SOUT"
sargs=(); while IFS=$'\t' read -r n c; do sargs+=(--entrant "$n:super_agent:$c"); done < "$SUPER_ENTRANTS"
run_tournament "$SOUT" "$SUPER_GAMES" "$SUPER_SHARDS" \
    "$ABL/super-elo.log" -- "${sargs[@]}"

# ---- playoff over the top N, only if the super Elo did not separate them --
PLAYOFF_LIST="$ABL/playoff-entrants.tsv"
run_playoff=0
case "$PLAYOFF" in
  never)  say "playoff: skipped (PLAYOFF=never)" ;;
  always) python3 scripts/rerun/playoff_needed.py "$SOUT/elo_table.md" \
            "$SUPER_ENTRANTS" "$PLAYOFF_TOP" > "$PLAYOFF_LIST" 2>>"$ABL/playoff.log" || true
          # forced: take the top N regardless of what the CI test said
          head -n "$PLAYOFF_TOP" "$SUPER_ENTRANTS" > /dev/null  # entrants.tsv is not ranked
          [ -s "$PLAYOFF_LIST" ] || die "PLAYOFF=always but could not parse $SOUT/elo_table.md"
          run_playoff=1; say "playoff: forced (PLAYOFF=always)" ;;
  auto)   if python3 scripts/rerun/playoff_needed.py "$SOUT/elo_table.md" \
               "$SUPER_ENTRANTS" "$PLAYOFF_TOP" > "$PLAYOFF_LIST" 2>>"$ABL/playoff.log"; then
              run_playoff=1
              say "playoff: TOP GROUP NOT SEPARATED - running (see playoff.log)"
          else
              say "playoff: not needed - rank 1's CI is clear of the field"
          fi ;;
  *)      die "PLAYOFF must be auto|always|never (got '$PLAYOFF')" ;;
esac

if [ "$run_playoff" = "1" ]; then
    POUT="$ABL/playoff/elo-$(date +%Y%m%d_%H%M%S)"; mkdir -p "$(dirname "$POUT")"
    say "playoff: top $PLAYOFF_TOP at $PLAYOFF_GAMES games/pair -> $POUT"
    pargs=()
    while IFS=$'\t' read -r n c; do pargs+=(--entrant "$n:super_agent:$c"); done < "$PLAYOFF_LIST"
    run_tournament "$POUT" "$PLAYOFF_GAMES" "$PLAYOFF_SHARDS" \
        "$ABL/playoff.log" -- "${pargs[@]}"
fi

# ---- collect every table into one place ----------------------------------
RES="$ABL/RESULTS"; mkdir -p "$RES"
say "collecting result tables -> $RES"
for r in $ALL_RECIPES; do
    for f in elo_table.md elo_table.csv win_matrix.md; do
        src="$ABL/$r/tournament/qualifier-$QSTAMP/$f"
        [ -f "$src" ] && cp "$src" "$RES/qualifier-$r-$f"
    done
done
for f in elo_table.md elo_table.csv win_matrix.md; do
    [ -f "$SOUT/$f" ] && cp "$SOUT/$f" "$RES/super-elo-$f"
    [ "$run_playoff" = "1" ] && [ -f "$POUT/$f" ] && cp "$POUT/$f" "$RES/playoff-$f"
done
{
  echo "# Ablation results - $(date '+%F %H:%M')"
  echo
  echo "Entrant names are prefixed by recipe, so the recipe-level answer is how"
  echo "each recipe's 10 checkpoints are DISTRIBUTED through the super-Elo table,"
  echo "not simply who holds rank 1."
  echo
  echo "## Super Elo ($TOTAL entrants @ $SUPER_GAMES games/pair) - THE RESULT"
  echo; sed -n '/^| Rank/,$p' "$RES/super-elo-elo_table.md" 2>/dev/null | head -55
  echo
  echo "### Checkpoints in the top 10, by recipe"
  echo; sed -n '/^| Rank/,$p' "$RES/super-elo-elo_table.md" 2>/dev/null \
        | awk -F'|' 'NR>2 && NF>3 {gsub(/ /,"",$3); split($3,a,"_"); print a[1]}' \
        | head -10 | sort | uniq -c | sort -rn
  if [ "$run_playoff" = "1" ]; then
    echo; echo "## Playoff (top $PLAYOFF_TOP @ $PLAYOFF_GAMES games/pair)"
    echo; sed -n '/^| Rank/,$p' "$RES/playoff-elo_table.md" 2>/dev/null | head -12
  else
    echo; echo "## Playoff"; echo; echo "Not run - the super Elo separated the top group."
  fi
  for r in $ALL_RECIPES; do
    echo; echo "## Qualifier: $r"
    echo; sed -n '/^| Rank/,$p' "$RES/qualifier-$r-elo_table.md" 2>/dev/null | head -14
  done
} > "$RES/SUMMARY.md"
say "  wrote $RES/SUMMARY.md"

hr; say "ABLATION COMPLETE"
say "  qualifiers : $ABL/<recipe>/tournament/qualifier-*/elo_table.md"
say "  super Elo  : $SOUT/elo_table.md"
say "  playoff    : $POUT/elo_table.md"
hr
sed -n '1,20p' "$POUT/elo_table.md" 2>/dev/null | tee -a "$LOG"
fi
