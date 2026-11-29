#!/usr/bin/env bash
# ============================================================================
# CONCURRENCY SWEEP - run this BEFORE run_ablation.sh (~2h)
# ============================================================================
# Measures how Phase-2 training throughput scales with the number of
# concurrent processes, so the ablation's concurrency is chosen from data
# rather than from a guess.
#
# Why this exists: we have exactly two throughput data points (70k games/h at
# 2 concurrent in Phase 2; Phase 1 implying ~2x that at 5). Fitting any
# saturating curve to two points determines it exactly with zero degrees of
# freedom, so every makespan such a curve predicts is an artifact of its
# functional form. nvidia-smi also reported 97% "utilisation" at 2 concurrent,
# but that metric is the fraction of time >=1 kernel ran, not saturation - a
# workload of many tiny kernels reads 97% while using a slice of the SMs.
#
# Writes ONLY to the scratch dir and deletes it at the end. Touches nothing in
# the campaign directory.
#
# Usage (inside tmux):
#   bash scripts/rerun/derisk_concurrency.sh
#   LEVELS="2 4 8" MEASURE_MIN=8 bash scripts/rerun/derisk_concurrency.sh
# ============================================================================
set -uo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
RERUN="${RERUN:-$REPO/runs}"
CAMPAIGN=${CAMPAIGN:-$(cat "$RERUN/LATEST_CAMPAIGN")}
SCRATCH=${SCRATCH:-$REPO/runs/derisk-$(date +%Y%m%d_%H%M%S)}

LEVELS=${LEVELS:-"2 4 5 6 7 8"}
WARMUP_MIN=${WARMUP_MIN:-5}     # ignore this much, to skip startup transients
MEASURE_MIN=${MEASURE_MIN:-10}  # instantaneous rate measured over this window

# A distilled checkpoint to start every probe from, so no probe spends time in
# distillation and all probes are identical work.
INIT_CKPT=${INIT_CKPT:-$(ls -t "$CAMPAIGN"/phase2-grpo/training-*/checkpoints/super_agent_distilled.pt 2>/dev/null | head -1)}
[ -f "$INIT_CKPT" ] || { echo "FATAL: no distilled checkpoint found under $CAMPAIGN/phase2-grpo"; exit 1; }

mkdir -p "$SCRATCH"
LOG="$SCRATCH/sweep.log"
RESULTS="$SCRATCH/results.tsv"
printf "n\taggregate_games_h\tper_proc_games_h\tpeak_gpu_mib\tpeak_cpu_pct\tstatus\n" > "$RESULTS"

say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

say "concurrency sweep"
say "  campaign  : $CAMPAIGN"
say "  init ckpt : $INIT_CKPT"
say "  scratch   : $SCRATCH"
say "  levels    : $LEVELS   warmup ${WARMUP_MIN}m  measure ${MEASURE_MIN}m"
say "  baseline  : production measured 70,000 games/h at 2 concurrent"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sed 's/^/  GPU: /' | tee -a "$LOG"
echo "  CPU cores: $(nproc)" | tee -a "$LOG"

# Count games completed so far by reading the run's own move logs, which are
# written continuously. Avoids league/games_per_hour, which is a CUMULATIVE
# average and converges slowly (production's read 11.7k, 33.9k, 36.0k, 37.3k,
# 38.0k over one run - still climbing at the end).
games_done() {  # $1 = run dir
    cat "$1"/training-*/game-moves/*.log 2>/dev/null | grep -c '^=== GAME' || echo 0
}

cd "$REPO"
for N in $LEVELS; do
    say "-------- n = $N --------"
    OUT="$SCRATCH/n$N"; mkdir -p "$OUT"
    pids=()
    for i in $(seq 1 "$N"); do
        PYTHONUNBUFFERED=1 PYTHONPATH=. nohup python scripts/train_phase2.py \
            --games 400000 --algo grpo --block-size 64 --group-size 64 --vectorized \
            --concurrent-blocks 8 --drift-ceiling 2.0 --kl-target 0.05 \
            --ewc-lambda 0 --rule-based-expert \
            --skip-distillation --init-ckpt "$INIT_CKPT" \
            --snapshot-interval 10000 --checkpoint-interval 10000000 \
            --base-game-only --log-moves \
            --output-base "$OUT/run$i" --experiment-name "derisk-n$N-$i" \
            --device cuda > "$OUT/run$i.log" 2>&1 &
        pids+=($!)
    done
    say "  launched ${#pids[@]} procs: ${pids[*]}"

    # ---- sample GPU/CPU in the background for the whole window ----
    ( while true; do
        nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits
        sleep 10
      done ) > "$OUT/gpu.samples" 2>/dev/null &
    SAMPLER=$!

    sleep $((WARMUP_MIN * 60))
    T0=$(date +%s); G0=0
    for i in $(seq 1 "$N"); do G0=$((G0 + $(games_done "$OUT/run$i"))); done
    say "  t=${WARMUP_MIN}m  games so far: $G0"

    sleep $((MEASURE_MIN * 60))
    T1=$(date +%s); G1=0
    for i in $(seq 1 "$N"); do G1=$((G1 + $(games_done "$OUT/run$i"))); done

    ALIVE=0; for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && ALIVE=$((ALIVE+1)); done
    PEAK_CPU=$(ps -o pcpu= -p "$(IFS=,; echo "${pids[*]}")" 2>/dev/null | sort -rn | head -1 | tr -d ' ')

    kill "$SAMPLER" 2>/dev/null
    PEAK_MEM=$(awk -F',' '{gsub(/ /,"",$1); if($1+0>m) m=$1+0} END{print m+0}' "$OUT/gpu.samples")

    DT=$((T1 - T0))
    if [ "$ALIVE" -lt "$N" ]; then
        STATUS="FAILED(${ALIVE}/${N}_alive)"; AGG=0; PER=0
        say "  !! only $ALIVE of $N survived - likely OOM; see $OUT/run*.log"
    elif [ "$G1" -le "$G0" ]; then
        STATUS="NO_PROGRESS"; AGG=0; PER=0
        say "  !! no games completed in the window"
    else
        AGG=$(python3 -c "print(round(($G1-$G0)*3600/$DT))")
        PER=$(python3 -c "print(round(($G1-$G0)*3600/$DT/$N))")
        STATUS="ok"
        say "  games $G0 -> $G1 in ${DT}s   aggregate ${AGG} games/h   per-proc ${PER}   peak GPU ${PEAK_MEM} MiB"
    fi
    printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$N" "$AGG" "$PER" "$PEAK_MEM" "${PEAK_CPU:-0}" "$STATUS" >> "$RESULTS"

    for p in "${pids[@]}"; do kill -9 "$p" 2>/dev/null; done
    wait 2>/dev/null
    rm -rf "$OUT"/run*          # free disk between levels; keep logs + samples
    # wait for GPU memory to actually come back before the next level
    for _ in $(seq 1 30); do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
        [ "$used" -lt 2000 ] && break
        sleep 5
    done
    say "  GPU drained, next level"
done

# ---------------------------------------------------------------- verdict ---
say "========================= RESULTS ========================="
python3 - "$RESULTS" <<'PY' | tee -a "$LOG"
import sys, math
rows=[l.split('\t') for l in open(sys.argv[1]).read().strip().split('\n')[1:]]
data={int(r[0]):(int(r[1]),int(r[2]),int(r[3]),r[5]) for r in rows}
JOBS, GAMES = 8, 1_250_000

print(f"{'n':>3} {'aggregate g/h':>14} {'per-proc g/h':>13} {'peak GPU MiB':>13} {'status':>18}")
for n in sorted(data):
    agg,per,mem,st = data[n]
    print(f"{n:>3} {agg:>14,} {per:>13,} {mem:>13,} {st:>18}")

ok={n:v for n,v in data.items() if v[3]=='ok' and v[1]>0}
if not ok:
    print("\nNo usable measurements - inspect the per-run logs."); sys.exit(0)

def per_proc(k):
    """per-process rate for a batch of k, interpolated from measurements."""
    if k in ok: return ok[k][1]
    lo=[n for n in ok if n<=k]; hi=[n for n in ok if n>=k]
    if lo and hi:
        a,b=max(lo),min(hi)
        if a==b: return ok[a][1]
        w=(k-a)/(b-a); return ok[a][1]*(1-w)+ok[b][1]*w
    return ok[max(lo)][1] if lo else ok[min(hi)][1]

print(f"\nMakespan for the real campaign ({JOBS} runs x {GAMES:,} games),")
print("computed from MEASURED per-process rates, not a fitted curve:\n")
print(f"{'n':>3} {'batches':>9} {'makespan':>10} {'vs n=2':>9}")
base=None; best=(None,1e18)
for n in sorted(ok):
    rem, total = JOBS, 0.0
    while rem>0:
        k=min(n,rem); total += GAMES/per_proc(k); rem-=k
    if n==2: base=total
    if total<best[1]: best=(n,total)
    rel=f"{base/total:.2f}x" if base else "-"
    print(f"{n:>3} {math.ceil(JOBS/n):>9} {total:>9.1f}h {rel:>9}")
print(f"\n  ==> run the ablation with CONCURRENCY={best[0]}  ({best[1]:.1f}h training)")
if base: print(f"      saves {base-best[1]:.1f}h vs 2 concurrent")
PY

say "sweep complete. results: $RESULTS"
say "cleaning $SCRATCH"
rm -rf "$SCRATCH"/n*/run* 2>/dev/null
echo
echo "Next:  CONCURRENCY=<n> bash scripts/rerun/run_ablation.sh"
