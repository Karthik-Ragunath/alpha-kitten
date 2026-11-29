#!/usr/bin/env bash
# End-to-end LLM baseline: start an SGLang server, play the LLM against the
# playoff's top 20 + random + rule_based, fit the merged field, collect the
# tables, stop the server.
#
# Self-contained so a second model is one command and nothing is remembered
# by hand. Everything model-specific is an env var at the top.
#
#   bash scripts/rerun/run_llm_benchmark.sh                       # qwen3-30b
#   MODEL=google/gemma-4-31B-it NAME=gemma4-31b \
#     bash scripts/rerun/run_llm_benchmark.sh
#   TOP=3 GAMES=10 OUTDIR=/tmp/smoke bash scripts/rerun/run_llm_benchmark.sh
#
# THREE THINGS THIS SCRIPT EXISTS TO REMEMBER, each of which cost real time:
#
# 1. PATH must put the venv's REAL python ahead of the pyenv shims. SGLang's
#    JIT kernel build shells out to `python`; a pyenv shim that cannot resolve
#    a version makes every kernel compile die with an opaque ninja error whose
#    only clue is "See 'pyenv help global'" buried in the compiler stderr.
# 2. SGLANG_ENABLE_JIT_DEEPGEMM=0 - DeepGEMM needs nvcc >= 12.9; this box has
#    12.8. It is an FP8 optimisation we do not use.
# 3. --context-length 4096 - prompts are ~1,100 tokens. The default context
#    makes the KV cache dominate memory for no benefit.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
RERUN="${RERUN:-$REPO/runs}"
CAMPAIGN=${CAMPAIGN:-$(cat "$RERUN/LATEST_CAMPAIGN")}
ABL=$CAMPAIGN/ablations

MODEL=${MODEL:-Qwen/Qwen3-30B-A3B-Instruct-2507}
NAME=${NAME:-qwen3-30b}
VENV=${VENV:?set VENV to the virtualenv that has SGLang installed}
PORT=${PORT:-30000}
CTXLEN=${CTXLEN:-4096}
MEMFRAC=${MEMFRAC:-0.85}
MAXREQ=${MAXREQ:-64}
QUANT=${QUANT:-}                 # e.g. fp8 for a dense model that will not fit
TOP=${TOP:-20}
GAMES=${GAMES:-200}
BATCH=${BATCH:-64}
CONC=${CONC:-64}
MAXTOK=${MAXTOK:-1024}
TEMP=${TEMP:-0.0}
TDEVICE=${TDEVICE:-cuda}
KEEP_SERVER=${KEEP_SERVER:-0}
OUTDIR=${OUTDIR:-$ABL/llm}

STAMP=$(date +%Y%m%d_%H%M%S)
OUT=$OUTDIR/$NAME-$STAMP
mkdir -p "$OUT"
if [ "$OUTDIR" = "$ABL/llm" ]; then LOG=$ABL/llm.log; else LOG=$OUT/llm.log; fi
SRVLOG=$OUT/server.log

say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
hr()  { echo "==================================================================" | tee -a "$LOG"; }
die() { say "FATAL: $*"; stop_server; exit 1; }

SRV_PID=""
stop_server() {
    [ "$KEEP_SERVER" = "1" ] && { say "  leaving server up (KEEP_SERVER=1)"; return; }
    [ -n "$SRV_PID" ] || return
    say "  stopping server (pid $SRV_PID)"
    kill "$SRV_PID" 2>/dev/null
    for _ in $(seq 1 20); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 1; done
    kill -0 "$SRV_PID" 2>/dev/null && kill -9 "$SRV_PID" 2>/dev/null
    sleep 3
}
trap stop_server EXIT INT TERM

hr; say "LLM BENCHMARK - $NAME"
say "  model    : $MODEL"
say "  out      : $OUT"
say "  git      : $(git rev-parse --short HEAD 2>/dev/null || echo '?')"

# ---- refuse to fight an existing server on the same port -----------------
if curl -s -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    HAVE=$(curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" \
           | python3 -c "import json,sys;print(json.load(sys.stdin)['data'][0]['id'])" 2>/dev/null)
    if [ "$HAVE" = "$NAME" ]; then
        say "  server already serving '$NAME' on $PORT - reusing it"
        KEEP_SERVER=1
    else
        die "port $PORT is serving '$HAVE', not '$NAME'. Stop it first:
       pkill -f '[s]glang.launch_server'"
    fi
else
    # ---- start the server -------------------------------------------------
    say "STAGE 0: starting SGLang (ctx=$CTXLEN mem=$MEMFRAC ${QUANT:+quant=$QUANT})"
    QARG=""; [ -n "$QUANT" ] && QARG="--quantization $QUANT"
    PATH="$VENV/bin:$VENV/lib/python3.12/site-packages/nvidia/cu13/bin:/usr/local/cuda/bin:/usr/bin:/bin" \
    CUDA_HOME="$VENV/lib/python3.12/site-packages/nvidia/cu13" \
    SGLANG_ENABLE_JIT_DEEPGEMM=0 \
    setsid nohup "$VENV/bin/python" -m sglang.launch_server \
        --model-path "$MODEL" --served-model-name "$NAME" \
        --host 127.0.0.1 --port "$PORT" \
        --max-running-requests "$MAXREQ" --context-length "$CTXLEN" \
        --mem-fraction-static "$MEMFRAC" $QARG \
        > "$SRVLOG" 2>&1 < /dev/null &
    SRV_PID=$!
    say "  pid $SRV_PID, log $SRVLOG"
    for i in $(seq 1 90); do
        curl -s -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
        kill -0 "$SRV_PID" 2>/dev/null || die "server died during startup - see $SRVLOG
       $(grep -iE 'error|RuntimeError|out of memory' "$SRVLOG" | head -3)"
        sleep 10
        [ "$i" = "90" ] && die "server did not come up in 15 min - see $SRVLOG"
    done
    say "  server up after ~$((i*10))s, GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
fi

# ---- one timed probe before committing to the full run -------------------
say "STAGE 0b: timing probe (1 opponent x 10 games)"
PLAYOFF=${PLAYOFF:-$(ls -dt "$ABL"/playoff/playoff-*/ 2>/dev/null | head -1)}
PLAYOFF=${PLAYOFF%/}
[ -f "$PLAYOFF/entrants.tsv" ] || die "no playoff entrants.tsv (set PLAYOFF=<dir>)"
head -1 "$PLAYOFF/entrants.tsv" | awk -F'\t' '{printf "%s\tsuper_agent\t%s\n",$1,$2}' > "$OUT/probe.tsv"
T0=$(date +%s)
PYTHONPATH=. python scripts/rerun/score_llm.py --opponents "$OUT/probe.tsv" \
    --games 10 --base-url "http://127.0.0.1:$PORT" --model "$NAME" --llm-name "$NAME" \
    --temperature "$TEMP" --max-tokens "$MAXTOK" --batch-games "$BATCH" --concurrency "$CONC" \
    --device "$TDEVICE" --no-log-moves --out "$OUT/probe" 2>&1 | grep -E "^\s+\[" | tee -a "$LOG"
T1=$(date +%s)
PROBE=$(( T1 - T0 ))
EST=$(python3 -c "print(f'{$PROBE*($GAMES/10.0)*($TOP+2)/3600:.1f}')")
# The probe MUST use the same --batch-games as the real run. At batch 10 the
# GPU is starved and the estimate came out 3.4x high (predicted 12.7 min/
# opponent for qwen3-30b, actual 3.7).
say "  probe took ${PROBE}s for 10 games at batch=$BATCH -> full run estimate ~${EST} h"
[ "${CONFIRM:-1}" = "0" ] || true

# ---- the real thing ------------------------------------------------------
say "STAGE 1: $NAME vs the playoff top $TOP, $GAMES games each"
TOP="$TOP" GAMES="$GAMES" BASE_URL="http://127.0.0.1:$PORT" MODEL="$NAME" \
LLM_NAME="$NAME" BATCH="$BATCH" CONC="$CONC" MAXTOK="$MAXTOK" TEMP="$TEMP" \
TDEVICE="$TDEVICE" OUTDIR="$OUTDIR" PLAYOFF="$PLAYOFF" \
    bash scripts/rerun/run_llm_tournament.sh 2>&1 | tee -a "$LOG" \
    || die "tournament failed"

hr; say "LLM BENCHMARK COMPLETE - $NAME"
say "  probe/server logs : $OUT/"
hr
