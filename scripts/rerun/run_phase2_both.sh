#!/bin/bash
# Run BOTH Phase-2 branches (A2a GRPO + A2b PPO) with the dependency handled
# automatically: PPO starts from the GRPO branch's super_agent_distilled.pt.
#
# Default mode (concurrent): launch GRPO, wait until it saves the distilled
#   checkpoint (~5 min), launch PPO alongside. Total ~3-4.5 days.
# SEQUENTIAL=1: run GRPO to completion first, then PPO. Total ~6-7 days.
#
# Usage (from anywhere; run inside tmux):
#   bash scripts/rerun/run_phase2_both.sh
#   SEQUENTIAL=1 bash scripts/rerun/run_phase2_both.sh
#
# Env overrides (defaults = the values used for the paper, see README.md):
#   CAMPAIGN, GAMES, BLOCK, SNAP, DMODEL, EP (teacher ckpt suffix),
#   DISTILL_GAMES, S1, S2 (distill steps), RUN_PREFIX (wandb run name prefix)
set -uo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
RERUN="${RERUN:-$REPO/runs}"
CAMPAIGN=${CAMPAIGN:-$(cat "$RERUN/LATEST_CAMPAIGN")}
GAMES=${GAMES:-1000000}
# ############################################################################
# ###  TEMPORARY OVERRIDE  -  added 2026-10-06  -  REMOVE AFTER THIS RUN  ###
# ############################################################################
# The full-run league budget was raised 1,000,000 -> 1,250,000 games/branch
# AFTER scripts/rerun/run_full_pipeline.sh had already started executing in
# tmux. Bash reads a running script lazily, so that file could not be edited
# without risking corruption of the live run, and it passes GAMES=1000000
# into this script explicitly. The only place left to change the budget was
# here, by overriding the value our caller gave us.
#
# A script silently discarding its caller's argument is bad practice. This is
# a deliberate, time-boxed exception. It is narrowly guarded so it ONLY fires
# for the exact full-run value: smoke runs (GAMES=2000) and any explicitly
# chosen budget pass through untouched.
#
# >>> DELETE THIS BLOCK once the 2026-10-04 campaign finishes. Tracked in
# >>> TODO-NECESSARY-BEFORE-PUBLISHING.md at the repo root.
if [ "$GAMES" = "1000000" ]; then
  GAMES=1250000
  echo "[OVERRIDE] league budget 1000000 -> $GAMES games/branch (see comment in $0)"
fi
# ############################################################################
BLOCK=${BLOCK:-64}
SNAP=${SNAP:-10000}
DMODEL=${DMODEL:-512}
EP=${EP:-ep250000}
DISTILL_GAMES=${DISTILL_GAMES:-500}
S1=${S1:-2500}
S2=${S2:-1250}
RUN_PREFIX=${RUN_PREFIX:-train-run}
SEQUENTIAL=${SEQUENTIAL:-0}
# Widened collection + recalibrated guards (2026-09-30 rework; defaults from
# the full-scale observe runs: healthy GRPO drift transient peaks ~0.9 then
# settles 0.02-0.06; PPO epoch drift settles ~0.03-0.05).
CONCURRENT_BLOCKS=${CONCURRENT_BLOCKS:-8}
DRIFT_CEILING=${DRIFT_CEILING:-2.0}
KL_TARGET=${KL_TARGET:-0.05}

P1=$CAMPAIGN/phase1/checkpoints
for a in ppo grpo dpo sac dream; do
  [ -f "$P1/${a}_${EP}.pt" ] || { echo "MISSING teacher: $P1/${a}_${EP}.pt"; exit 1; }
done
mkdir -p "$CAMPAIGN/phase2-grpo/wandb" "$CAMPAIGN/phase2-ppo/wandb"
TEACHERS="--ppo-ckpt $P1/ppo_${EP}.pt --grpo-ckpt $P1/grpo_${EP}.pt \
  --dpo-ckpt $P1/dpo_${EP}.pt --sac-ckpt $P1/sac_${EP}.pt --dream-ckpt $P1/dream_${EP}.pt"

cd "$REPO"
echo "[$(date)] campaign=$CAMPAIGN games=$GAMES mode=$([ "$SEQUENTIAL" = 1 ] && echo sequential || echo concurrent)"

# Sentinel: only accept a distilled checkpoint written AFTER this launch, so
# a stale checkpoint from an earlier run in the same campaign is never reused.
SENTINEL=$(mktemp)

launch_grpo() {
  PYTHONUNBUFFERED=1 PYTHONPATH=. python scripts/train_phase2.py \
    --games "$GAMES" --algo grpo --block-size "$BLOCK" --group-size "$BLOCK" --vectorized \
    --concurrent-blocks "$CONCURRENT_BLOCKS" \
    --drift-ceiling "$DRIFT_CEILING" --kl-target "$KL_TARGET" \
    --ewc-lambda 0 --d-model "$DMODEL" --distill-v2 --rule-based-expert \
    --distill-stage1-steps "$S1" --distill-stage2-steps "$S2" --distill-games "$DISTILL_GAMES" \
    --snapshot-interval "$SNAP" --checkpoint-interval "$SNAP" \
    --base-game-only --log-moves \
    $TEACHERS \
    --output-base "$CAMPAIGN/phase2-grpo" \
    --experiment-name "$RUN_PREFIX-phase2-grpo" \
    --wandb-project RL-Game --wandb-run-name "$RUN_PREFIX-phase2-grpo" \
    --wandb-dir "$CAMPAIGN/phase2-grpo/wandb" \
    --device cuda \
    > "$CAMPAIGN/phase2-grpo/train-run-stdout.log" 2>&1
}

launch_ppo() {  # $1 = path to super_agent_distilled.pt
  PYTHONUNBUFFERED=1 PYTHONPATH=. python scripts/train_phase2.py \
    --games "$GAMES" --algo ppo --block-size "$BLOCK" --vectorized \
    --concurrent-blocks "$CONCURRENT_BLOCKS" \
    --drift-ceiling "$DRIFT_CEILING" --kl-target "$KL_TARGET" \
    --ewc-lambda 0 --rule-based-expert \
    --skip-distillation \
    --init-ckpt "$1" \
    --snapshot-interval "$SNAP" --checkpoint-interval "$SNAP" \
    --base-game-only --log-moves \
    $TEACHERS \
    --output-base "$CAMPAIGN/phase2-ppo" \
    --experiment-name "$RUN_PREFIX-phase2-ppo" \
    --wandb-project RL-Game --wandb-run-name "$RUN_PREFIX-phase2-ppo" \
    --wandb-dir "$CAMPAIGN/phase2-ppo/wandb" \
    --device cuda \
    > "$CAMPAIGN/phase2-ppo/train-run-stdout.log" 2>&1
}

find_distilled() {
  find "$CAMPAIGN"/phase2-grpo -name super_agent_distilled.pt -newer "$SENTINEL" 2>/dev/null | head -1
}

if [ "$SEQUENTIAL" = 1 ]; then
  echo "[$(date)] GRPO branch starting (runs to completion first)..."
  launch_grpo; G_RC=$?
  echo "[$(date)] GRPO branch exited rc=$G_RC"
  [ $G_RC -eq 0 ] || { echo "GRPO branch FAILED - see phase2-grpo/train-run-stdout.log"; exit 1; }
  DISTILLED=$(find_distilled)
  [ -n "$DISTILLED" ] || { echo "No distilled checkpoint found"; exit 1; }
  echo "[$(date)] PPO branch starting from $DISTILLED ..."
  launch_ppo "$DISTILLED"; P_RC=$?
  echo "[$(date)] PPO branch exited rc=$P_RC"
  [ $P_RC -eq 0 ] || { echo "PPO branch FAILED - see phase2-ppo/train-run-stdout.log"; exit 1; }
else
  echo "[$(date)] GRPO branch starting in background..."
  launch_grpo & GRPO_PID=$!
  echo "[$(date)] waiting for distilled checkpoint (~5 min at full scale)..."
  DISTILLED=""
  while [ -z "$DISTILLED" ]; do
    DISTILLED=$(find_distilled)
    [ -n "$DISTILLED" ] && break
    kill -0 "$GRPO_PID" 2>/dev/null || { echo "GRPO branch died before distilling - see phase2-grpo/train-run-stdout.log"; exit 1; }
    sleep 30
  done
  echo "[$(date)] distilled checkpoint ready: $DISTILLED"
  echo "[$(date)] PPO branch starting in background..."
  launch_ppo "$DISTILLED" & PPO_PID=$!
  wait "$GRPO_PID"; G_RC=$?
  echo "[$(date)] GRPO branch exited rc=$G_RC"
  wait "$PPO_PID"; P_RC=$?
  echo "[$(date)] PPO branch exited rc=$P_RC"
  [ $G_RC -eq 0 ] && [ $P_RC -eq 0 ] || { echo "A BRANCH FAILED (grpo=$G_RC ppo=$P_RC) - check stdout logs; resume with --resume-ckpt (see README.md)"; exit 1; }
fi

echo "[$(date)] BOTH BRANCHES COMPLETE."
echo "GRPO checkpoints: $(dirname "$(find_distilled)")"
ls -t "$CAMPAIGN"/phase2-ppo/training-*/checkpoints/super_agent_ppo_final.pt 2>/dev/null | head -1
echo "Next: Part B (evals + tournament): scripts/rerun/run_part_b.sh"
