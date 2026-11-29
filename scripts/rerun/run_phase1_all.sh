#!/usr/bin/env bash
# Create a timestamped campaign directory and launch all 5 Phase 1 trainings
# in parallel (250k episodes each).
#
# Usage:
#   bash scripts/rerun/run_phase1_all.sh           # new campaign in runs/ (or $RERUN)
#   CAMPAIGN=<existing dir> bash scripts/rerun/run_phase1_all.sh
#
# Expected wall clock: ~1.5-2.5 days (5 concurrent runs; SAC sets the pace).
set -uo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
RERUN="${RERUN:-$REPO/runs}"   # artifacts only

KIND="${KIND:-train-run}"
CAMPAIGN="${CAMPAIGN:-$RERUN/$KIND-$(date +%Y%m%d_%H%M%S)}"
python3 "$REPO/scripts/rerun/generate_configs.py" --campaign "$CAMPAIGN" --kind "$KIND"

LOG="$CAMPAIGN/campaign.log"
cd "$REPO"
{
  echo "[$(date)] campaign: $CAMPAIGN"
  echo "[$(date)] git SHA:  $(git rev-parse HEAD)"
} | tee -a "$LOG"

# So later stages (phase 2, evals, tournament) can find this campaign:
mkdir -p "$RERUN"
echo "$CAMPAIGN" > "$RERUN/LATEST_CAMPAIGN"

pids=()
for agent in ppo grpo dpo sac dream; do
    cfg="$CAMPAIGN/configs/$KIND-$agent.yaml"
    echo "[$(date)] LAUNCH: train_phase1.py --agent $agent --config $cfg" | tee -a "$LOG"
    PYTHONPATH=. nohup python scripts/train_phase1.py \
        --agent "$agent" --config "$cfg" \
        > "$CAMPAIGN/phase1/logs/${agent}_stdout.log" 2>&1 &
    pids+=($!)
done

echo "[$(date)] PIDs: ${pids[*]}" | tee -a "$LOG"
echo "Monitor: tail -f $CAMPAIGN/phase1/logs/<agent>_stdout.log"
echo "         tensorboard --logdir $CAMPAIGN/phase1/tensorboard"
echo "         wandb project RL-Game (runs train-run-phase1-*)"

fail=0
for pid in "${pids[@]}"; do
    wait "$pid" || fail=1
done
echo "[$(date)] ALL PHASE 1 RUNS FINISHED (fail=$fail)" | tee -a "$LOG"
exit $fail
