#!/bin/bash
# Run ALL of Part B in one go: B1 eval battery (7 head-to-heads) then the
# B2 offline Elo tournament (15 entrants, Bradley-Terry + bootstrap CIs).
#
# Auto-detects each branch's newest training-<TS> directory that contains a
# final checkpoint, so no <TS> placeholders to fill in.
#
# Usage (inside tmux; ~4-6 h total at defaults):
#   bash scripts/rerun/run_part_b.sh
#
# Env overrides:
#   CAMPAIGN     (default: $RERUN/LATEST_CAMPAIGN)
#   EVAL_GAMES   per B1 matchup   (default 300)
#   TOUR_GAMES   per B2 pair      (default 300)
set -uo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
RERUN="${RERUN:-$REPO/runs}"
CAMPAIGN=${CAMPAIGN:-$(cat "$RERUN/LATEST_CAMPAIGN")}
EVAL_GAMES=${EVAL_GAMES:-300}
TOUR_GAMES=${TOUR_GAMES:-300}

# ---- auto-detect the two branch run dirs (newest with a final ckpt) --------
find_ckpt_dir() {  # $1 = algo (grpo|ppo)
  for d in $(ls -dt "$CAMPAIGN/phase2-$1"/training-* 2>/dev/null); do
    if [ -f "$d/checkpoints/super_agent_$1_final.pt" ]; then
      echo "$d/checkpoints"; return 0
    fi
  done
  return 1
}
CKPT_G=$(find_ckpt_dir grpo) || { echo "no GRPO final checkpoint found"; exit 1; }
CKPT_P=$(find_ckpt_dir ppo)  || { echo "no PPO final checkpoint found"; exit 1; }

echo "[$(date)] campaign:   $CAMPAIGN"
echo "[$(date)] GRPO ckpts: $CKPT_G"
echo "[$(date)] PPO ckpts:  $CKPT_P"

# ---- pick the tournament grid from whatever checkpoints actually exist ----
# A PRE-COMMITTED even grid by game count, never cherry-picked from the
# training league table. Chosen here rather than hardcoded so the same script
# works for a smoke rehearsal and a 1M-game run.
P1=$CAMPAIGN/phase1/checkpoints
for f in "$CKPT_G/super_agent_distilled.pt" \
         "$CKPT_G/super_agent_grpo_final.pt" "$CKPT_P/super_agent_ppo_final.pt"; do
  [ -f "$f" ] || { echo "MISSING: $f"; exit 1; }
done
TEACHER_EP=""
for cand in ep250000 ep1000 final; do
  [ -f "$P1/grpo_$cand.pt" ] && [ -f "$P1/ppo_$cand.pt" ] && { TEACHER_EP=$cand; break; }
done
[ -n "$TEACHER_EP" ] || { echo "MISSING: no matching grpo/ppo teacher checkpoints in $P1"; exit 1; }

# up to 4 evenly spaced intermediate checkpoints per branch
pick_grid() {  # $1 = ckpt dir, $2 = algo
  ls "$1"/super_agent_"$2"_g*.pt 2>/dev/null \
    | sed 's/.*_g\([0-9]*\)\.pt/\1 &/' | sort -n \
    | awk 'BEGIN{n=0} {a[n++]=$2} END{
        if(n==0) exit;
        k = (n<4 ? n : 4);
        for(i=1;i<=k;i++){ idx=int(i*n/k)-1; if(idx<0)idx=0; print a[idx] }
      }' | awk '!seen[$0]++'
}
ENTRANTS=( "super_distilled:super_agent:$CKPT_G/super_agent_distilled.pt" )
for f in $(pick_grid "$CKPT_G" grpo); do
  g=$(basename "$f" .pt | sed 's/.*_g//'); ENTRANTS+=( "sg_g$g:super_agent:$f" )
done
ENTRANTS+=( "sg_final:super_agent:$CKPT_G/super_agent_grpo_final.pt" )
for f in $(pick_grid "$CKPT_P" ppo); do
  g=$(basename "$f" .pt | sed 's/.*_g//'); ENTRANTS+=( "sp_g$g:super_agent:$f" )
done
ENTRANTS+=( "sp_final:super_agent:$CKPT_P/super_agent_ppo_final.pt"
            "grpo:grpo:$P1/grpo_$TEACHER_EP.pt"
            "ppo:ppo:$P1/ppo_$TEACHER_EP.pt"
            "rule_based:rule_based"
            "random:random" )
echo "[$(date)] teachers: *_$TEACHER_EP.pt"
echo "[$(date)] tournament entrants (${#ENTRANTS[@]}):"
printf '    %s\n' "${ENTRANTS[@]%%:*}"

mkdir -p "$CAMPAIGN/evals/game-moves"

cd "$REPO"
eval_pair() {  # $1 name  $2.. inference.py agent args
  local name=$1; shift
  echo; echo "[$(date)] === B1: $name ($EVAL_GAMES games) ==="
  PYTHONPATH=. python scripts/inference.py --base-game-only \
    "$@" --games "$EVAL_GAMES" --quiet \
    --move-log "$CAMPAIGN/evals/game-moves/$name.moves.log" \
    | tee "$CAMPAIGN/evals/$name.log" | tail -6
}

# ============================= B1: eval battery ==============================
# THE ablation headline
eval_pair super_grpo_vs_super_ppo \
  --agent1 super_agent --ckpt1 "$CKPT_G/super_agent_grpo_final.pt" \
  --agent2 super_agent --ckpt2 "$CKPT_P/super_agent_ppo_final.pt"

# Each final vs fixed baselines + best teacher
eval_pair super_grpo_vs_random \
  --agent1 super_agent --ckpt1 "$CKPT_G/super_agent_grpo_final.pt" \
  --agent2 random
eval_pair super_ppo_vs_random \
  --agent1 super_agent --ckpt1 "$CKPT_P/super_agent_ppo_final.pt" \
  --agent2 random
eval_pair super_grpo_vs_teacher_grpo \
  --agent1 super_agent --ckpt1 "$CKPT_G/super_agent_grpo_final.pt" \
  --agent2 grpo --ckpt2 "$P1/grpo_$TEACHER_EP.pt"
eval_pair super_ppo_vs_teacher_grpo \
  --agent1 super_agent --ckpt1 "$CKPT_P/super_agent_ppo_final.pt" \
  --agent2 grpo --ckpt2 "$P1/grpo_$TEACHER_EP.pt"

# League gain per branch (distilled = shared starting copy)
eval_pair distilled_vs_super_grpo \
  --agent1 super_agent --ckpt1 "$CKPT_G/super_agent_distilled.pt" \
  --agent2 super_agent --ckpt2 "$CKPT_G/super_agent_grpo_final.pt"
eval_pair distilled_vs_super_ppo \
  --agent1 super_agent --ckpt1 "$CKPT_G/super_agent_distilled.pt" \
  --agent2 super_agent --ckpt2 "$CKPT_P/super_agent_ppo_final.pt"

# Distillation alone vs best teacher
eval_pair distilled_vs_teacher_grpo \
  --agent1 super_agent --ckpt1 "$CKPT_G/super_agent_distilled.pt" \
  --agent2 grpo --ckpt2 "$P1/grpo_$TEACHER_EP.pt"

# ============================ B2: the tournament =============================
TOUR_OUT=$CAMPAIGN/tournament/elo-tournament-$(date +%Y%m%d_%H%M%S)
echo; echo "[$(date)] === B2: tournament (15 entrants, $TOUR_GAMES games/pair) ==="
ENTRANT_ARGS=()
for e in "${ENTRANTS[@]}"; do ENTRANT_ARGS+=( --entrant "$e" ); done
PYTHONUNBUFFERED=1 PYTHONPATH=. python scripts/elo_tournament.py \
  --base-game-only --log-moves \
  "${ENTRANT_ARGS[@]}" \
  --games "$TOUR_GAMES" \
  --out "$TOUR_OUT" || { echo "TOURNAMENT FAILED"; exit 1; }

echo; echo "[$(date)] PART B COMPLETE."
echo "B1 results:  $CAMPAIGN/evals/*.log"
echo "Tournament:  $TOUR_OUT/elo_table.md"
echo; echo "=== FINAL RANKINGS ==="
sed -n '1,30p' "$TOUR_OUT/elo_table.md"
