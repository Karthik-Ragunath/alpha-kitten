#!/usr/bin/env bash
# ============================================================================
# ONE-SHOT FULL PIPELINE: preflight -> Phase 1 -> Phase 2 -> Part B
# ============================================================================
# Chains the three existing stage scripts into a single campaign, reusing the
# exact same on-disk layout, logging, move logs, TensorBoard dirs and wandb
# projects they already produce. Nothing about the artifact structure changes;
# this only removes the need to babysit the handoffs.
#
#   Stage 0  preflight     rules tests + draw check + env checks  (~2 min)
#   Stage 1  phase1        5 specialists, 250k episodes each      (~1-2 days)
#   Stage 2  phase2        distill once + 2 league branches       (~1 day)
#   Stage 3  partb         8 head-to-heads + 15-entrant Elo       (~4-6 h)
#
# USAGE (always inside tmux):
#   bash scripts/rerun/run_full_pipeline.sh
#
#   # resume: finished stages are detected and skipped automatically
#   CAMPAIGN=/path/to/train-run-20261004_120000 bash scripts/rerun/run_full_pipeline.sh
#
#   # run only some stages
#   STAGES="phase2 partb" bash scripts/rerun/run_full_pipeline.sh
#
#   # quick end-to-end rehearsal of the whole chain (~30 min, tiny budgets)
#   SMOKE=1 bash scripts/rerun/run_full_pipeline.sh
#
# ENV OVERRIDES
#   CAMPAIGN        campaign dir (default: a new timestamped one)
#   STAGES          subset of "preflight phase1 phase2 partb" (default: all)
#   FORCE           1 = re-run stages even if their outputs already exist
#   SMOKE           1 = tiny budgets everywhere, for rehearsing the pipeline
#   SEQUENTIAL      1 = Phase-2 branches one after the other instead of both
#   EVAL_GAMES      games per Part-B head-to-head  (default 300)
#   TOUR_GAMES      games per tournament pair      (default 300)
#   SKIP_PREFLIGHT_TESTS  1 = skip the pytest sweep (not recommended)
# ============================================================================
set -uo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
RERUN="${RERUN:-$REPO/runs}"   # artifacts only

SMOKE=${SMOKE:-0}
FORCE=${FORCE:-0}
STAGES=${STAGES:-"preflight phase1 phase2 partb"}
SEQUENTIAL=${SEQUENTIAL:-0}
SKIP_PREFLIGHT_TESTS=${SKIP_PREFLIGHT_TESTS:-0}

if [ "$SMOKE" = 1 ]; then
  KIND=smoke;      RUN_PREFIX=smoke
  P2_GAMES=${P2_GAMES:-2000};  P2_SNAP=${P2_SNAP:-500}
  P2_DISTILL_GAMES=${P2_DISTILL_GAMES:-30}; P2_S1=${P2_S1:-60}; P2_S2=${P2_S2:-30}
  EVAL_GAMES=${EVAL_GAMES:-20}; TOUR_GAMES=${TOUR_GAMES:-20}
  FUZZ=${FUZZ:-500}
else
  KIND=train-run;  RUN_PREFIX=train-run
  P2_GAMES=${P2_GAMES:-1000000}; P2_SNAP=${P2_SNAP:-10000}
  P2_DISTILL_GAMES=${P2_DISTILL_GAMES:-500}; P2_S1=${P2_S1:-2500}; P2_S2=${P2_S2:-1250}
  EVAL_GAMES=${EVAL_GAMES:-300}; TOUR_GAMES=${TOUR_GAMES:-300}
  FUZZ=${FUZZ:-20000}
fi

CAMPAIGN="${CAMPAIGN:-$RERUN/$KIND-$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$CAMPAIGN" "$RERUN"
LOG="$CAMPAIGN/pipeline.log"
export CAMPAIGN

say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
hr()  { echo "================================================================" | tee -a "$LOG"; }
want() { [[ " $STAGES " == *" $1 "* ]]; }

STAGE_T0=0
begin() { STAGE_T0=$SECONDS; hr; say "STAGE: $1"; hr; }
done_() { say "STAGE $1 finished in $(( (SECONDS-STAGE_T0)/60 )) min"; }
die()   { say "FAILED at stage $1 — $2"; say "pipeline log: $LOG"; exit 1; }

hr
say "FULL PIPELINE"
say "campaign : $CAMPAIGN"
say "repo     : $REPO  (git $(cd "$REPO" && git rev-parse --short HEAD))"
say "mode     : $([ "$SMOKE" = 1 ] && echo SMOKE || echo FULL)   stages: $STAGES"
say "phase2   : $P2_GAMES games/branch, snapshot every $P2_SNAP"
say "part B   : $EVAL_GAMES games/matchup, $TOUR_GAMES games/tournament pair"
hr
echo "$CAMPAIGN" > "$RERUN/LATEST_CAMPAIGN"

cd "$REPO"

# ---------------------------------------------------------------------------
# STAGE 0: preflight. Cheap, and it catches exactly the class of bug that
# silently wastes days of GPU: a rules regression, a draw-producing deadlock,
# a missing wandb key, no GPU.
# ---------------------------------------------------------------------------
if want preflight; then
  begin "0/preflight"
  PRE="$CAMPAIGN/preflight"; mkdir -p "$PRE"

  say "ruleset config check"
  python3 - <<'PY' 2>&1 | tee -a "$LOG" || die preflight "config check"
import sys, yaml, pathlib
bad = []
for f in sorted(pathlib.Path("configs").glob("*.yaml")):
    env = (yaml.safe_load(f.read_text()) or {}).get("environment", {})
    if env.get("num_players") != 2:
        bad.append(f"{f.name}: num_players={env.get('num_players')} (want 2)")
    if env.get("nope_max_depth", 0) < 8:
        bad.append(f"{f.name}: nope_max_depth={env.get('nope_max_depth')} (want >=8)")
for b in bad:
    print("  BAD:", b)
print("  all configs: 2 players, unbounded nope chains" if not bad else "")
sys.exit(1 if bad else 0)
PY

  if [ "$SKIP_PREFLIGHT_TESTS" != 1 ]; then
    say "environment test suite (rules conformance + 349-scenario smoke)"
    python -m pytest tests/test_environment -q > "$PRE/pytest.log" 2>&1 \
      || { tail -30 "$PRE/pytest.log" | tee -a "$LOG"; die preflight "environment tests"; }
    tail -1 "$PRE/pytest.log" | tee -a "$LOG"
  fi

  say "rules smoke test + ${FUZZ}-game fuzz (writes docs/environment-rules-smoke-test*.md)"
  PYTHONPATH=. python scripts/rules_smoke_test.py --fuzz "$FUZZ" \
    > "$PRE/rules_smoke.log" 2>&1 || { tail -30 "$PRE/rules_smoke.log" | tee -a "$LOG"; die preflight "rules smoke test"; }
  grep -E "clean|dead masks" "$PRE/rules_smoke.log" | tee -a "$LOG"
  cp docs/environment-rules-smoke-test*.md "$PRE/" 2>/dev/null

  say "draw check: 2000 random 2-player games must produce ZERO draws"
  PYTHONPATH=. python - <<'PY' 2>&1 | tee -a "$LOG" || die preflight "draw check"
import random, sys, numpy as np
from src.environment.game_engine import GameEngine
from src.environment import action_space as A
enc, rng, draws, turns = A.ActionEncoder(), random.Random(0), 0, []
for ep in range(2000):
    s = GameEngine.create_initial_state(num_players=2, seed=ep, base_game_only=True)
    for _ in range(5000):
        if s.is_game_over: break
        m = enc.get_action_mask(s)
        if not m.any(): break
        s = GameEngine.step(s, enc.decode(int(rng.choice(np.flatnonzero(m))), s), rng)
    if sum(p.alive for p in s.players) != 1: draws += 1
    turns.append(s.turn_number)
print(f"  draws={draws}/2000  avg_turns={np.mean(turns):.1f}  max_turns={max(turns)}")
sys.exit(1 if draws else 0)
PY

  say "wandb key present in .env (value never printed)"
  grep -q '^WANDB_API_KEY=.\+' "$REPO/.env" 2>/dev/null \
    && say "  WANDB_API_KEY found" \
    || say "  WARNING: no WANDB_API_KEY in $REPO/.env — training will run with wandb disabled"

  say "GPU"
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader 2>&1 | sed 's/^/  /' | tee -a "$LOG" \
    || say "  WARNING: nvidia-smi unavailable"

  (cd "$REPO" && git rev-parse HEAD && git status --short) > "$PRE/git-state.txt" 2>&1
  done_ "0/preflight"
fi

# ---------------------------------------------------------------------------
# STAGE 1: Phase 1 — five specialists in parallel.
#   -> $CAMPAIGN/phase1/{checkpoints,logs,logs/game-moves,tensorboard,wandb}
# ---------------------------------------------------------------------------
P1="$CAMPAIGN/phase1/checkpoints"
EP=$([ "$SMOKE" = 1 ] && echo ep1000 || echo ep250000)
phase1_done() {
  for a in ppo grpo dpo sac dream; do [ -f "$P1/${a}_final.pt" ] || return 1; done; return 0
}
if want phase1; then
  if phase1_done && [ "$FORCE" != 1 ]; then
    say "SKIP 1/phase1 — all 5 final checkpoints already present in $P1"
  else
    begin "1/phase1 (5 specialists)"
    CAMPAIGN="$CAMPAIGN" KIND="$KIND" bash "$REPO/scripts/rerun/run_phase1_all.sh" \
      2>&1 | tee -a "$LOG"
    phase1_done || die phase1 "not all 5 final checkpoints were produced; see $CAMPAIGN/phase1/logs/*_stdout.log"
    done_ "1/phase1"
  fi
fi

# ---------------------------------------------------------------------------
# STAGE 2: Phase 2 — distill once, then two league branches from that same copy.
#   -> $CAMPAIGN/phase2-{grpo,ppo}/training-<ts>/{checkpoints,runs,game-moves}
# ---------------------------------------------------------------------------
find_final() { ls -t "$CAMPAIGN"/phase2-"$1"/training-*/checkpoints/super_agent_"$1"_final.pt 2>/dev/null | head -1; }
phase2_done() { [ -n "$(find_final grpo)" ] && [ -n "$(find_final ppo)" ]; }
if want phase2; then
  if phase2_done && [ "$FORCE" != 1 ]; then
    say "SKIP 2/phase2 — both branch final checkpoints already present"
  else
    begin "2/phase2 (distill + GRPO league + PPO league)"
    for a in ppo grpo dpo sac dream; do
      [ -f "$P1/${a}_${EP}.pt" ] || die phase2 "missing teacher checkpoint $P1/${a}_${EP}.pt"
    done
    CAMPAIGN="$CAMPAIGN" GAMES="$P2_GAMES" SNAP="$P2_SNAP" EP="$EP" \
    DISTILL_GAMES="$P2_DISTILL_GAMES" S1="$P2_S1" S2="$P2_S2" \
    RUN_PREFIX="$RUN_PREFIX" SEQUENTIAL="$SEQUENTIAL" \
      bash "$REPO/scripts/rerun/run_phase2_both.sh" \
      2>&1 | tee -a "$CAMPAIGN/phase2-launch.log" | tee -a "$LOG"
    phase2_done || die phase2 "a branch did not finish; see $CAMPAIGN/phase2-*/train-run-stdout.log (resume with --resume-ckpt, see README.md)"
    done_ "2/phase2"
  fi
fi

# ---------------------------------------------------------------------------
# STAGE 3: Part B — eval battery then the offline Elo tournament.
#   -> $CAMPAIGN/evals/{*.log,game-moves/}  and  $CAMPAIGN/tournament/elo-*/
# ---------------------------------------------------------------------------
if want partb; then
  LATEST_TOUR=$(ls -td "$CAMPAIGN"/tournament/elo-tournament-* 2>/dev/null | head -1)
  if [ -n "$LATEST_TOUR" ] && [ -f "$LATEST_TOUR/elo_table.md" ] && [ "$FORCE" != 1 ]; then
    say "SKIP 3/partb — tournament already complete at $LATEST_TOUR"
  else
    begin "3/partb (evals + offline Elo tournament)"
    CAMPAIGN="$CAMPAIGN" EVAL_GAMES="$EVAL_GAMES" TOUR_GAMES="$TOUR_GAMES" \
      bash "$REPO/scripts/rerun/run_part_b.sh" \
      2>&1 | tee -a "$CAMPAIGN/partb-launch.log" | tee -a "$LOG"
    LATEST_TOUR=$(ls -td "$CAMPAIGN"/tournament/elo-tournament-* 2>/dev/null | head -1)
    [ -f "$LATEST_TOUR/elo_table.md" ] || die partb "no elo_table.md produced; see $CAMPAIGN/partb-launch.log"
    done_ "3/partb"
  fi
fi

# ---------------------------------------------------------------------------
hr
say "PIPELINE COMPLETE in $(( SECONDS/3600 ))h $(( (SECONDS%3600)/60 ))m"
hr
cat <<EOF | tee -a "$LOG"

ARTIFACTS  (campaign: $CAMPAIGN)
  pipeline.log                       this run's narration
  preflight/                         rules reports, pytest log, git state
  configs/                           generated per-agent YAMLs
  phase1/
    checkpoints/<agent>_ep*.pt       every Phase-1 checkpoint
    logs/<agent>_stdout.log          per-agent training stdout
    logs/game-moves/<agent>/         move logs, 1000 games per file
    tensorboard/<agent>/             Phase-1 curves
    wandb/                           Phase-1 wandb run dirs
  phase2-{grpo,ppo}/
    training-<ts>/checkpoints/       super_agent_{distilled,<algo>_g*,<algo>_final}.pt
    training-<ts>/game-moves/        move logs
    training-<ts>/runs/              TensorBoard
    train-run-stdout.log             branch stdout
    wandb/                           branch wandb run dirs
  evals/<matchup>.log                head-to-head results
  evals/game-moves/<matchup>.moves.log
  tournament/elo-tournament-<ts>/    elo_table.md, win_matrix.md, results.jsonl,
                                     game-moves/<A>_vs_<B>.log

CURVES
  tensorboard --logdir $CAMPAIGN/phase1/tensorboard
  tensorboard --logdir $CAMPAIGN/phase2-grpo
  tensorboard --logdir $CAMPAIGN/phase2-ppo
  wandb: project RL-Game, runs $RUN_PREFIX-phase1-*, $RUN_PREFIX-phase2-{grpo,ppo}

EOF
if [ -n "${LATEST_TOUR:-}" ] && [ -f "$LATEST_TOUR/elo_table.md" ]; then
  say "FINAL RANKINGS ($LATEST_TOUR/elo_table.md)"
  sed -n '1,25p' "$LATEST_TOUR/elo_table.md" | tee -a "$LOG"
fi
