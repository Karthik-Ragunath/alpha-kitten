#!/usr/bin/env bash
# =============================================================================
# setup_new_machine.sh
#
# Bootstraps a fresh machine for Phase 2 training:
#   1. Clones the repo (branch main) if not already inside it
#   2. Creates a Python 3.12 environment (pyenv virtualenv if available,
#      otherwise a plain venv) and installs dependencies
#   3. Syncs Phase 1 checkpoints from S3 into checkpoints/ (optional)
#   4. Starts Phase 2 training (recipe A, GRPO run, settings from the paper)
#
# The S3 location is read from S3_CHECKPOINTS, either from the environment or
# from the repo's .env file, e.g.  S3_CHECKPOINTS=s3://my-bucket/phase1/
# If it is not set, the sync is skipped and checkpoints/ must already hold the
# Phase 1 checkpoints.
#
# Usage:
#   ./setup_new_machine.sh                 # full setup + start training
#   SKIP_TRAINING=1 ./setup_new_machine.sh # setup only, don't start training
#   DEVICE=cuda ./setup_new_machine.sh     # override training device
# =============================================================================
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/Karthik-Ragunath/alpha-kitten}"
BRANCH="${BRANCH:-main}"
REPO_DIR="${REPO_DIR:-$HOME/alpha-kitten}"
VENV_NAME="exploding-kittens-rl"
PYTHON_VERSION="3.12"

log() { echo -e "\n==> $*"; }

# -----------------------------------------------------------------------------
# 1. Clone the repo
# -----------------------------------------------------------------------------
if [ -f "pyproject.toml" ] && grep -q "exploding-kittens-rl" pyproject.toml 2>/dev/null; then
    REPO_DIR="$(pwd)"
    log "Already inside the repo at $REPO_DIR"
elif [ -d "$REPO_DIR/.git" ]; then
    log "Repo already exists at $REPO_DIR"
else
    log "Cloning $REPO_URL (branch $BRANCH) into $REPO_DIR"
    git clone --branch "$BRANCH" "$REPO_URL" "$REPO_DIR"
fi

cd "$REPO_DIR"
git checkout "$BRANCH"
git pull --ff-only origin "$BRANCH" || true

# S3_CHECKPOINTS: environment first, then the repo's .env (value never printed)
if [ -z "${S3_CHECKPOINTS:-}" ] && [ -f .env ]; then
    S3_CHECKPOINTS="$(grep -E '^S3_CHECKPOINTS=' .env | tail -1 | cut -d= -f2- | tr -d "\"'")"
fi
S3_CHECKPOINTS="${S3_CHECKPOINTS:-}"

# -----------------------------------------------------------------------------
# 2. Python environment
# -----------------------------------------------------------------------------
if command -v pyenv >/dev/null 2>&1; then
    log "Setting up pyenv virtualenv '$VENV_NAME' (Python $PYTHON_VERSION)"
    eval "$(pyenv init -)"
    eval "$(pyenv virtualenv-init -)" 2>/dev/null || true

    if ! pyenv versions --bare | grep -q "^${PYTHON_VERSION}"; then
        pyenv install -s "$PYTHON_VERSION"
    fi
    if ! pyenv versions --bare | grep -qx "$VENV_NAME"; then
        BASE_VERSION="$(pyenv versions --bare | grep "^${PYTHON_VERSION}" | grep -v '/' | sort -V | tail -1)"
        pyenv virtualenv "$BASE_VERSION" "$VENV_NAME"
    fi
    pyenv local "$VENV_NAME"
    PYTHON="$(pyenv which python)"
else
    log "pyenv not found — using a plain venv at $REPO_DIR/.venv"
    if ! command -v python3.12 >/dev/null 2>&1 && ! python3 -c 'import sys; sys.exit(sys.version_info < (3,12))' 2>/dev/null; then
        echo "ERROR: Python >= 3.12 is required. Install python3.12 or pyenv and re-run." >&2
        exit 1
    fi
    PY_BIN="$(command -v python3.12 || command -v python3)"
    [ -d .venv ] || "$PY_BIN" -m venv .venv
    # shellcheck disable=SC1091
    source .venv/bin/activate
    PYTHON="$(command -v python)"
fi

log "Using Python: $("$PYTHON" --version) at $PYTHON"

log "Installing dependencies"
"$PYTHON" -m pip install --upgrade pip
"$PYTHON" -m pip install -r requirements.txt
"$PYTHON" -m pip install -e .

# -----------------------------------------------------------------------------
# 3. Sync Phase 1 checkpoints from S3
# -----------------------------------------------------------------------------
mkdir -p checkpoints logs runs
if [ -n "$S3_CHECKPOINTS" ]; then
    if ! command -v aws >/dev/null 2>&1; then
        log "Installing AWS CLI"
        "$PYTHON" -m pip install awscli
    fi
    log "Syncing Phase 1 checkpoints from S3 (S3_CHECKPOINTS)"
    aws s3 sync "$S3_CHECKPOINTS" checkpoints/
else
    log "S3_CHECKPOINTS not set (environment or .env) - skipping the S3 sync"
fi

# Sanity check: the Phase 1 final checkpoints must exist for Phase 2 training
for agent in ppo grpo dpo sac dream; do
    ckpt="checkpoints/${agent}_ep250000.pt"
    if [ ! -f "$ckpt" ]; then
        echo "ERROR: Missing required Phase 1 checkpoint: $ckpt" >&2
        exit 1
    fi
done
log "All Phase 1 checkpoints present"

# -----------------------------------------------------------------------------
# 4. Start Phase 2 training
# -----------------------------------------------------------------------------
if [ "${SKIP_TRAINING:-0}" = "1" ]; then
    log "SKIP_TRAINING=1 — setup complete, skipping training."
    exit 0
fi

# Use CUDA automatically if available, unless DEVICE is set explicitly
DEVICE="${DEVICE:-$("$PYTHON" -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")')}"
log "Starting Phase 2 training (recipe A, GRPO run) on device: $DEVICE"

PYTHONPATH=. "$PYTHON" scripts/train_phase2.py --algo grpo --group-size 64 \
    --games 1250000 --block-size 64 --vectorized --concurrent-blocks 8 \
    --snapshot-interval 10000 --checkpoint-interval 10000 \
    --kl-target 0.05 --drift-ceiling 2.0 --ewc-lambda 0 --d-model 512 \
    --distill-v2 --distill-stage1-steps 2500 --distill-stage2-steps 1250 --distill-games 500 \
    --ppo-ckpt checkpoints/ppo_ep250000.pt --grpo-ckpt checkpoints/grpo_ep250000.pt \
    --dpo-ckpt checkpoints/dpo_ep250000.pt --sac-ckpt checkpoints/sac_ep250000.pt \
    --dream-ckpt checkpoints/dream_ep250000.pt --rule-based-expert \
    --base-game-only --log-moves --device "$DEVICE" --output-base runs/A/phase2-grpo \
    2>&1 | tee logs/phase2_A_grpo.log
