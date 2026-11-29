# Multi-Agent RL System for Exploding Kittens

A complete multi-agent reinforcement learning system that trains 5 independent RL agents to play the card game **Exploding Kittens**, then combines them into a single **Super-Agent** that surpasses all of them.

## Architecture Overview

```
Phase 1: Independent Agent Training          Phase 2: Super-Agent
+----------+  +----------+  +----------+    +-------------------+
|   PPO    |  |   GRPO   |  |   DPO    |    |   Super-Agent     |
| (Actor-  |  | (Group   |  | (Direct  |    | +--------------+  |
|  Critic) |  |  Policy) |  |  Prefer) |    | | MoE Gating   |  |
+----+-----+  +----+-----+  +----+-----+    | | (Top-2)      |  |
     |             |             |           | +------+-------+  |
+----+-----+  +----------+                  | | 5 Expert Heads|  |
|   SAC    |  |  DREAM   |                  | | (from Ph.1)   |  |
| (Soft    |  | (Deep    |                  | +--------------+  |
|  Actor-  |  |  CFR)    |   League         | | Shared        |  |
|  Critic) |  +----------+   Training  +--->| | Transformer   |  |
+----------+       |          + EWC    |    | | Backbone      |  |
     |             |          + Distil |    | +--------------+  |
     +----->-------+----->----+--------+    +-------------------+
          Self-Play Training
          vs Random & Rule-Based
```

## Project Structure

```
src/
  environment/          # Exploding Kittens game engine
    cards.py            # 24 card types, Deck class
    game_state.py       # GamePhase, PlayerState, GameState
    game_engine.py      # Pure state machine (step function)
    action_space.py     # 186 flat discrete actions with masking
    observation.py      # 512-dim observation encoding
    exploding_kittens_env.py  # PettingZoo AEC wrapper

  agents/               # All agent implementations
    base_agent.py       # Abstract base class
    random_agent.py     # Uniform random baseline
    rule_based_agent.py # Heuristic baseline
    networks.py         # TransformerBackbone, MaskedPolicyHead, ValueHead
    ppo_agent.py        # Proximal Policy Optimization
    grpo_agent.py       # Group Relative Policy Optimization
    dpo_agent.py        # Direct Preference Optimization
    sac_agent.py        # Soft Actor-Critic (Discrete)
    dream_agent.py      # Deep Regret minimization (CFR)

  phase2/               # Super-Agent system
    elo_rating.py       # Elo rating tracker
    league.py           # AlphaStar-inspired league training
    super_agent.py      # MoE architecture with gating
    policy_distillation.py  # KL divergence teacher-student
    continual_learner.py    # EWC + Experience Replay

  training/             # Training infrastructure
    self_play.py        # Self-play episode collection
    trainer.py          # Generic training loop
    replay_buffer.py    # Rollout + Replay buffers

scripts/                # Runnable scripts
  train_phase1.py       # Train individual agents
  train_phase2.py       # League training
  inference.py          # AI vs AI with visualization
  play_human.py         # Human vs AI interactive game
  elo_tournament.py     # Round-robin tournament + Bradley-Terry ratings
```

## Quick Start

```bash
# Install
pip install -e .

# Run tests
pytest tests/ -v
```

## Training

### Phase 1 — Train Individual Agents

Train any of the 5 agents (`ppo`, `grpo`, `dpo`, `sac`, `dream`):

```bash
# Train a single agent (uses configs/<agent>.yaml by default)
python scripts/train_phase1.py --agent ppo --episodes 10000
python scripts/train_phase1.py --agent sac --episodes 10000

# Use a custom config
python scripts/train_phase1.py --agent grpo --config configs/grpo.yaml --episodes 5000

# Quick smoke test of one agent
python scripts/train_phase1.py --agent ppo --episodes 20
```

| Flag | Purpose | Default |
|------|---------|---------|
| `--agent` | Algorithm to train (`ppo`, `grpo`, `dpo`, `sac`, `dream`) | `ppo` |
| `--config` | Path to YAML config file | `configs/{agent}.yaml` |
| `--episodes` | Override `total_episodes` from config | value in YAML (100,000) |

Each agent reads its constructor parameters from the corresponding YAML config
in `configs/`. Agent-specific parameters (e.g. SAC's `tau`, DPO's `beta`) are
automatically wired through — see `scripts/train_phase1.py` for details.

### Phase 2 — League Training & Super-Agent

```bash
python scripts/train_phase2.py --games 5000
```

## Inference & Play

```bash
# Play against the AI
python scripts/play_human.py --opponent rule_based

# Watch AI vs AI
python scripts/inference.py --agent1 ppo --agent2 rule_based --games 5

# Run a round-robin tournament
python scripts/elo_tournament.py --base-game-only --games 50 --out results/tour \
    --entrant random:random --entrant rule_based:rule_based \
    --entrant ppo:ppo:path/to/ppo_ep250000.pt
```

## Documentation

| Document | Description |
|----------|-------------|
| [Architecture](architecture.md) | System architecture and design decisions |
| [PPO Agent](ppo.md) | Proximal Policy Optimization |
| [GRPO Agent](grpo.md) | Group Relative Policy Optimization |
| [DPO Agent](dpo.md) | Direct Preference Optimization |
| [SAC Agent](sac.md) | Soft Actor-Critic (Discrete) |
| [DREAM Agent](dream.md) | Deep Regret Minimization (CFR) |
| [Super-Agent](super_agent.md) | MoE architecture + league training |
| [Continual Learning](continual_learning.md) | EWC + Experience Replay |
| [Training Guide](training.md) | How to train all agents |
| [Inference Guide](inference.md) | How to run inference and play |

## Key Numbers

- **24** card types (base + 2 expansions)
- **186** discrete actions (with legal action masking)
- **512**-dimensional observation vector
- **256**-dimensional transformer features
- **5** RL algorithms (PPO, GRPO, DPO, SAC, DREAM)
- **208** tests (all passing)

## Tech Stack

- Python 3.12+
- PyTorch 2.x
- PettingZoo (AEC API for multi-agent)
- NumPy, PyYAML, TensorBoard
