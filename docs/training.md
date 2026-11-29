# Training Guide

## Overview

Training happens in two phases:

```
Phase 1: Train 5 independent RL agents via self-play
Phase 2: Combine into a Super-Agent via league training + distillation + EWC
```

## Phase 1: Individual Agent Training

### Quick Start

```bash
# Train PPO agent (default)
python scripts/train_phase1.py --agent ppo --episodes 10000

# Train with custom config
python scripts/train_phase1.py --agent ppo --config configs/ppo.yaml --episodes 50000
```

### How Self-Play Works

Each training episode:

```
1. Create a 2-player Exploding Kittens game
2. Player 0 = learner (the agent being trained)
3. Player 1 = opponent (random, rule-based, or historical self-play copy)
4. Play the full game, collecting:
   - Observations (512-dim vectors)
   - Actions taken (integers 0-185)
   - Legal action masks (186-dim boolean)
   - Rewards (+1 win, -1 elimination, 0 otherwise)
5. Feed trajectory to agent.update()
6. Agent learns from the experience
```

### Training Each Agent

#### PPO

```bash
python scripts/train_phase1.py --agent ppo --episodes 50000
```

PPO trains on-policy: collects a batch of self-play games, runs 4 epochs of updates, then discards the data and collects fresh games. Expects to see improvement after ~5,000 episodes.

**Config** (`configs/ppo.yaml`):
```yaml
agent:
  learning_rate: 3.0e-4
  gamma: 0.99
  gae_lambda: 0.95
  clip_eps: 0.2
  entropy_coeff: 0.01
  ppo_epochs: 4
  batch_size: 64
```

#### GRPO

GRPO needs groups of episodes. With `group_size=16`, it updates every 16 games. Train for at least 10,000 episodes to get ~600 updates.

Key: No value function -- advantages come from comparing returns within each group.

#### DPO

DPO has two stages:
1. **Behavioral cloning** (first ~300 games): learns to imitate self-play actions
2. **DPO training** (remaining games): learns from win/loss preference pairs

You'll see `train/dpo_loss` metrics only after the BC pretrain phase completes.

#### SAC

SAC is off-policy: it stores all transitions in a replay buffer (100k capacity) and samples random mini-batches. This means:
- **More sample-efficient** than on-policy methods
- Needs `min_buffer_size` transitions before first update
- Keep training longer to fill the buffer and see improvements

#### DREAM

DREAM (Deep CFR) is the most unique:
- **No policy gradient** -- uses regret minimization instead
- Trains two networks: advantage (regrets) and strategy (average policy)
- Converges to Nash equilibrium, making it theoretically strongest against adversaries
- Needs many episodes to fill reservoir buffers before meaningful updates

### Evaluation During Training

The Trainer automatically evaluates every `eval_interval` episodes:

```
Episode 1000: win_rate=0.520    (barely better than random)
Episode 5000: win_rate=0.610    (learning some strategy)
Episode 10000: win_rate=0.720   (solid against random)
Episode 50000: win_rate=0.850   (strong)
```

### Checkpointing

Checkpoints are saved every `checkpoint_interval` episodes:

```
checkpoints/
  ppo_ep5000.pt
  ppo_ep10000.pt
  ppo_ep50000.pt
```

Load a checkpoint:
```python
agent = PPOAgent(NUM_ACTIONS, OBS_DIM)
agent.load("checkpoints/ppo_ep50000.pt")
```

## Phase 2: Super-Agent Training

### Step 1: Initialize from Phase 1

```python
from src.phase2.super_agent import SuperAgent

super_agent = SuperAgent(NUM_ACTIONS, OBS_DIM, num_experts=5)

# Load trained Phase 1 agents
ppo = PPOAgent(NUM_ACTIONS, OBS_DIM); ppo.load("checkpoints/ppo.pt")
grpo = GRPOAgent(NUM_ACTIONS, OBS_DIM); grpo.load("checkpoints/grpo.pt")
# ... load all 5

super_agent.initialize_from_experts([ppo, grpo, dpo, sac, dream])
```

### Step 2: League Training

```bash
python scripts/train_phase2.py --games 5000
```

This creates a league with:
- Frozen baselines: Random, Rule-Based
- Frozen Phase 1 agents: PPO, GRPO, DPO, SAC, DREAM
- Trainable: Super-Agent

The super-agent trains via PFSP matchmaking, focusing on its weakest matchups.

### Step 3: Policy Distillation (Optional)

Before league training, you can distill teacher knowledge:

```python
from src.phase2.policy_distillation import PolicyDistiller

distiller = PolicyDistiller(
    student_backbone=super_agent.backbone,
    student_policy=super_agent.moe_policy,
    teachers=[ppo, grpo, dpo, sac, dream],
    lr=1e-4,
)

# 3-stage curriculum:
# Stage 1: Distill from individual experts
for step in range(1000):
    metrics = distiller.distill_step(obs_batch, mask_batch, teacher_idx=step % 5)

# Stage 2: Distill from teacher mixture
for step in range(1000):
    metrics = distiller.distill_step(obs_batch, mask_batch, teacher_idx=None)

# Stage 3: Self-play RL fine-tuning (league training)
```

### Step 4: Continual Learning

When cycling through opponents in the league:

```python
from src.phase2.continual_learner import EWC, ExperienceReplay

ewc = EWC(super_agent.backbone, ewc_lambda=1000.0)
replay = ExperienceReplay(capacity=10000, replay_ratio=0.3)

# After training against each opponent:
ewc.compute_fisher(training_data)  # Record which params matter

# During subsequent training:
total_loss = task_loss + ewc.penalty()  # Resist changing important params
```

## Monitoring Training

### TensorBoard

```bash
tensorboard --logdir runs/
```

Key metrics to watch:

| Metric | Meaning | Good Trend |
|--------|---------|------------|
| `train/policy_loss` | PPO/GRPO surrogate loss | Decreases, then stabilizes |
| `train/value_loss` | Value function error | Decreases |
| `train/entropy` | Policy randomness | Slowly decreases (but not to 0!) |
| `train/kl` | KL from reference (GRPO) | Stays near kl_target |
| `train/alpha` | SAC temperature | Converges to stable value |
| `eval/win_rate_vs_random` | Win rate | Increases toward 0.8+ |

### Expected Training Timeline

| Agent | Episodes to 60% WR | Episodes to 80% WR | Notes |
|-------|--------------------|--------------------|-------|
| PPO | ~3,000 | ~20,000 | Steady improvement |
| GRPO | ~5,000 | ~25,000 | Needs groups to accumulate |
| DPO | ~5,000 | ~30,000 | Slow start (BC pretrain) |
| SAC | ~2,000 | ~15,000 | Sample efficient (off-policy) |
| DREAM | ~10,000 | ~40,000 | Slow but theoretically strongest |

## Configuration Files

All configs are in `configs/`:

```yaml
# configs/base.yaml - Shared settings
environment:
  num_players: 4
  max_turns: 500
  nope_max_depth: 3
training:
  total_episodes: 100000
  eval_interval: 1000
  eval_games: 100
  checkpoint_interval: 5000
```

Agent-specific configs override the base. See `configs/ppo.yaml`, `configs/grpo.yaml`, etc.

## Tips

1. **Start with PPO** -- it's the most straightforward and debuggable
2. **Use 2 players** for faster training (4-player games are ~3x slower)
3. **Train against rule_based** once random is beaten -- it provides a harder curriculum
4. **Watch entropy** -- if it drops to 0, the policy has collapsed (increase entropy_coeff)
5. **SAC is most sample-efficient** -- good for quick iteration
6. **DREAM is slowest but most robust** -- worth the wait for adversarial settings
7. **Save checkpoints frequently** -- RL training can be unstable

## Code Reference

- `scripts/train_phase1.py` -- Phase 1 training entry point
- `scripts/train_phase2.py` -- Phase 2 league training
- `src/training/trainer.py` -- Generic training loop
- `src/training/self_play.py` -- Self-play episode collection
- `src/training/replay_buffer.py` -- RolloutBuffer, ReplayBuffer
- `configs/*.yaml` -- All configuration files
