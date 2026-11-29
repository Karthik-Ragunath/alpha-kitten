# Super-Agent (Mixture of Experts + League Training)

## Intuition

Imagine you're assembling an all-star team. You have five specialists -- one great at bluffing, one at defense, one at card counting, one at aggressive play, one at reading opponents. Instead of picking just one, you build a **committee** where the two most relevant experts vote on each decision, and a **gating network** learns which experts to consult for each game situation.

That's the Super-Agent: a Mixture of Experts (MoE) architecture that combines the knowledge of all five Phase 1 agents (PPO, GRPO, DPO, SAC, DREAM) into a single agent that's smarter than any individual.

## Architecture

```
Input: 512-dim observation
            |
   Shared TransformerBackbone
   (8 segments -> 256-dim features)
            |
     +------+------+
     |             |
     v             v
  MoE Policy    Value Head
     |          Linear(256,128)
     |          -> GELU
     |          -> Linear(128,1)
     |             |
     v             v
  Gating Net    V(s) scalar
  Linear(256,5)
  Top-2 sparse
     |
     v
  +---+---+---+---+---+
  | E1| E2| E3| E4| E5|   5 Expert Policy Heads
  |PPO|GRP|DPO|SAC|DRM|   Each: Linear(256, 186)
  +---+---+---+---+---+
     |   |   |   |   |
     v   v   v   v   v
  Weighted sum (top-2 experts only)
            |
     Mask illegal actions
     log_softmax
            |
     Action probabilities (186-dim)
```

### Top-2 Sparse Gating

The gating network outputs 5 logits (one per expert). Only the **top 2** are kept; the rest are zeroed out. This means:

- Only 2 experts contribute to each decision (saves compute)
- Different game situations can route to different expert pairs
- A **load balancing loss** encourages all experts to be used roughly equally

```
Example gating weights for different situations:

Situation: "Holding a Defuse, deck is safe"
  Expert weights: [0.0, 0.6, 0.0, 0.4, 0.0]
                        GRPO        SAC
  -> Consult the exploration (GRPO) and value-aware (SAC) experts

Situation: "No Defuse, Exploding Kitten nearby"
  Expert weights: [0.7, 0.0, 0.0, 0.0, 0.3]
                   PPO                  DREAM
  -> Consult the safe-play (PPO) and game-theory (DREAM) experts
```

## How It Learns

### Phase 2 Training Pipeline

```
Step 1: Initialize experts from Phase 1 checkpoints
        copy PPO's policy head weights -> Expert 1
        copy GRPO's policy head weights -> Expert 2
        copy DPO's policy head weights -> Expert 3
        copy SAC's policy head weights -> Expert 4
        copy DREAM's policy head weights -> Expert 5

Step 2: League Training (AlphaStar-inspired)
        +-------------------------------------------+
        |  League Pool                              |
        |  [Random] [Rule-Based] [PPO] [GRPO] ...  |
        |  [DPO] [SAC] [DREAM] [Super_snap_1000]   |
        +-------------------------------------------+
                        |
        PFSP Matchmaking: pick opponent super-agent
        loses to most (prioritized fictitious self-play)
                        |
        Play match -> collect trajectory
                        |
        PPO update on MoE architecture:
          loss = policy_loss + 0.5*value_loss
                 - 0.01*entropy + 0.01*load_balance_loss
                        |
        Every 1000 games: snapshot super-agent, add to league

Step 3: Continual Learning (prevent forgetting)
        EWC penalty after each opponent switch
        Experience Replay: 70% current + 30% historical
```

### The Loss Function

```
L_total = L_policy + 0.5 * L_value - 0.01 * H(pi) + 0.01 * L_balance

Where:
  L_policy  = PPO clipped surrogate loss (same as PPO agent)
  L_value   = MSE(V(s), returns)
  H(pi)     = entropy bonus (encourages exploration)
  L_balance = num_experts * sum(avg_weight_i^2)
              (penalizes routing everything to one expert)
```

## League Training: PFSP Matchmaking

**Prioritized Fictitious Self-Play** ensures the super-agent doesn't just beat easy opponents:

```python
# For each opponent in the league:
loss_rate = 1.0 - win_rate_against_opponent

# Higher loss rate = more likely to be selected
# Example:
#   vs Random:     win 90%  -> loss_rate 0.10 -> low priority
#   vs Rule-Based: win 60%  -> loss_rate 0.40 -> medium priority
#   vs DREAM:      win 30%  -> loss_rate 0.70 -> HIGH priority
#
# Result: Super-agent trains mostly against DREAM (its hardest opponent)
```

With probability `pfsp_p=0.7`, matchmaking uses PFSP. Otherwise, a random opponent is chosen (to maintain diversity).

## Expert Initialization

```python
# Copy trained policy head weights from Phase 1 agents
super_agent.initialize_from_experts([
    trained_ppo,    # Expert 0
    trained_grpo,   # Expert 1
    trained_dpo,    # Expert 2
    trained_sac,    # Expert 3
    trained_dream,  # Expert 4
])

# This copies the Linear(256, 186) weights from each agent's
# MaskedPolicyHead into the corresponding MoE expert head
```

## Inference

At test time:

```
1. Observe game state -> 512-dim vector
2. TransformerBackbone -> 256-dim features
3. Gating network picks top-2 experts (e.g., Expert 1 and Expert 4)
4. Each selected expert produces action logits (186-dim)
5. Weighted combination: logits = w1 * E1(feat) + w4 * E4(feat)
6. Mask illegal actions -> softmax -> sample action
```

## Elo Rating System

The league tracks all agents with Elo ratings:

```
After each match:
  expected_score = 1 / (1 + 10^((R_opponent - R_self) / 400))
  new_rating = old_rating + K * (actual_score - expected_score)
  K = 32 (standard K-factor)

Example:
  Super-Agent (1300) beats DREAM (1250)
  Expected: 1 / (1 + 10^(-50/400)) = 0.571
  New rating: 1300 + 32 * (1.0 - 0.571) = 1313.7
```

## Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| num_experts | 5 | Number of expert policy heads |
| top_k | 2 | Experts active per decision |
| lr | 3e-4 | Learning rate |
| gamma | 0.99 | Discount factor |
| clip_eps | 0.2 | PPO clip epsilon |
| entropy_coeff | 0.01 | Entropy bonus coefficient |
| lb_coeff | 0.01 | Load balancing loss coefficient |
| d_model | 256 | Transformer hidden dimension |
| pfsp_p | 0.7 | PFSP matchmaking probability |
| snapshot_interval | 1000 | Games between league snapshots |

## Strengths and Weaknesses

**Strengths:**
- Combines diverse strategies from 5 different RL paradigms
- Sparse gating keeps inference fast (only 2 experts compute per step)
- League training provides curriculum of increasing difficulty
- Can specialize different experts for different game situations
- Load balancing prevents expert collapse (all experts stay useful)

**Weaknesses:**
- Requires all 5 Phase 1 agents to be trained first
- More parameters than a single agent (~5x policy head params)
- League training is slow (thousands of games against many opponents)
- Gating can be noisy early in training
- EWC/replay adds complexity to prevent catastrophic forgetting

## Code Reference

- `src/phase2/super_agent.py` -- SuperAgent, GatingNetwork, MoEPolicyHead
- `src/phase2/league.py` -- League, LeagueAgent, PFSP matchmaking
- `src/phase2/elo_rating.py` -- EloSystem
- `src/phase2/policy_distillation.py` -- PolicyDistiller
- `src/phase2/continual_learner.py` -- EWC, ExperienceReplay
- `scripts/train_phase2.py` -- Phase 2 training script
