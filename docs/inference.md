# Inference Guide

## Overview

Inference means using a trained agent to play Exploding Kittens. There are three modes:

```
1. AI vs AI     -- Watch agents compete (scripts/inference.py)
2. Human vs AI  -- Play against an agent (scripts/play_human.py)
3. Tournament   -- Round-robin with Bradley-Terry ratings (scripts/elo_tournament.py)
```

## How Inference Works

Every agent follows the same loop:

```
while game not over:
    1. Observe game state -> 512-dim vector + 186-dim action mask
    2. Feed through neural network:
       obs -> TransformerBackbone -> 256-dim features -> PolicyHead -> action logits
    3. Mask illegal actions (set to -infinity)
    4. Sample from resulting probability distribution
    5. Execute action in environment
```

### Action Selection (All Neural Agents)

```python
with torch.no_grad():
    # Encode observation
    obs_tensor = torch.FloatTensor(obs).unsqueeze(0)    # (1, 512)
    mask_tensor = torch.FloatTensor(action_mask).unsqueeze(0)  # (1, 186)

    # Forward pass
    features = backbone(obs_tensor)           # (1, 256)
    log_probs = policy_head(features, mask_tensor)  # (1, 186)

    # Sample action
    probs = log_probs.exp()                   # (1, 186)
    action = Categorical(probs).sample()      # scalar
```

The DREAM agent is different -- it uses **regret matching** instead of a learned policy:

```python
regrets = advantage_net(obs)          # predicted regrets for each action
positive = clamp(regrets, min=0)      # only positive regrets
probs = positive / positive.sum()     # normalize to probabilities
action = Categorical(probs).sample()
```

## Script 1: AI vs AI (`scripts/inference.py`)

Watch two agents play with full game narration.

### Basic Usage

```bash
# Watch PPO vs Random (5 games with narration)
python scripts/inference.py --agent1 ppo --agent2 random --games 5

# Quick benchmark (no narration, just results)
python scripts/inference.py --agent1 rule_based --agent2 random --games 100 --quiet
```

### With Trained Checkpoints

```bash
# Load trained models
python scripts/inference.py \
    --agent1 ppo --ckpt1 checkpoints/ppo_ep50000.pt \
    --agent2 grpo --ckpt2 checkpoints/grpo_ep50000.pt \
    --games 20

# Super-agent vs DREAM
python scripts/inference.py \
    --agent1 super_agent --ckpt1 checkpoints/super.pt \
    --agent2 dream --ckpt2 checkpoints/dream.pt
```

### Available Agent Types

| Agent | Name | Needs Checkpoint? |
|-------|------|-------------------|
| Random | `random` | No |
| Rule-Based | `rule_based` | No |
| PPO | `ppo` | Recommended |
| GRPO | `grpo` | Recommended |
| DPO | `dpo` | Recommended |
| SAC | `sac` | Recommended |
| DREAM | `dream` | Recommended |
| Super-Agent | `super_agent` | Recommended |

Without a checkpoint, neural agents play with random (untrained) weights.

### Example Output

```
############################################################
  GAME START (seed=42)
  rule_based (P0) vs random (P1)
############################################################
  [rule_based (P0)] Draw from top
  [random (P1)] Targeted Attack -> Player 0
  [rule_based (P0)] Play SEE_THE_FUTURE
  [rule_based (P0)] Draw from top
  [rule_based (P0)] Draw from top
  [random (P1)] Play SWAP_TOP_AND_BOTTOM
  ...
  ** random (P1) has been ELIMINATED! **

  GAME OVER in 101 steps
  WINNER: rule_based (P0)

============================================================
  RESULTS: rule_based vs random (5 games)
============================================================
  rule_based: 4 wins (80.0%)
  random: 1 wins (20.0%)
  Draws: 0
  Avg game length: 95.2 steps
```

## Script 2: Human vs AI (`scripts/play_human.py`)

Play Exploding Kittens in your terminal against any AI agent.

### Basic Usage

```bash
# Play against rule-based (moderate difficulty)
python scripts/play_human.py --opponent rule_based

# Play against random (easy mode)
python scripts/play_human.py --opponent random

# Play against trained PPO
python scripts/play_human.py --opponent ppo --checkpoint checkpoints/ppo.pt

# Set specific seed for reproducible games
python scripts/play_human.py --opponent rule_based --seed 12345
```

### How It Works

The game shows you:
- Your hand (card types and counts)
- Number of cards in opponent's hand (but NOT which cards)
- Deck size and discard pile
- Known top cards (if you played See The Future)
- Your legal actions as a numbered menu

```
============================================================
  Turn 5 | Phase: PLAY_CARDS
  Deck: 42 cards remaining
  Discard pile: 3 cards
  Last discarded: [SKIP], [SHUFFLE], [ATTACK]
============================================================
  Opponent (rule_based): 9 cards in hand

  YOUR HAND (8 cards):
  ----------------------------------------
    1x [DEFUSE]
    2x [SKIP]
    1x [NOPE]
    1x [TACO CAT]
    1x [BEARD CAT]
    1x [SHUFFLE]
    1x [SEE THE FUTURE]
  ----------------------------------------

  Your legal actions:
  --------------------------------------------------
    [0] Draw a card from the top of the deck
    [1] Draw a card from the BOTTOM of the deck
    [2] Play SKIP (end turn without drawing)
    [3] Play SHUFFLE (shuffle the deck)
    [4] Play SEE THE FUTURE (peek top 3 cards)
  --------------------------------------------------
  Choose action [0-4]:
```

## Script 3: Round-Robin Tournament (`scripts/elo_tournament.py`)

Every entrant plays every other entrant, with seats swapped every game. Ratings
are fitted by maximum likelihood (Bradley-Terry, draws count as half a win) with
bootstrap 95% intervals. This is the script behind the paper's qualifiers,
super Elo and playoff.

### Basic Usage

```bash
# Entrants are LABEL:AGENT_TYPE[:CHECKPOINT]; repeat --entrant for each one
python scripts/elo_tournament.py --base-game-only --games 300 \
    --entrant random:random \
    --entrant rule_based:rule_based \
    --entrant ppo:ppo:checkpoints/ppo_ep250000.pt \
    --entrant champ:super_agent:checkpoints/super_agent_grpo_g870000.pt \
    --out results/my-tournament

# Faster on a GPU: play 50 games of each pair at once
python scripts/elo_tournament.py --base-game-only --games 500 \
    --batch-games 50 --device cuda --entrant ... --out results/my-tournament
```

Output in `--out`: `elo_table.md` (ratings with intervals), `win_matrix.md`
(every pair's result) and `results.jsonl` (one line per pair; `--resume`
skips pairs already there). `scripts/rerun/match_record.py` ranks the same
results by matches won instead of games won.

## Programmatic Inference

Use agents directly in your own code:

```python
from src.agents.ppo_agent import PPOAgent
from src.environment.action_space import NUM_ACTIONS
from src.environment.observation import OBS_DIM
from src.environment.exploding_kittens_env import ExplodingKittensEnv

# Load a trained agent
agent = PPOAgent(NUM_ACTIONS, OBS_DIM)
agent.load("checkpoints/ppo_ep50000.pt")

# Create environment
env = ExplodingKittensEnv(num_players=2)
env.reset(seed=42)

# Play one game
while not all(env.terminations.get(a, False) for a in env.agents):
    agent_name = env.agent_selection
    obs_dict = env.observe(agent_name)
    if obs_dict is None:
        break

    obs = obs_dict["observation"]
    mask = obs_dict["action_mask"]
    action = agent.select_action(obs, mask)
    env.step(action)

# Check winner
if env.state and env.state.winner is not None:
    print(f"Winner: Player {env.state.winner}")
```

### Head-to-Head Evaluation

```python
from src.utils.metrics import evaluate_agents

result = evaluate_agents(agent_a, agent_b, num_games=100, seed=42)
print(f"Agent A win rate: {result['a_win_rate']:.1%}")
print(f"Agent B win rate: {result['b_win_rate']:.1%}")
```

### Round-Robin Tournament

```python
from src.utils.metrics import round_robin_tournament, compute_elo

agents = {"ppo": ppo_agent, "dream": dream_agent, "random": random_agent}
results = round_robin_tournament(agents, num_games_per_pair=100)
elo_ratings = compute_elo(results)

for name, rating in sorted(elo_ratings.items(), key=lambda x: -x[1]):
    print(f"{name}: {rating:.0f}")
```

## Performance Notes

- **Inference speed**: ~0.5ms per action (CPU), dominated by TransformerBackbone forward pass
- **Game length**: Typical 2-player game is 50-300 steps
- **Memory**: Each agent uses ~5MB of parameters
- **Super-Agent**: ~15MB (5 expert heads + gating), ~0.8ms per action
- **No GPU needed** for inference (CPU is fast enough for single games)

## Code Reference

- `scripts/inference.py` -- AI vs AI games
- `scripts/play_human.py` -- Human vs AI interactive play
- `scripts/elo_tournament.py` -- Round-robin tournament + Bradley-Terry ratings
- `src/utils/metrics.py` -- evaluate_agents(), round_robin_tournament()
