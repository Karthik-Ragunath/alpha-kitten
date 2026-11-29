# System Architecture

## Overview

The system has three layers: **Environment** (game rules), **Agents** (decision-making), and **Training** (learning loops).

```
 Human/Script
      |
      v
+------------------+     +------------------+     +------------------+
|  Environment     |     |  Agent           |     |  Training        |
|                  |     |                  |     |                  |
| ExplodingKittens |<--->| select_action()  |<--->| SelfPlayManager  |
| Env (PettingZoo) |     | update()         |     | Trainer          |
|                  |     | save()/load()    |     | League           |
| GameEngine       |     |                  |     | PolicyDistiller  |
| (pure state      |     | TransformerBack  |     | EWC              |
|  machine)        |     | bone + PolicyHead|     |                  |
+------------------+     +------------------+     +------------------+
```

## Environment Layer

### Game Engine: Pure State Machine

The core design principle: **the game engine is a pure function**.

```python
new_state = GameEngine.step(old_state, action)
```

No side effects. No random number generator stored inside. The `GameState` is a self-contained dataclass that captures everything:

```
GameState
  |-- players: [PlayerState]     # hands, alive status, turns remaining
  |-- deck: Deck                 # draw pile (ordered list of cards)
  |-- discard: [CardType]        # discard pile
  |-- current_player: int        # whose turn it is
  |-- phase: GamePhase           # PLAY_CARDS, MUST_DRAW, DEFUSE_INSERT, ...
  |-- pending_action: PendingAction  # nope chains, favor resolution, etc.
  |-- known_top_cards: {player: [cards]}  # from See The Future
```

### The 7 Game Phases

```
  PLAY_CARDS -----> MUST_DRAW -----> (draw card)
       |                                  |
       |  (play a card)           +-------+-------+
       |                          |               |
       v                    Normal card     Exploding Kitten!
  NOPE_WINDOW                (next turn)         |
  (opponents                               +-----+-----+
   can nope)                                |           |
       |                              Has Defuse?   No Defuse
       v                                   |           |
  FAVOR_GIVE                          DEFUSE_INSERT  ELIMINATED
  (target gives                       (choose where   (check if
   a card)                             to put EK)     game over)
                                                          |
                                                     GAME_OVER
                                                     (1 player left)
```

### Action Space: 186 Discrete Actions

Every possible move is encoded as an integer 0-185:

| Range | Action | Count |
|-------|--------|-------|
| 0 | Draw from top | 1 |
| 1 | Draw from bottom | 1 |
| 2-11 | Play single card (Attack, Skip, Shuffle, etc.) | 10 |
| 12-16 | Targeted Attack (per target) | 5 |
| 17-21 | Favor (per target) | 5 |
| 22-51 | Cat pair combo (6 types x 5 targets) | 30 |
| 52-81 | Cat triple combo (6 types x 5 targets) | 30 |
| 82-105 | Requested card (for triple) | 24 |
| 106-129 | Five different combo | 24 |
| 130-159 | Defuse insert position | 30 |
| 160-183 | Favor give card | 24 |
| 184 | Play Nope | 1 |
| 185 | Pass (don't nope) | 1 |

**Legal action masking** ensures agents only choose valid moves. The mask is a 186-dim boolean vector where `True` = legal.

### Observation: 512-Dimensional Vector

What each agent sees (strict information hiding -- no opponent hand contents, no deck order):

```
Dims 0-23:     Own hand (count of each card type, normalized)
Dims 24-47:    Discard pile (count of each card type)
Dims 48-51:    Opponent alive flags (4 opponents max)
Dims 52-55:    Opponent hand sizes (normalized)
Dims 56-151:   Per-opponent card play history (24 dims x 4 opponents)
Dim 152:       Deck size (normalized)
Dims 153-159:  Phase one-hot (7 phases)
Dim 160:       Turns remaining for current player
Dim 161:       Turn direction
Dim 162:       Number of alive players
Dim 163:       Is current player flag
Dims 164-235:  Known top cards (from See The Future)
Dims 236-511:  Padding (zero)
```

## Agent Layer

### Shared Neural Architecture

All neural agents share the same backbone:

```
Input: 512-dim observation
           |
    Split into 8 segments of 64 dims
           |
    Project each to 256-dim
           |
    Add learnable positional embeddings
           |
    2-layer Transformer Encoder
    (4 heads, 256 d_model, GELU, LayerNorm-first)
           |
    Mean pool across 8 tokens
           |
Output: 256-dim feature vector
```

This feeds into agent-specific heads:

- **MaskedPolicyHead**: Linear(256, 186) -> mask illegal -> log_softmax
- **ValueHead**: Linear(256, 128) -> GELU -> Linear(128, 1)
- **QNetwork**: TransformerBackbone -> Linear(256, 256) -> GELU -> Linear(256, 186)

### Agent Interface

Every agent implements:

```python
class BaseAgent(ABC):
    def select_action(obs, action_mask) -> int    # Choose an action
    def update(**kwargs) -> dict[str, float]       # Learn from experience
    def save(path) -> None                         # Save checkpoint
    def load(path) -> None                         # Load checkpoint
```

## Training Layer

### Self-Play Pipeline

```
for each episode:
    1. Create environment (PettingZoo AEC)
    2. Assign learner to player 0, opponents to other slots
    3. Run game to completion:
       - Observe -> select_action -> step -> observe -> ...
    4. Collect trajectory: [(obs, action, mask, reward), ...]
    5. Feed trajectory to agent.update()
    6. Periodically evaluate against baselines
```

### Phase 2: League Training

Inspired by AlphaStar:

```
League Pool:
  [Random] [Rule-Based] [PPO] [GRPO] [DPO] [SAC] [DREAM]
      ^         ^          ^     ^      ^     ^      ^
      |         |          |     |      |     |      |
      +----+----+----+----++-----+------+-----+------+
           |
    PFSP Matchmaking: prioritize opponents
    the super-agent loses to most
           |
    Super-Agent trains via PPO on MoE architecture
           |
    EWC prevents forgetting old opponents
    Experience Replay mixes old + new data
```

## Data Flow Summary

```
Environment          Agent                    Training
-----------          -----                    --------
observe()  -------> obs (512-dim)
                     mask (186-dim)
                          |
                    TransformerBackbone
                          |
                     PolicyHead
                          |
                    select_action() -------> action (int)
           <------- action
step(action)
                                    -------> trajectory
                                             {obs, mask, action, reward}
                                                  |
                                             update()
                                             (PPO/GRPO/DPO/SAC/DREAM)
                                                  |
                                             gradient step
                                             on loss function
```
