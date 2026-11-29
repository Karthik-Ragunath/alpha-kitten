# GRPO Agent (Group Relative Policy Optimization)

GRPO is a policy-only reinforcement learning algorithm that eliminates the value network
entirely. Instead of estimating state values to compute advantages, GRPO collects a
**group** of trajectories and scores each one relative to the group. This simplifies the
architecture, removes a major source of training instability, and works especially well in
multi-agent card games like Exploding Kittens where outcomes are noisy and game-level
win/loss signals matter more than per-step value estimates.

---

## Intuition

Think of **grading on a curve**.

In a class of 16 students, the teacher does not need to know the "true difficulty" of the
exam (the value function) to assign grades. She simply collects all 16 scores and
normalizes:

- Score above the class mean --> positive grade adjustment (reinforce those study habits)
- Score below the class mean --> negative grade adjustment (change strategy next time)

GRPO does exactly this with trajectories. It plays 16 games, computes the total reward for
each, and normalizes within the group. Trajectories that performed better than the group
average have their actions reinforced; trajectories that performed worse have their actions
discouraged. No need to learn a separate "value function" to predict how good a state is --
the group comparison does the work.

---

## Architecture

GRPO uses **only** a policy network. There is no value head, no critic -- just a
transformer backbone feeding into a masked policy head.

```
                         GRPO Architecture
    ================================================================

    Observation (512 dims)
         |
         v
    +--------------------------------------------+
    | TransformerBackbone                        |
    |                                            |
    |  [seg_0] [seg_1] ... [seg_7]    (8x64)    |
    |     |       |           |                  |
    |     v       v           v                  |
    |  +-------------------------------+         |
    |  | Linear(64 -> 256) + PosEmbed  |         |
    |  +-------------------------------+         |
    |     |       |           |                  |
    |     v       v           v                  |
    |  +-------------------------------+         |
    |  | TransformerEncoder            |         |
    |  |   2 layers, 4 heads           |         |
    |  |   d_model=256, FFN=1024       |         |
    |  |   GELU activation             |         |
    |  |   Pre-norm, dropout=0.1       |         |
    |  +-------------------------------+         |
    |     |       |           |                  |
    |     v       v           v                  |
    |  +-------------------------------+         |
    |  | Mean Pool over 8 tokens       |         |
    |  +-------------------------------+         |
    |              |                             |
    |              v                             |
    |     LayerNorm(256)                         |
    +--------------------------------------------+
               |
               | 256-dim features
               v
    +--------------------------------------------+
    | MaskedPolicyHead                           |
    |                                            |
    |   Linear(256 -> 186)   (186 = num actions) |
    |         |                                  |
    |   Mask illegal actions to -inf             |
    |         |                                  |
    |   log_softmax                              |
    +--------------------------------------------+
               |
               v
       log P(action | obs)

    ================================================================
    NO value head.  NO critic.  Policy only.
    ================================================================

    Reference Policy (frozen copy):
    +--------------------------------------------+
    | ref_backbone + ref_policy_head             |
    | (identical architecture, frozen weights)   |
    | Updated every 10 training iterations       |
    +--------------------------------------------+
```

The 512-dimensional observation encodes the full game state of Exploding Kittens: hand
cards, deck information, discard pile, player status, and game phase. The transformer
treats the 8 segments as tokens, letting the model learn cross-segment relationships via
self-attention (e.g., the relationship between cards in hand and the current game phase).

---

## How It Learns

GRPO's training loop has five stages, executed every time the trajectory buffer accumulates
G = 16 episodes.

### Step 1: Collect a Group of Trajectories

Play G = 16 full episodes of Exploding Kittens. For each episode, record every
`(observation, action_mask, action, reward)` tuple for the agent's turns.

### Step 2: Compute Total Returns

For each trajectory *i* in the group, sum up all rewards the agent received:

```
R_i = sum of rewards across all of agent's steps in episode i
```

### Step 3: Compute Group-Relative Advantages

Normalize the returns within the group:

```
         R_i  -  mean(R_1, ..., R_G)
A_i  =  ----------------------------
          std(R_1, ..., R_G)  +  eps
```

where `eps = 1e-8` prevents division by zero. Every step in trajectory *i* gets the same
advantage `A_i`. This is the "grading on a curve" step: trajectories above the group mean
get positive advantages, below get negative.

### Step 4: Clipped Surrogate Loss

For each step `t` in the group's trajectories, compute the probability ratio between the
current policy and the policy that collected the data:

```
r_t = exp( log pi_current(a_t | s_t) - log pi_old(a_t | s_t) )
```

Then compute the clipped surrogate objective (same formulation as PPO):

```
L_clip = -min( r_t * A_i,  clip(r_t, 1-eps, 1+eps) * A_i )
```

where `eps = 0.2` is the clip range. The min and the clip together prevent the policy from
changing too drastically in a single update.

### Step 5: KL Penalty Against Reference Policy

To keep the policy from drifting too far from a stable baseline, GRPO adds a KL divergence
penalty against a frozen **reference policy**:

```
KL = sum_a  pi_current(a|s) * [ log pi_current(a|s) - log pi_ref(a|s) ]
```

The reference policy is a snapshot of the trained policy, updated every 10 training
iterations. The KL coefficient `beta` is adapted dynamically:

```
if KL > 1.5 * kl_target:    beta *= 2.0     (policy drifting too far, pull it back)
if KL < kl_target / 1.5:    beta *= 0.5     (policy is stable, relax the constraint)
beta is clamped to [1e-5, 1.0]
```

### Full Loss

```
L = L_clip  +  beta * KL  -  alpha * H(pi)
```

where `H(pi)` is the entropy bonus (coefficient `alpha = 0.01`) that encourages
exploration. The loss is optimized with Adam (`lr = 3e-4`) and gradients are clipped to a
max norm of 0.5.

---

## Loss Function Intuition

The total loss `L = L_clip + beta * KL - alpha * H(pi)` balances three competing goals.
Think of it as a team of three advisors, each giving the agent feedback after a batch of
games.

### Advisor 1: Policy Loss (Clipped Surrogate) — *"Which moves to play more or less?"*

```python
ratio = exp( log pi_new(a|s) - log pi_old(a|s) )
surr1 = ratio * advantage
surr2 = clip(ratio, 0.8, 1.2) * advantage
L_clip = -mean( min(surr1, surr2) )
```

This is the engine of learning. It answers: **"Based on how my 16 games went, should I
play this action more or less often?"**

- `ratio` measures how much the policy has changed for a specific action since the data
  was collected. A ratio of 1.0 means "no change." A ratio of 1.5 means "I'm now 50%
  more likely to play this move."

- `advantage` comes from group-relative normalization (Step 3 above). Positive = this
  game went better than average. Negative = worse than average.

- **If advantage is positive** (winning trajectory): the loss rewards increasing the
  ratio — "play these moves more." But the clip at 1.2 caps the incentive, preventing the
  agent from becoming overconfident from a single lucky game.

- **If advantage is negative** (losing trajectory): the loss rewards decreasing the
  ratio — "play these moves less." But the clip at 0.8 prevents the agent from completely
  abandoning a strategy after a single bad game.

**Exploding Kittens example:**

The agent plays a group of 16 games. In game #5, it played a **Nope card** to block an
opponent's Defuse, and the opponent later drew an Exploding Kitten and lost. Game #5 had
a return of +3.0 (well above the group mean of 0.25), giving an advantage of +1.43.

During the update, the policy loss sees that "Nope to block Defuse" in that game state
has a positive advantage. It nudges the probability of that action *upward* — but at most
by a factor of 1.2. Even if the ratio wants to jump to 2.0 (doubling the probability),
the clip constrains it.

In contrast, in game #12, the agent played **Skip** when it could have played **See The
Future** to check the deck. Game #12 had a return of -2.0 (below the mean), giving an
advantage of -1.17. The policy loss pushes the probability of "Skip in that state"
*downward* — but at most by a factor of 0.8. The agent doesn't panic and completely stop
playing Skip; it just becomes a bit more cautious about it.

### Advisor 2: KL Penalty — *"Don't forget what you already know!"*

```python
KL = sum_a pi_current(a|s) * [ log pi_current(a|s) - log pi_ref(a|s) ]
L_KL = beta * KL
```

The KL penalty prevents the policy from drifting too far from a **reference policy** — a
frozen snapshot of the agent from a few updates ago.

**Why is this needed?** Unlike PPO, which has a value function as an anchor, GRPO's
learning signal comes entirely from comparing 16 games at a time. A single batch of 16
unusually lucky (or unlucky) games could send the policy flying in the wrong direction.
The reference policy acts as a safety rope.

**Exploding Kittens example:**

Suppose the agent has learned over 1000 games that playing **Defuse** immediately (to
save it for later) is usually bad — it's better to hold Defuse as insurance. The
reference policy reflects this: `pi_ref(play Defuse immediately | ...) ≈ 0.05`.

Now the agent plays 16 games where, by sheer luck, the 3 games where it played Defuse
immediately all had favorable deck arrangements and won. The group-relative advantage
for "play Defuse immediately" is positive. The policy loss wants to increase this action's
probability.

Without the KL penalty, the probability might jump from 0.05 to 0.30 in a single update
— erasing hundreds of games of learning. With the KL penalty, the divergence from the
reference policy (which says 0.05) adds a cost:

```
KL contribution ≈ 0.30 * log(0.30 / 0.05) = 0.30 * 1.79 = 0.54
```

This penalty pushes back, keeping the update moderate. The probability might only increase
to 0.08 instead of 0.30.

### Adaptive Beta: The Thermostat

The KL coefficient `beta` isn't fixed — it adjusts itself like a thermostat:

```python
if KL > 1.5 * kl_target:   beta *= 2.0    # Drifting too far — tighten!
if KL < kl_target / 1.5:   beta *= 0.5    # Very stable — relax!
beta = clamp(beta, 1e-5, 1.0)
```

| Situation | KL vs Target | Beta Change | Analogy |
|-----------|-------------|-------------|---------|
| KL = 0.025, target = 0.01 | KL > 1.5× target | beta doubles | Thermostat detects overheating, cranks up the AC |
| KL = 0.005, target = 0.01 | KL < target/1.5 | beta halves | Room is cool, AC backs off to save energy |
| KL = 0.012, target = 0.01 | In range | No change | Temperature is comfortable |

This means early in training (when the policy is changing fast), beta ramps up to keep
things stable. Late in training (when the policy has mostly converged), beta relaxes to
allow fine-tuning.

### Advisor 3: Entropy Bonus — *"Keep your options open!"*

```python
H = -mean( sum_a pi(a|s) * log pi(a|s) )
L_entropy = -alpha * H     (alpha = 0.01)
```

Entropy measures how "spread out" the action distribution is:

- **High entropy** = the agent considers many moves (exploring)
- **Low entropy** = the agent almost always plays the same move (exploiting)

The negative sign (`-alpha * H`) in the loss means we **maximize** entropy — we reward
the agent for keeping its options open.

**Why this matters in Exploding Kittens:**

In Exploding Kittens, **unpredictability is a strategic advantage**. If your opponents can
predict that you always play Nope when they try to Steal, they'll bait your Nope out with
a cheap action first, then Steal for real on the next turn.

Without the entropy bonus, the agent might converge to: "Always play Nope when opponent
plays Steal" with 99% probability. The entropy bonus keeps this at, say, 70% Nope / 15%
Skip / 15% do-nothing — making the agent harder to exploit.

**Numerical intuition:**

- A uniform policy over 3 legal actions: `H = -3 × (0.33 × log(0.33)) = 1.10`
- A near-deterministic policy: `H = -(0.98 × log(0.98) + 0.01 × log(0.01) + 0.01 × log(0.01)) = 0.11`

The entropy bonus adds `0.01 × 1.10 = 0.011` of reward for the exploratory policy vs
`0.01 × 0.11 = 0.001` for the deterministic one. Small but persistent, and it compounds
over thousands of updates.

### Putting the Three Together

| Component | Sign in Loss | Purpose | Card Game Analogy |
|-----------|-------------|---------|-------------------|
| `L_clip` (policy) | + | Learn from wins and losses | "Replay your 16 games and adjust your playbook" |
| `beta * KL` (reference) | + | Don't change too fast | "Remember what worked in previous sessions" |
| `alpha * H` (entropy) | − | Keep exploring | "Don't become a one-trick pony your opponents can read" |

The total loss is:

```
L = L_clip + beta * KL - alpha * H
```

Minimizing this simultaneously:
1. **Increases probability of actions from winning games** and **decreases probability of actions from losing games** (policy loss)
2. **Penalizes large deviations** from the reference policy (KL penalty)
3. **Rewards maintaining variety** in action selection (entropy bonus)

---

## Simple Example

Suppose G = 4 (smaller group for illustration). The agent plays 4 games of Exploding
Kittens:

| Trajectory | Outcome       | Total Return (R_i) |
|:----------:|:-------------:|:-------------------:|
| T_1        | Won           | +3.0                |
| T_2        | Lost (early)  | -2.0                |
| T_3        | Won           | +1.0                |
| T_4        | Lost (late)   | -1.0                |

**Compute group statistics:**

```
mean(R) = (+3.0 + (-2.0) + 1.0 + (-1.0)) / 4 = 0.25
std(R)  = sqrt( (2.75^2 + 2.25^2 + 0.75^2 + 1.25^2) / 4 )
        = sqrt( (7.5625 + 5.0625 + 0.5625 + 1.5625) / 4 )
        = sqrt( 14.75 / 4 )
        = sqrt(3.6875)
        ~ 1.92
```

**Group-relative advantages:**

```
A_1 = (3.0  - 0.25) / 1.92 = +1.43    (best game  --> strongly reinforce)
A_2 = (-2.0 - 0.25) / 1.92 = -1.17    (worst game --> strongly discourage)
A_3 = (1.0  - 0.25) / 1.92 = +0.39    (above avg  --> mildly reinforce)
A_4 = (-1.0 - 0.25) / 1.92 = -0.65    (below avg  --> mildly discourage)
```

Every action taken during T_1 gets advantage `+1.43`. Every action during T_2 gets `-1.17`.
The clipped surrogate loss then increases the probability of actions from T_1 and T_3 while
decreasing the probability of actions from T_2 and T_4, proportionally to how far each
trajectory was from the group mean.

Key observations:
- Even though T_3 won, it gets a smaller positive advantage than T_1 because it won with
  a lower margin.
- Even though T_4 lost, it gets a milder penalty than T_2 because it survived longer and
  accumulated less negative reward.
- If all 4 trajectories had the same return, all advantages would be 0 and no learning
  would happen -- the agent only learns from **relative** differences.

### Completing the Example: Loss Computation

Let us now trace the full loss computation for one specific action from this group. Focus
on a single step from **T_1** (the best game, advantage = +1.43):

| Field | Value |
|-------|-------|
| State | Mid-game: 3 cards in hand, 2 opponents alive |
| Action taken | 73 (play "See The Future") |
| Legal actions | {0, 42, 73, 101} (4 legal moves) |

**Step A: Compute old log-probabilities (before update)**

The current policy evaluates the stored observation. Since this is the first pass (before
the gradient step), old and new coincide:

```
old log pi(a=73|s) = -1.20    (i.e., old probability ≈ 0.30)
```

**Step B: Forward pass with gradient tracking**

Now the same observation goes through the network again, this time *with gradients*:

```
new log pi(a=73|s) = -1.05    (probability increased to ≈ 0.35)
```

(In the first update these would be identical; the difference appears in subsequent
epochs when the network has already been updated.)

**Step C: Policy loss for this step**

```
ratio       = exp(-1.05 - (-1.20)) = exp(0.15) = 1.162

surrogate_1 = 1.162 * (+1.43)      = 1.662
surrogate_2 = clip(1.162, 0.8, 1.2) * (+1.43)
            = 1.162 * 1.43         = 1.662    (ratio is within [0.8, 1.2], no clipping)

policy_loss_step = -min(1.662, 1.662) = -1.662
```

The negative loss for this step means: "increase the probability of See The Future in
this state." The gradient will nudge the policy toward playing it more often.

**Step D: Now look at a step from T_2 (worst game, advantage = -1.17)**

Suppose in T_2, the agent played **Skip** (action 42) when it could have played See The
Future to check if an Exploding Kitten was on top:

```
old log pi(a=42|s) = -0.85     (old prob ≈ 0.43)
new log pi(a=42|s) = -0.90     (new prob ≈ 0.41, slightly decreased)

ratio       = exp(-0.90 - (-0.85)) = exp(-0.05) = 0.951

surrogate_1 = 0.951 * (-1.17)      = -1.113
surrogate_2 = clip(0.951, 0.8, 1.2) * (-1.17)
            = 0.951 * (-1.17)      = -1.113   (ratio in range, no clipping)

policy_loss_step = -min(-1.113, -1.113) = +1.113
```

The positive loss for this step means: "decrease the probability of Skip in this state."
The gradient will nudge the policy away from this action.

**Step E: KL penalty (averaged over all steps)**

Suppose the reference policy (from 10 updates ago) has these probabilities for the state
from Step C:

```
pi_current = [0.20, 0.35, 0.30, 0.15]    (over 4 legal actions)
pi_ref     = [0.25, 0.25, 0.25, 0.25]    (reference was more uniform)

KL = 0.20 * log(0.20/0.25) + 0.35 * log(0.35/0.25)
   + 0.30 * log(0.30/0.25) + 0.15 * log(0.15/0.25)
   = 0.20 * (-0.223) + 0.35 * 0.336 + 0.30 * 0.182 + 0.15 * (-0.511)
   = -0.045 + 0.118 + 0.055 - 0.077
   = 0.051

KL loss = beta * KL = 0.01 * 0.051 = 0.00051
```

The KL penalty is small here (policy hasn't drifted much). If the current policy had
moved dramatically — say `[0.05, 0.80, 0.10, 0.05]` — the KL would be much larger
(≈0.68), and `beta` would double on the next iteration because `0.68 > 1.5 × 0.01`.

**Step F: Entropy bonus**

```
H = -(0.20*log(0.20) + 0.35*log(0.35) + 0.30*log(0.30) + 0.15*log(0.15))
  = -(0.20*(-1.609) + 0.35*(-1.050) + 0.30*(-1.204) + 0.15*(-1.897))
  = -(  -0.322      -0.367          -0.361          -0.285         )
  = 1.335

entropy_bonus = -0.01 * 1.335 = -0.01335
```

**Step G: Total loss (averaged over all steps in all 4 trajectories)**

Assume the mean policy loss across all steps is -0.42, mean KL is 0.051, mean entropy is
1.30:

```
L_total = -0.42  +  0.01 * 0.051  -  0.01 * 1.30
        = -0.42  +  0.00051       -  0.013
        = -0.432
```

The optimizer takes one gradient step on this scalar. The network weights shift slightly
to make winning-game actions (like See The Future from T_1) more likely and losing-game
actions (like Skip from T_2) less likely.

### What Happens After This Update?

1. The trajectory buffer discards these 4 games.
2. The update counter increments. If it hits a multiple of 10, the **reference policy**
   is refreshed — the frozen copy is overwritten with the current (now updated) policy
   weights.
3. If the KL divergence was too high (> 0.015 with target 0.01), `beta` doubles for the
   next update, making the "safety rope" tighter.
4. The agent resumes playing and collecting the next group of 16 (or 4 in this example)
   trajectories.

---

## GRPO vs PPO: Credit Assignment Comparison

A concrete example shows the trade-off between GRPO's simplicity and PPO's granularity:

**Scenario:** The agent plays a 5-step game and loses.

| Step | Action | Reward | Was it a good move? |
|------|--------|--------|---------------------|
| 0 | See The Future | 0.0 | ✅ Smart — checked the deck |
| 1 | Skip | 0.0 | ✅ Smart — avoided an EK on top |
| 2 | Play Nope (wasted) | 0.0 | ❌ Bad — Noped an irrelevant Favor |
| 3 | Draw | 0.0 | ⚠️ Forced (only legal action) |
| 4 | Draw (EK! 💥) | -1.0 | ⚠️ Forced (only legal action) |

**PPO (per-step advantages via GAE):**

PPO's value function and GAE produce *different* advantages for each step:

```
A_0 = -0.8    (smart move, but tainted by future loss)
A_1 = -1.0    (still tainted, but less blame than later steps)
A_2 = -1.4    (bad move + close to the loss — gets heavy blame)
A_3 = -1.5    (forced action, heavily penalized — slight unfairness)
A_4 = -1.5    (directly caused the loss)
```

PPO correctly assigns *more* blame to step 2 (the wasteful Nope) than to steps 0 and 1.
It is somewhat unfair to step 3 (forced), but the value function will eventually learn
that this state is near-terminal and adjust.

**GRPO (group-relative, whole-trajectory):**

GRPO assigns the *same* advantage to every step in this game:

```
Suppose group mean = -0.3, group std = 0.8
A = (-1.0 - (-0.3)) / 0.8 = -0.875

A_0 = A_1 = A_2 = A_3 = A_4 = -0.875
```

Every step — including the smart See The Future at step 0 — gets the same negative
advantage. The good moves are penalized along with the bad ones.

**So why does GRPO still work?**

Over many groups, the signal averages out:
- See The Future appears in *winning* games too. Those times it gets positive advantages.
- The wasteful Nope appears mostly in *losing* games. It consistently gets negative
  advantages.
- After enough groups, the average advantage for "See The Future in similar states" trends
  positive, while "Nope an irrelevant Favor" trends negative.

GRPO trades **per-step precision** for **architectural simplicity**. No value function
to train, no estimation error, no extra hyperparameters — at the cost of needing more
data for the signal to emerge.

| | PPO | GRPO |
|---|---|---|
| Credit assignment | Per-step (GAE) | Per-trajectory (group-relative) |
| Smart move in losing game | Partially credited | Penalized (temporarily) |
| Needs value function? | Yes (adds bias + complexity) | No |
| Data efficiency | Higher (learns from each step) | Lower (needs many trajectories) |
| Stability | Clipping only | Clipping + KL penalty + reference policy |
| Best for | Long games with sparse rewards | Episodic games where outcome matters most |

---

## Why No Value Network?

Traditional policy gradient methods (like PPO) train a value function `V(s)` to estimate
the expected return from each state. The advantage of an action is then:

```
A_t = R_t - V(s_t)     (simplified; PPO uses GAE)
```

This works well, but the value function introduces several problems:

1. **Extra parameters to train.** The value head adds a `Linear(256, 128) -> GELU ->
   Linear(128, 1)` network. More parameters means more compute and more things that can
   go wrong.

2. **Value estimation error.** If `V(s)` is inaccurate (common early in training or in
   stochastic environments), the advantages are noisy and can point the policy in the wrong
   direction.

3. **High variance in card games.** Exploding Kittens has hidden information, random draws,
   and opponent strategies that change over time. Per-step value estimates are extremely
   noisy in this setting. A state that looks identical can lead to a win or a loss depending
   on what cards are hidden in the deck.

GRPO sidesteps all of this by comparing **complete trajectories** against each other. The
insight is simple but powerful:

> You do not need to know how good a state is. You only need to know whether the trajectory
> that passed through that state ended up better or worse than other trajectories.

This is a coarser signal (every step in a trajectory gets the same advantage), but it is
**unbiased** and requires no function approximation. In practice, the group-relative signal
is sufficient for the agent to learn effective play, especially in episodic games where the
final outcome is what matters.

**Concrete Exploding Kittens example of value estimation failure:**

Consider a state where: the agent has 2 cards (Defuse + Skip), there are 3 cards left in
the deck, and 1 of them is an Exploding Kitten. The "true" V(s) depends on the *position*
of the EK in the deck, which is hidden information. If EK is on top, V(s) ≈ 0.0 (the Skip
can save you). If EK is at the bottom, V(s) ≈ 0.7 (two safe draws ahead). A value
function sees the *same* observation in both cases and must predict one number — let us say
it predicts V(s) = 0.35.

Now if the agent draws and survives (EK was at the bottom), the TD error is:
`delta = 0 + 0.99 * 0.7 - 0.35 = +0.34`. Advantage is positive — "drawing was a good
move!" But the agent had no way of knowing the EK was at the bottom; it was pure luck.
The value function just gave a bad baseline.

GRPO avoids this entirely. It does not care about V(s). It simply asks: "In the 16 games I
just played, did the games where I drew in this kind of state end up winning or losing more
than average?" Over enough groups, the lucky and unlucky draws cancel out, and the agent
learns the true expected value of drawing without ever estimating V(s).

The trade-off: GRPO requires more samples (you need G trajectories per update) and provides
a less granular learning signal. But it is simpler, more stable, and eliminates an entire
class of training bugs.

---

## Inference

At inference time, action selection is straightforward:

1. Encode the 512-dim observation through the `TransformerBackbone` to get a 256-dim
   feature vector.
2. Pass features and the action mask to `MaskedPolicyHead`, which produces log-probabilities
   over 186 actions (illegal actions are masked to `-inf`).
3. Convert log-probabilities to probabilities, clamp to avoid numerical issues, and
   renormalize.
4. Sample an action from the resulting `Categorical` distribution.
5. If no legal actions exist (empty action mask), fall back to action 0 (draw card).

All inference is done under `torch.no_grad()` -- no gradients are computed.

```python
obs_t    = torch.FloatTensor(obs).unsqueeze(0)       # (1, 512)
mask_t   = torch.FloatTensor(action_mask).unsqueeze(0) # (1, 186)
features = backbone(obs_t)                             # (1, 256)
log_probs = policy_head(features, mask_t)              # (1, 186)
probs    = log_probs.exp().clamp(min=1e-8)
probs    = probs / probs.sum(dim=-1, keepdim=True)
action   = Categorical(probs).sample()                # scalar
```

---

## Hyperparameters

| Parameter              | Value    | Description                                                    |
|:-----------------------|:---------|:---------------------------------------------------------------|
| `lr`                   | `3e-4`   | Adam learning rate                                             |
| `gamma`                | `0.99`   | Discount factor (used in base agent interface; GRPO uses total return directly) |
| `clip_eps`             | `0.2`    | PPO-style clipping range for the surrogate objective           |
| `group_size`           | `16`     | Number of trajectories per group (G)                           |
| `kl_coeff`             | `0.01`   | Initial KL penalty coefficient (beta)                          |
| `kl_target`            | `0.01`   | Target KL divergence for adaptive adjustment                   |
| `ref_update_interval`  | `10`     | Update the reference policy every N training iterations        |
| `entropy_coeff`        | `0.01`   | Entropy bonus coefficient (alpha) for exploration              |
| `d_model`              | `256`    | Transformer hidden dimension                                   |
| `batch_size`           | `64`     | Batch size (available for mini-batching; current impl uses full group) |
| `obs_dim`              | `512`    | Observation vector dimension                                   |
| `num_actions`          | `186`    | Size of the discrete action space                              |
| `nhead`                | `4`      | Number of self-attention heads                                 |
| `num_layers`           | `2`      | Number of transformer encoder layers                           |
| `dropout`              | `0.1`    | Dropout rate in transformer layers                             |
| `grad_clip`            | `0.5`    | Maximum gradient norm                                          |

---

## Strengths and Weaknesses

### Strengths

- **Simpler architecture.** No value head means fewer parameters, fewer loss terms to
  balance, and fewer hyperparameters to tune.
- **No value estimation error.** Advantages come directly from observed returns, not from
  a learned approximation. This removes a major source of bias in stochastic environments.
- **Stable training.** The combination of clipped surrogate loss, KL penalty against a
  reference policy, and adaptive KL coefficient provides multiple layers of stability.
- **Natural fit for episodic games.** In Exploding Kittens, the final outcome (win/loss)
  is what matters. Comparing complete trajectories aligns the training signal with the
  actual objective.
- **Robust to noisy rewards.** Group normalization is inherently robust to reward scale and
  shift. Even if reward magnitudes change during training, the relative ordering within a
  group is what drives learning.

### Weaknesses

- **Sample inefficiency.** Requires G = 16 full trajectories before each update. In
  contrast, PPO can update from a single trajectory using per-step advantages.
- **Coarse credit assignment.** Every step in a trajectory gets the same advantage. A
  brilliant move in an otherwise losing game still gets a negative advantage. A blunder in a
  winning game still gets reinforced. Over many updates the signal averages out, but
  convergence is slower.
- **Group size sensitivity.** Too small a group (G < 8) yields high-variance advantage
  estimates. Too large a group (G > 64) slows down the update frequency. The choice of
  G = 16 is a compromise.
- **No per-step learning signal.** Cannot learn from individual transitions the way TD-based
  methods (like SAC) can. The agent must finish entire episodes before any learning happens.
- **Reference policy overhead.** Maintaining a frozen copy of the full network doubles the
  memory footprint (though the reference is not part of the computation graph, so no extra
  gradient memory).

---

## Code Reference

The GRPO implementation lives in:

| File | Description |
|:-----|:------------|
| `src/agents/grpo_agent.py` | Main `GRPOAgent` class -- training loop, action selection, KL adaptation |
| `src/agents/networks.py` | `TransformerBackbone` and `MaskedPolicyHead` shared network components |
| `src/agents/base_agent.py` | `BaseAgent` abstract class that `GRPOAgent` inherits from |

Key methods in `GRPOAgent`:

- **`__init__`** -- Builds backbone, policy head, reference policy (frozen deep copy), and
  Adam optimizer. Initializes trajectory buffer and update counter.
- **`select_action(obs, action_mask) -> int`** -- Forward pass through backbone and policy
  head, samples from the resulting distribution. No gradients.
- **`update(episode_data=...) -> dict`** -- Appends episode to buffer. When buffer reaches
  `group_size`, computes group-relative advantages, runs one step of clipped surrogate +
  KL + entropy optimization, adapts KL coefficient, and optionally refreshes the reference
  policy. Returns training metrics.
- **`save(path)` / `load(path)`** -- Checkpoint backbone, policy head, and optimizer state.
