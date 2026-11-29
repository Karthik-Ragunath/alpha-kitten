# PPO Agent (Proximal Policy Optimization)

A transformer-based PPO agent designed for multi-agent self-play in Exploding Kittens.
PPO learns a stochastic policy and a value function simultaneously through a shared
neural network backbone, using clipped surrogate objectives to keep policy updates
stable.

---

## Intuition

Imagine you are learning to cook a new dish. After each attempt, you taste the result
and adjust the recipe. But you have learned from experience that drastic changes --
like doubling the salt or halving the cooking time -- usually make things worse. So
you adopt a rule: **never change any single ingredient by more than 20% at a time**.

PPO works the same way. The agent plays games, observes which moves led to wins or
losses, and then nudges its strategy in the direction of better moves. The "clipping"
mechanism is the 20% rule: it mathematically prevents the policy from changing too
much in a single update. This avoids the catastrophic collapses that plague simpler
policy-gradient methods, where one bad update can destroy thousands of games worth of
learning.

The result is a learning algorithm that is both **sample-efficient** (it squeezes
multiple learning passes out of each batch of games) and **stable** (it rarely
forgets what it has already learned).

---

## Architecture

The agent uses an **ActorCriticNetwork** with a shared transformer backbone that
feeds into two separate heads: one for the policy (which actions to take) and one
for the value function (how good is the current state).

```
                         Observation (512-dim vector)
                                    |
                     +--------------+--------------+
                     |    Split into 8 segments    |
                     |   seg_0(64) ... seg_7(64)   |
                     +--------------+--------------+
                                    |
                     +--------------+--------------+
                     |  Linear projection (64->256) |
                     |  + Learnable positional emb  |
                     +--------------+--------------+
                                    |
                           8 tokens x 256-dim
                                    |
                     +--------------+--------------+
                     |   TransformerEncoder x 2     |
                     |   - 4 attention heads        |
                     |   - LayerNorm-first (Pre-LN) |
                     |   - GELU activation          |
                     |   - FFN dim = 1024 (4x)      |
                     |   - Dropout = 0.1            |
                     +--------------+--------------+
                                    |
                           8 tokens x 256-dim
                                    |
                     +--------------+--------------+
                     |   Mean pooling over tokens   |
                     |        + LayerNorm           |
                     +--------------+--------------+
                                    |
                              256-dim feature
                                    |
                    +---------------+---------------+
                    |                               |
         +----------+----------+         +----------+----------+
         |  MaskedPolicyHead   |         |      ValueHead      |
         |  Linear(256 -> 186) |         |  Linear(256 -> 128) |
         |  Mask illegal -> -inf|        |       GELU          |
         |  log_softmax        |         |  Linear(128 -> 1)   |
         +----------+----------+         +----------+----------+
                    |                               |
          log P(a|s) over 186           V(s): scalar value
           legal actions                  estimate
```

**Why a transformer?** The 512-dimensional observation encodes several semantically
distinct groups of information (hand cards, discard pile, opponent models, game
phase, etc.). By splitting the observation into 8 segments and processing them with
self-attention, the network can learn cross-segment relationships -- for example,
correlating the cards in hand with the current game phase -- more effectively than a
flat MLP could.

**Why action masking?** Exploding Kittens has 186 possible actions, but only a
handful are legal at any given moment. The `MaskedPolicyHead` sets the logits of all
illegal actions to negative infinity before the softmax, which guarantees the agent
never selects an illegal move. This is both safer and more sample-efficient than
letting the agent learn legality from negative rewards.

---

## How It Learns

PPO training proceeds in a collect-then-update loop. Here is the step-by-step
algorithm:

### Step 1: Collect Self-Play Trajectories

The agent plays complete games (self-play), storing each step as a tuple:

```
(observation, action, action_mask, reward, value_estimate, log_prob, done)
```

These are accumulated in a `RolloutBuffer` (capacity 4096 steps). The value estimate
`V(s)` and log probability `log pi(a|s)` come from the current network at the time
the action was taken.

### Step 2: Compute GAE Advantages

Once enough data is collected (at least 64 steps), we compute advantages using
**Generalized Advantage Estimation** (GAE). For each timestep `t`, working
**backwards** from the end of the trajectory:

```
delta_t     = r_t + gamma * V(s_{t+1}) - V(s_t)
A_t (GAE)   = delta_t + (gamma * lambda) * A_{t+1}
Return_t    = A_t + V(s_t)
```

where:
- `delta_t` is the one-step **TD error**: how much better the actual reward plus
  estimated future value was compared to what we predicted.
- `gamma = 0.99` controls how much we care about future rewards (high gamma = long
  horizon).
- `lambda = 0.95` interpolates between high-bias/low-variance (lambda=0) and
  low-bias/high-variance (lambda=1) advantage estimates.

If the step is terminal (`done=True`), both `V(s_{t+1})` and the carried-over
advantage are reset to zero.

After computing all advantages, they are **normalized** to zero mean and unit
standard deviation across the batch, which stabilizes training.

#### Intuition: Why GAE Works

Think of it like reviewing a chess game after you lose:

1. **TD Error (`delta_t`) — "Was this single move good?"**
   After every move you ask: *"Did things get better or worse than I expected?"*
   If you thought your position was worth 0.6 but after your move the reward was 0
   and the new position is only worth 0.5 (discounted), then `delta = 0 + 0.99*0.5
   - 0.6 = -0.105`. That negative value means: "this move was slightly worse than
   expected."

2. **Pure TD, `lambda=0` — "Judge each move only by the next position."**
   You only look one step ahead. This is *stable* (low variance) because each
   estimate depends on just one reward and one value prediction, but it is *biased*
   because your value function `V(s)` is an imperfect approximation — any error in
   `V` leaks directly into every advantage.

3. **Monte Carlo, `lambda=1` — "Judge each move by the final game outcome."**
   You wait until the game ends and assign the full return to every step. This is
   *unbiased* (you use real rewards, not estimates), but it has *high variance*
   because one lucky draw can make a terrible move look brilliant.

4. **GAE with `lambda=0.95` — "Blend both, favouring the long view."**
   GAE smoothly interpolates. With `lambda=0.95`, the weight on a reward that is
   `k` steps in the future decays as `(gamma * lambda)^k = 0.9405^k`. So a reward
   5 steps ahead still gets 73% weight, while a reward 20 steps ahead gets only 29%.
   You get most of the accuracy of Monte Carlo without its wild swings.

5. **Why backwards?** Each step's advantage `A_t` depends on the *next* step's
   advantage `A_{t+1}`. By starting at the end of the trajectory and working
   backwards, every value we need is already computed when we need it — exactly like
   filling in a dynamic-programming table from right to left.

6. **Why normalize?** Raw advantages can vary wildly in scale (a +10 reward game
   versus a -1 reward game). Normalizing to zero mean and unit standard deviation is
   like grading on a curve: instead of absolute "good" or "bad", each action is
   ranked relative to the batch average, giving the optimizer consistently sized
   gradients.

#### GAE Walkthrough: A 3-Step Trajectory

Suppose an agent plays a short 3-step game and loses (draws an Exploding Kitten).
The value network has already produced predictions `V(s)` during data collection.

| Step `t` | Action          | Reward `r_t` | `V(s_t)` | Done?  |
|----------|-----------------|--------------|-----------|--------|
| 0        | Play Skip       | 0.0          | 0.4       | No     |
| 1        | Play Shuffle    | 0.0          | 0.6       | No     |
| 2        | Draw (EK! 💥)  | −1.0         | 0.5       | **Yes**|

Using `gamma = 0.99` and `lambda = 0.95`, we walk **backwards** from `t = 2`:

**Step t = 2** *(terminal — done = True)*

Since the game ends here, there is no next state:
`V(s_3) = 0` and there is no `A_3` to carry over.

```
delta_2 = r_2 + gamma * V(s_3) - V(s_2)
        = -1.0 + 0.99 * 0.0  - 0.5
        = -1.5          ← "things went 1.5 worse than expected"

A_2     = delta_2 + (gamma * lambda) * 0
        = -1.5

Return_2 = A_2 + V(s_2) = -1.5 + 0.5 = -1.0
```

The advantage is very negative — drawing the Exploding Kitten was a disaster
compared to what the value network predicted.

**Step t = 1** *(non-terminal)*

The next state's value and advantage are both available now:

```
delta_1 = r_1 + gamma * V(s_2) - V(s_1)
        = 0.0 + 0.99 * 0.5 - 0.6
        = -0.105        ← "slightly worse than expected"

A_1     = delta_1 + (gamma * lambda) * A_2
        = -0.105 + 0.9405 * (-1.5)
        = -0.105 - 1.411
        = -1.516         ← the catastrophe at t=2 ripples back

Return_1 = A_1 + V(s_1) = -1.516 + 0.6 = -0.916
```

Notice how `A_1` is even more negative than `delta_1` alone would suggest. That is
the `(gamma * lambda) * A_2` carry-over term propagating the bad outcome backwards.
The Shuffle at `t=1` was only *slightly* bad on its own (`delta = -0.105`), but it
is held partly responsible for leading into the fatal draw at `t=2`.

**Step t = 0** *(non-terminal)*

```
delta_0 = r_0 + gamma * V(s_1) - V(s_0)
        = 0.0 + 0.99 * 0.6 - 0.4
        = +0.194         ← "this move actually improved the position"

A_0     = delta_0 + (gamma * lambda) * A_1
        = 0.194 + 0.9405 * (-1.516)
        = 0.194 - 1.426
        = -1.232

Return_0 = A_0 + V(s_0) = -1.232 + 0.4 = -0.832
```

Even though the Skip at `t=0` was locally a *good* move (`delta_0 = +0.194`), the
cascade of negative advantages from the future makes `A_0` negative overall. GAE
recognizes that one good move does not redeem a losing trajectory, but it still
gives partial credit: `A_0 = -1.232` is less negative than `A_1 = -1.516` or
`A_2 = -1.5`.

**Summary Table**

| Step | `delta_t` | `A_t` (GAE) | `Return_t` | Interpretation                          |
|------|-----------|-------------|------------|-----------------------------------------|
| 0    | +0.194    | −1.232      | −0.832     | Locally good, tainted by future loss    |
| 1    | −0.105    | −1.516      | −0.916     | Slightly bad + heavy blame from t=2     |
| 2    | −1.500    | −1.500      | −1.000     | Directly caused the loss                |

**What happens next:** these advantages are normalized to zero mean and unit
standard deviation across the full batch (which would contain many more trajectories
than just this one). Suppose the batch mean advantage is −0.5 and the std is 0.8:

```
A_0_norm = (-1.232 - (-0.5)) / 0.8 = -0.915
A_1_norm = (-1.516 - (-0.5)) / 0.8 = -1.270
A_2_norm = (-1.500 - (-0.5)) / 0.8 = -1.250
```

These normalized values are what the PPO policy loss actually uses. Negative
normalized advantages reduce the probability of the corresponding actions; positive
ones increase it. In this trajectory, all three actions will become less likely —
but the Shuffle at `t=1` and the fatal Draw at `t=2` will be penalized the most.

**The role of `lambda`:** if we had used `lambda = 0` (pure TD), the advantages
would have been exactly the `delta_t` column — the Skip at `t=0` would have been
*rewarded* (`delta = +0.194`) even though the game was lost. With `lambda = 0.95`,
GAE propagates the loss backwards, giving the optimizer a more honest picture of
which actions contributed to the outcome.

### Step 3: PPO Clipped Update (repeated 4 epochs)

The collected data is shuffled and split into minibatches of size 64. For each
minibatch, the current network re-evaluates the stored observations to produce fresh
log-probabilities and value estimates. Then three loss terms are computed:

#### Policy Loss (Clipped Surrogate Objective)

```
ratio_t       = exp( log pi_new(a_t|s_t) - log pi_old(a_t|s_t) )
surrogate_1   = ratio_t * A_t
surrogate_2   = clip(ratio_t, 1 - eps, 1 + eps) * A_t
L_policy      = -mean( min(surrogate_1, surrogate_2) )
```

The ratio measures how much the policy has changed for this specific action. If
the ratio drifts outside the interval `[0.8, 1.2]` (with `eps=0.2`), the clipped
version removes the incentive to move further, preventing destructively large
updates.

#### Value Loss

```
L_value = MSE( V_new(s_t), Return_t )
```

A straightforward regression that teaches the value head to predict the GAE-computed
returns.

#### Entropy Bonus

```
H = -mean( sum_a pi(a|s) * log pi(a|s) )
```

Entropy measures how "spread out" the policy is. A higher entropy means the agent
is exploring more actions. The entropy bonus encourages the agent not to collapse
to a deterministic strategy too early.

#### Combined Loss

```
L_total = L_policy + 0.5 * L_value - 0.01 * H
```

The coefficients balance the three objectives. The negative sign on entropy means
we are *maximizing* entropy (encouraging exploration) while minimizing the other
two losses.

### Step 4: Gradient Step

```
optimizer.zero_grad()
L_total.backward()
clip_grad_norm_(parameters, max_norm=0.5)
optimizer.step()
```

Gradient clipping at norm 0.5 prevents exploding gradients, which can occur when
the advantage estimates are noisy early in training.

### Step 5: Cleanup and Schedule

After all 4 PPO epochs have processed the entire buffer:

1. The rollout buffer is **cleared** (PPO is on-policy; stale data is discarded).
2. The cosine annealing learning rate scheduler is stepped.

---

## Simple Example

Suppose we have a minibatch of size 1 (one step), to keep the arithmetic visible.

**Stored data from collection time:**

| Field       | Value                                                |
|-------------|------------------------------------------------------|
| obs         | 512-dim vector (game state)                          |
| action      | 42 (play a "Skip" card)                              |
| action_mask | 1 at indices {0, 42, 73}, 0 elsewhere (3 legal moves)|
| reward      | +1.0 (opponent drew an Exploding Kitten)             |
| old V(s)    | 0.3                                                  |
| old log prob| -1.10 (i.e., old pi(a=42\|s) ~ 0.333)               |
| done        | True (game ended)                                    |

**Step A: GAE computation**

Since `done=True`, there is no future: `V(s_{t+1}) = 0`.

```
delta   = r + gamma * V(s_{t+1}) - V(s_t)
        = 1.0 + 0.99 * 0.0 - 0.3
        = 0.7

A (GAE) = delta  (no future terms since this is the last step)
        = 0.7

Return  = A + V(s_t)
        = 0.7 + 0.3
        = 1.0
```

After normalization (with only one sample, advantage becomes 0, but with a real
batch it would be scaled; let us keep `A = 0.7` for illustration).

**Step B: Forward pass with current network**

The current network (which may have been updated since collection) evaluates the
same observation:

```
new log pi(a=42|s) = -0.92   (probability increased to ~0.399)
new V(s)           = 0.55
```

**Step C: Policy loss**

```
ratio       = exp(-0.92 - (-1.10)) = exp(0.18) = 1.197
surrogate_1 = 1.197 * 0.7 = 0.838
surrogate_2 = clip(1.197, 0.8, 1.2) * 0.7 = 1.197 * 0.7 = 0.838
              (ratio is within [0.8, 1.2], so no clipping occurs)

L_policy    = -min(0.838, 0.838) = -0.838
```

The negative loss means the gradient will *increase* the probability of action 42,
since it led to a positive advantage. If the ratio had exceeded 1.2, the clipped
surrogate would have capped the gradient to prevent an excessively large update.

**Step D: Value loss**

```
L_value = (0.55 - 1.0)^2 = 0.2025
```

The value head predicted 0.55 but the actual return was 1.0. The gradient will push
the prediction higher.

**Step E: Entropy bonus**

With 3 legal actions and approximate probabilities [0.30, 0.40, 0.30]:

```
H = -(0.30 * ln(0.30) + 0.40 * ln(0.40) + 0.30 * ln(0.30))
  = -(0.30 * (-1.204) + 0.40 * (-0.916) + 0.30 * (-1.204))
  = -(  -0.361        +  -0.366         +  -0.361        )
  = 1.088
```

**Step F: Total loss**

```
L_total = -0.838 + 0.5 * 0.2025 - 0.01 * 1.088
        = -0.838 + 0.101 - 0.011
        = -0.748
```

The optimizer takes a gradient step on this scalar to update all network parameters.

---

## Inference

At test time (or during trajectory collection), action selection works as follows:

1. The observation vector (512-dim) and the legal action mask are converted to
   tensors.
2. A single forward pass through the network produces `log_probs` (186-dim) and
   `value` (scalar).
3. The log-probabilities are exponentiated to get a proper probability distribution.
   Numerical safety clamping ensures no probability is below `1e-8`.
4. An action is **sampled** from this categorical distribution (stochastic policy).
5. The chosen action's log-probability and the value estimate are cached for later
   storage in the rollout buffer.

During evaluation (as opposed to training), one could instead take the **argmax**
of the probabilities for a deterministic greedy policy, though the codebase
currently uses stochastic sampling throughout.

If the action mask is entirely zero (a degenerate edge case), the agent defaults to
action 0 (draw a card) as a safety fallback.

---

## Hyperparameters

| Parameter        | Default  | Description                                                                 |
|------------------|----------|-----------------------------------------------------------------------------|
| `lr`             | `3e-4`   | Initial learning rate for Adam optimizer.                                   |
| `gamma`          | `0.99`   | Discount factor. Controls the horizon of future reward consideration.       |
| `gae_lambda`     | `0.95`   | GAE lambda. Trades off bias vs. variance in advantage estimates.            |
| `clip_eps`       | `0.2`    | PPO clipping range. Policy ratio is clamped to `[1-eps, 1+eps]`.           |
| `entropy_coeff`  | `0.01`   | Weight of the entropy bonus in the total loss. Encourages exploration.      |
| `value_coeff`    | `0.5`    | Weight of the value function loss in the total loss.                        |
| `ppo_epochs`     | `4`      | Number of optimization passes over the rollout buffer per update.           |
| `batch_size`     | `64`     | Minibatch size for each gradient step within a PPO epoch.                   |
| `max_grad_norm`  | `0.5`    | Maximum gradient norm for gradient clipping.                                |
| `d_model`        | `256`    | Transformer hidden dimension and feature vector size.                       |
| `obs_dim`        | `512`    | Observation vector dimensionality (set by environment).                     |
| `num_actions`    | `186`    | Total number of discrete actions (set by environment).                      |
| `num_segments`   | `8`      | Number of segments the observation is split into for the transformer.       |
| `nhead`          | `4`      | Number of self-attention heads in each transformer layer.                   |
| `num_layers`     | `2`      | Number of transformer encoder layers.                                      |
| `dropout`        | `0.1`    | Dropout rate inside the transformer layers.                                 |
| `buffer_max_size`| `4096`   | Maximum capacity of the rollout buffer.                                     |
| `T_max` (cosine) | `100000` | Period of the cosine annealing learning rate schedule.                      |
| `eta_min`        | `1e-5`   | Minimum learning rate for cosine annealing.                                 |

---

## Strengths and Weaknesses

### Strengths for Exploding Kittens

- **Action masking is a natural fit.** Exploding Kittens has a wildly varying set of
  legal actions depending on the hand and game phase. PPO with masking handles this
  gracefully without wasting capacity learning action legality.

- **On-policy stability.** Card games involve high variance (a single Exploding Kitten
  draw can flip the outcome). PPO's clipped updates prevent the agent from
  overreacting to lucky or unlucky games, producing smoother learning curves.

- **Shared backbone efficiency.** The transformer backbone is shared between policy
  and value heads, so the agent develops a single strong game-state representation
  that serves both "what to do" and "how well am I doing" questions.

- **Entropy bonus aids bluffing.** Exploding Kittens rewards unpredictability (e.g.,
  opponents should not be able to predict when you will play a Nope card). The entropy
  bonus keeps the policy stochastic, which naturally produces mixed strategies.

- **Self-play compatibility.** PPO collects on-policy trajectories, making it
  straightforward to run in a self-play loop where both sides use the same
  (or recent copies of the) policy.

### Weaknesses for Exploding Kittens

- **Sample inefficiency vs. off-policy methods.** PPO discards its rollout buffer
  after every update. In a game where single episodes can be long and reward is
  sparse (you only truly win or lose at the end), this wastes data compared to
  off-policy methods like SAC or DQN that can reuse past experience.

- **Credit assignment over long episodes.** Even with GAE, attributing a final
  win/loss to individual card plays 20+ turns earlier is difficult. The value
  function must be very accurate for the advantages to be meaningful, and this
  can be slow to converge.

- **No explicit opponent modeling.** The transformer backbone processes the
  observation holistically but does not explicitly maintain a model of opponent
  tendencies. In a bluffing game, dedicated opponent modeling could improve
  counter-strategy development.

- **Minibatch size sensitivity.** With only 64 samples per minibatch and a
  4096-step buffer, advantage normalization and gradient estimates can be noisy,
  especially in the early phases when the policy is near-random and rewards are
  dominated by luck.

- **Fixed action space scaling.** The 186-action output layer is static. If the
  game variant changes (e.g., expansion packs adding new cards), the entire policy
  head must be re-initialized and retrained.

---

## Code Reference

| Component            | File                                                         |
|----------------------|--------------------------------------------------------------|
| PPO agent logic      | `src/agents/ppo_agent.py`                                    |
| Neural networks      | `src/agents/networks.py`                                     |
| Rollout buffer / GAE | `src/training/replay_buffer.py` (`RolloutBuffer`, `RolloutSample`) |
| Base agent interface | `src/agents/base_agent.py`                                   |
