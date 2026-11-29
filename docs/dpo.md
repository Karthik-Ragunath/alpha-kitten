# DPO Agent (Direct Preference Optimization)

## Intuition

Imagine you are learning to play chess by watching a tournament. Nobody tells you
the score of each move or explains *why* one player won. All you see is the
bracket: **Alice beat Bob, Carol beat Dave, Alice beat Carol.** Over time, you
start copying the moves that winners make and avoiding the moves that losers
make. You never needed a point-by-point scoring system -- just the binary
outcome of who beat whom.

DPO works the same way. After each game of Exploding Kittens, it takes the
winner's trajectory and the loser's trajectory, and adjusts its policy so that
the winning sequence of actions becomes *more* likely and the losing sequence
becomes *less* likely. No reward model, no value function, no advantage
estimates. Just wins and losses.

## From LLMs to Games

DPO was originally designed for **large language model alignment** (Rafailov et
al., 2023). In that setting:

1. A language model generates two completions for a prompt.
2. A human labels which completion they prefer.
3. DPO adjusts the model to make the preferred completion more likely,
   relative to a frozen reference policy.

The key equation is the same in both settings:

```
loss = -log(sigmoid(beta * (log_ratio_preferred - log_ratio_dispreferred)))
```

where `log_ratio = log pi(output | input) - log pi_ref(output | input)`.

**What changes in the game setting:**

| LLM Alignment | Exploding Kittens |
|---|---|
| Prompt | Game state sequence |
| Completion | Trajectory of (state, action) pairs |
| Human preference label | Game outcome (who won?) |
| Single turn | Multi-step trajectory |
| One agent | Multi-agent: winner vs. loser trajectories |

The adaptation is conceptually clean: a game with a definitive winner gives you
*free* preference labels at the end of every episode. There is no need for human
annotators. The environment itself provides the preference signal.

The deeper insight is that DPO **bypasses reward modeling entirely**. Methods
like PPO need a reward function (or a learned value function) to assign credit
to individual actions. DPO sidesteps this by reasoning at the trajectory level:
"this whole sequence of decisions led to a win, so make it collectively more
likely."

## Architecture

DPO uses the same TransformerBackbone and MaskedPolicyHead as GRPO, with no
value head. Instead, it maintains a frozen **reference policy** -- a snapshot of
itself -- to regularize learning.

```
                        +-------------------------------+
                        |        DPO Agent              |
                        |                               |
                        |  +-------------------------+  |
  512-dim obs --------->|  |  TransformerBackbone    |  |
                        |  |  (8 segments, 2-layer   |  |
                        |  |   self-attention)        |  |
                        |  +----------+--------------+  |
                        |             |                  |
                        |             v                  |
                        |  +----------+--------------+  |
  186-dim action ------>|  |  MaskedPolicyHead       |  |  ---> action
  mask                  |  |  (linear + mask +       |  |       (sampled from
                        |  |   log_softmax)          |  |        distribution)
                        |  +-------------------------+  |
                        +-------------------------------+

  Training uses TWO copies of the above:

  +------------------+          +------------------+
  |  Current Policy  |          | Reference Policy |
  |  pi(a|s)         |          | pi_ref(a|s)      |
  |                  |          |                  |
  | (trainable)      |          | (frozen)         |
  +--------+---------+          +--------+---------+
           |                             |
           v                             v
     log pi(a|s)                   log pi_ref(a|s)
           |                             |
           +----------+  +--------------+
                      |  |
                      v  v
               log_ratio = log pi(a|s) - log pi_ref(a|s)
                      |
                      | (summed over trajectory)
                      v
              +-------+-------+
              | DPO Loss:     |
              | -log sigmoid( |
              |   beta *      |
              |   (ratio_win  |
              |  - ratio_lose)|
              | )             |
              +---------------+
```

### Two-Stage Training Pipeline

```
  Stage 1: Behavioral Cloning (BC)            Stage 2: DPO Fine-Tuning
  ================================            =========================

  Collect self-play         BC pretrain        Freeze ref       DPO updates
  trajectories              on actions         policy           from outcomes
       |                       |                  |                  |
       v                       v                  v                  v
  +----------+          +-----------+       +-----------+     +-------------+
  | Play     | -------> | loss =    | ----> | Copy pi   | --> | Preference  |
  | games,   |          | -mean(    |       | to pi_ref |     | pairs from  |
  | store    |          |  log pi(  |       | (frozen)  |     | game wins/  |
  | (s, a)   |          |  a | s))  |       +-----------+     | losses      |
  | pairs    |          +-----------+                         +------+------+
  +----------+          ~320 steps                                   |
                        (batch_size * 10                             v
                         samples needed)                     +------+------+
                                                             | DPO loss on |
                                                             | (winner,    |
                                                             |  loser)     |
                                                             | trajectory  |
                                                             | pairs       |
                                                             +------+------+
                                                                    |
                                                            Every 500 steps:
                                                            update pi_ref
```

## How It Learns

### Stage 1 -- Behavioral Cloning (Warm Start)

Before DPO can compare winning and losing trajectories meaningfully, the policy
needs to produce *reasonable* actions. A random policy generates noisy
trajectories where the "winner" may have just gotten lucky, making preference
comparisons unreliable.

**Steps:**

1. The agent plays games through self-play, collecting `(obs, action_mask,
   action)` tuples for every move it makes (player 0).
2. These tuples accumulate in a BC buffer (capped at 10,000 entries).
3. Once the buffer reaches `batch_size * 10` samples (default: 320), BC
   pretraining triggers.
4. For `bc_epochs` (default: 5) full passes over the buffer, the policy is
   trained to imitate the collected actions.

**BC loss:**

```
loss_BC = -mean( log pi(a_t | s_t) )
```

This is standard negative log-likelihood. For each state `s_t` the agent
visited, maximize the probability it assigns to the action `a_t` it actually
took. This gives the policy a sensible starting point.

5. After BC completes, the current policy is copied into the reference policy
   (`pi_ref`), and the reference is frozen (gradients disabled).

### Stage 2 -- DPO with Preference Pairs

Once pretrained, the agent switches to DPO learning.

**Step 1: Construct preference pairs from game outcomes.**

After each game episode:
- If player 0 (the learner) won: the preference pair is
  `(player_0_trajectory, opponent_trajectory)` -- winner preferred over loser.
- If player 0 lost: the preference pair is
  `(winner_trajectory, player_0_trajectory)` -- winner preferred over loser.
- These pairs are stored in a `PreferenceBuffer` (capacity: 10,000 pairs).

**Step 2: Compute log-ratios for each trajectory.**

For a trajectory `tau = [(s_1, a_1), (s_2, a_2), ..., (s_T, a_T)]`:

```
log_ratio(tau) = SUM over t=1..T of [ log pi(a_t | s_t) - log pi_ref(a_t | s_t) ]
```

This measures how much the current policy has *diverged* from the reference
policy on this trajectory. A positive log-ratio means the current policy finds
this trajectory more likely than the reference does.

To keep computation manageable, only the first 16 steps of each trajectory are
used.

**Step 3: Compute the DPO loss.**

Given a preference pair `(tau_w, tau_l)` where `tau_w` is the winner's
trajectory and `tau_l` is the loser's:

```
loss_DPO = -log( sigmoid( beta * (log_ratio(tau_w) - log_ratio(tau_l)) ) )
```

Breaking this down:
- `log_ratio(tau_w) - log_ratio(tau_l)`: how much *more* the current policy
  favors the winning trajectory over the losing one, relative to the reference.
- `beta * (...)`: scale by the preference strength parameter (default 0.1).
  Smaller beta means softer updates.
- `sigmoid(...)`: squash to [0, 1]. When the policy already strongly prefers the
  winner, this approaches 1 and the loss approaches 0.
- `-log(...)`: standard log-loss. Minimizing this drives the sigmoid toward 1,
  meaning the policy increasingly prefers the winning trajectory.

The loss is averaged over a batch of sampled preference pairs, then a single
gradient step is taken with gradient clipping (max norm 0.5).

**Step 4: Periodically refresh the reference policy.**

Every `ref_update_interval` steps (default: 500), the reference policy is
updated to match the current policy. This prevents the log-ratios from growing
unboundedly as the current policy drifts far from an outdated reference.

---

## Loss Function Intuition

The DPO loss `L = -log(sigmoid(beta * (log_ratio_w - log_ratio_l)))` looks
compact, but it encodes a surprisingly rich learning signal. Think of it as a
**judge scoring a debate** between two players' game strategies.

### The Debate: Winner vs. Loser

After every game of Exploding Kittens, the DPO agent takes the winner's
trajectory and the loser's trajectory and asks a single question:

> "Does my current policy agree with the game outcome? Does it think the
> winner's moves were better than the loser's moves?"

The answer comes from the **log-ratio gap**:
`log_ratio(tau_w) - log_ratio(tau_l)`.

### Component 1: Log-Ratio — *"How much has my opinion changed?"*

For a trajectory `tau`, the log-ratio is:

```
log_ratio(tau) = SUM_t [ log pi(a_t | s_t) - log pi_ref(a_t | s_t) ]
```

This measures how much the current policy has **shifted** relative to the
reference policy on this trajectory:

- **Positive log-ratio:** The current policy finds this trajectory *more*
  likely than the reference did. "I've grown to like these moves."
- **Negative log-ratio:** The current policy finds this trajectory *less*
  likely. "I've moved away from these moves."
- **Zero log-ratio:** No change. The policy and reference agree perfectly on
  this trajectory.

**Exploding Kittens example:**

The winner's trajectory included playing **See The Future** before drawing
(smart), then using **Skip** to avoid a dangerous draw. The current policy has
learned to favor these moves:

```
log_ratio(tau_w) = +0.6   (current policy likes winning moves more than reference)
```

The loser's trajectory included drawing blindly without checking the deck,
then wasting a **Nope** card on an irrelevant Favor. The current policy has
started to move away from these:

```
log_ratio(tau_l) = -0.1   (current policy likes losing moves less than reference)
```

### Component 2: The Gap — *"Do I prefer the winner?"*

```
gap = log_ratio(tau_w) - log_ratio(tau_l) = 0.6 - (-0.1) = 0.7
```

A positive gap means: "Yes, I've shifted toward the winner's style and away
from the loser's style." A negative gap would mean the policy has perversely
started to prefer the loser's actions — the loss will penalize this heavily.

### Component 3: Beta — *"How aggressively should I learn?"*

```
beta * gap = 0.1 * 0.7 = 0.07
```

Beta (default 0.1) is a **preference strength** parameter:

| Beta value | Effect | Analogy |
|---|---|---|
| Small (0.01) | Very soft updates; the policy barely reacts to each game | A cautious student who changes study habits slowly |
| Medium (0.1) | Moderate updates; the default balance | A student who adjusts after each exam |
| Large (1.0) | Aggressive updates; the policy strongly shifts after each game | A student who overhauls everything after one bad test |

Why is beta small (0.1) by default? In Exploding Kittens, single games are
**noisy**. A player might win because the Exploding Kitten happened to be at
the bottom of the deck, not because their strategy was superior. A small beta
prevents the agent from overreacting to lucky wins or unlucky losses.

### Component 4: Sigmoid — *"How confident am I?"*

```
sigmoid(0.07) = 0.5175
```

The sigmoid squashes the scaled gap to a value between 0 and 1:

| sigmoid input | sigmoid output | Interpretation |
|---|---|---|
| Large positive (e.g., +5.0) | ~1.0 | "I'm very confident the winner was better" |
| Near zero (e.g., 0.07) | ~0.52 | "I'm barely confident — essentially a coin flip" |
| Large negative (e.g., -5.0) | ~0.0 | "I think the loser's strategy was actually better!" |

In our example, sigmoid(0.07) ~ 0.5175 — the policy is barely more confident
than chance. There is a lot of room to improve.

### Component 5: Negative Log — *"Penalize lack of confidence"*

```
loss = -log(0.5175) = 0.659
```

The `-log` transformation converts the sigmoid confidence into a loss:

| sigmoid output | -log(sigmoid) | Interpretation |
|---|---|---|
| 1.0 | 0.0 | Perfect — no loss, the policy fully agrees with the outcome |
| 0.5 | 0.693 | Maximum uncertainty — loss is log(2), the "coin flip" baseline |
| 0.0 | infinity | Catastrophic — the policy thinks the loser was better! |

Our loss of 0.659 is close to the coin-flip baseline (0.693), confirming that
the policy hasn't yet learned to strongly distinguish winning from losing
strategies.

### The Gradient: What Actually Changes

The gradient of the DPO loss has an elegant form:

```
gradient  ~  beta * sigmoid(-beta * gap) * [ nabla log_ratio(tau_w) - nabla log_ratio(tau_l) ]
```

This means:

1. **Winner's actions become more likely** (the `nabla log_ratio(tau_w)` term
   increases `log pi` for winning moves).
2. **Loser's actions become less likely** (the negative sign on
   `nabla log_ratio(tau_l)` decreases `log pi` for losing moves).
3. **The `sigmoid(-beta * gap)` term acts as a learning rate**: when the
   policy already strongly prefers the winner, `sigmoid(-beta * gap)` is
   small and the gradient vanishes — no need to keep learning from this pair.
   When the policy is confused, the gradient is large — learn quickly.

This self-regulating property is what makes DPO stable: the agent
automatically focuses its learning on the games where it is most uncertain.

### Putting the Components Together

| Component | Role | Card Game Analogy |
|---|---|---|
| `log_ratio(tau_w)` | "Have I started to like the winner's moves?" | "Am I copying the plays that led to victory?" |
| `log_ratio(tau_l)` | "Have I started to dislike the loser's moves?" | "Am I avoiding the plays that led to defeat?" |
| `beta` | How aggressively to enforce preferences | "How much should one game change my playbook?" |
| `sigmoid(...)` | Squash to a confidence score | "How sure am I that my policy agrees with the outcome?" |
| `-log(...)` | Penalize low confidence | "Punish me when I can't tell winners from losers" |

---

## Simple Example

Suppose two players just finished a game of Exploding Kittens. Player 0 (our
agent) won by forcing the opponent into a fatal draw with an Attack card.
Player 1 (the opponent) lost after drawing an Exploding Kitten without a
Defuse card. Each player's trajectory has 3 steps (shortened for clarity):

**Winning trajectory (player 0 won):**

The winner played conservatively at first, using Skip to avoid drawing when the
deck was dangerous, then switched to Attack to force the opponent toward the
Exploding Kitten:

| Step | State | Action | log pi(a\|s) | log pi_ref(a\|s) |
|------|-------|--------|-------------|------------------|
| 1 | 4 cards in hand, 6 in deck | Skip | -1.2 | -1.5 |
| 2 | 3 cards in hand, 6 in deck | Attack | -0.8 | -1.0 |
| 3 | 3 cards in hand, 4 in deck | Draw | -0.3 | -0.4 |

**Losing trajectory (opponent):**

The loser drew blindly without checking the deck, then tried a desperate Cat
Pair to steal a card, but it was too late:

| Step | State | Action | log pi(a\|s) | log pi_ref(a\|s) |
|------|-------|--------|-------------|------------------|
| 1 | 3 cards in hand, 5 in deck | Draw | -0.5 | -0.6 |
| 2 | 4 cards in hand, 4 in deck | Play Cat Pair | -2.0 | -1.8 |
| 3 | 3 cards in hand, 3 in deck | Draw (EK! boom) | -0.7 | -0.7 |

### Step A: Compute Log-Ratios

For each trajectory, sum the per-step differences between the current policy
and the reference policy:

```
log_ratio(tau_w) = (-1.2 - (-1.5)) + (-0.8 - (-1.0)) + (-0.3 - (-0.4))
                 = 0.3 + 0.2 + 0.1
                 = 0.6
```

The current policy finds the winning trajectory **more likely** than the
reference does. It has learned, at least slightly, to favor Skip-then-Attack
sequences.

```
log_ratio(tau_l) = (-0.5 - (-0.6)) + (-2.0 - (-1.8)) + (-0.7 - (-0.7))
                 = 0.1 + (-0.2) + 0.0
                 = -0.1
```

The current policy finds the losing trajectory **less likely** than the
reference does. It has started to move away from blind draws and desperate Cat
Pair plays. Notice how the Cat Pair step (-2.0 vs. -1.8) contributes -0.2 to
the ratio — the current policy has specifically become more skeptical of that
move.

### Step B: Compute the Preference Gap

```
gap = log_ratio(tau_w) - log_ratio(tau_l) = 0.6 - (-0.1) = 0.7
```

A positive gap: the policy ranks the winner above the loser. Good, but only
by 0.7 — there is room to grow.

### Step C: Compute DPO Loss (beta = 0.1)

```
beta * gap = 0.1 * 0.7 = 0.07

loss = -log(sigmoid(0.07))
     = -log(0.5175)
     = 0.659
```

The loss is 0.659, close to the coin-flip baseline of log(2) = 0.693. The
policy is barely better than chance at distinguishing this winner from this
loser. The gradient will push the policy to widen the gap — making winning-
like actions (Skip, Attack) more probable and losing-like actions (blind Draw,
desperate Cat Pair) less probable.

### Step D: Gradient Interpretation

The gradient of the loss pushes in two directions simultaneously:

1. **Increase `log pi` for the winner's actions.** The probability of playing
   Skip-then-Attack in similar states goes up. The agent learns: "this
   sequence correlated with winning."

2. **Decrease `log pi` for the loser's actions.** The probability of blind
   Draw and Cat Pair in similar states goes down. The agent learns: "this
   sequence correlated with losing."

The `sigmoid(-0.07) = 0.4825` factor in the gradient means the update is
moderate — the policy isn't yet confident, so the gradient is near its maximum
magnitude. As training progresses and the gap widens, this factor shrinks,
naturally slowing down learning once the policy has "gotten the message."

### What Happens After This Update?

1. The preference pair `(tau_w, tau_l)` remains in the `PreferenceBuffer` for
   potential reuse in future batches (up to 10,000 pairs are stored).
2. The gradient step has slightly increased the probability of the winner's
   actions (Skip, Attack, Draw) and slightly decreased the probability of
   the loser's actions (blind Draw, Cat Pair, fatal Draw).
3. The step counter increments. After 500 more steps, the reference policy
   will be refreshed — the frozen copy will be overwritten with the current
   (now updated) policy weights.
4. The agent resumes playing games and collecting new preference pairs.

### The Role of Beta

What if we used a different beta? Let's see how the same preference pair
(gap = 0.7) produces different losses:

| Beta | beta * gap | sigmoid | Loss | Interpretation |
|------|-----------|---------|------|----------------|
| 0.01 | 0.007 | 0.5018 | 0.690 | Almost no learning — very conservative |
| 0.1  | 0.07  | 0.5175 | 0.659 | Mild update — the default |
| 1.0  | 0.70  | 0.668  | 0.404 | Stronger update — more aggressive |
| 10.0 | 7.0   | 0.999  | 0.001 | Near-zero loss — policy already "gets it" |

With beta = 10.0, the loss is nearly zero even though the policy only
*slightly* prefers the winner. This means the gradient is tiny — the agent
would barely learn. Counterintuitively, a very large beta can **slow**
learning by making the loss saturate too quickly.

With beta = 0.01, the loss is 0.690 — almost exactly log(2), the coin-flip
baseline — regardless of how the policy ranks the two trajectories. The
gradient is always nearly the same size, which makes learning very slow but
very stable.

The default beta = 0.1 strikes a balance: the loss is sensitive enough to
drive learning but not so sensitive that a single lucky game causes a huge
update.

---

## DPO vs PPO and GRPO: Credit Assignment Comparison

A concrete example reveals how the three algorithms handle the same game
differently.

**Scenario:** The agent plays a 5-step game and loses.

| Step | Action | Reward | Was it a good move? |
|------|--------|--------|---------------------|
| 0 | See The Future | 0.0 | Good — checked the deck |
| 1 | Skip | 0.0 | Good — avoided an EK on top |
| 2 | Play Nope (wasted) | 0.0 | Bad — Noped an irrelevant Favor |
| 3 | Draw | 0.0 | Forced (only legal action) |
| 4 | Draw (EK!) | -1.0 | Forced (only legal action) |

**PPO (per-step advantages via GAE):**

PPO's value function produces different advantages for each step:

```
A_0 = -0.8    (smart move, but tainted by future loss)
A_1 = -1.0    (still tainted, less blame than later)
A_2 = -1.4    (bad move + close to loss — heavy blame)
A_3 = -1.5    (forced action, heavily penalized)
A_4 = -1.5    (directly caused the loss)
```

PPO gives granular per-step credit. Step 2 (wasteful Nope) gets more blame
than steps 0 and 1. But this requires training an accurate value function —
an additional source of complexity and potential error.

**GRPO (group-relative, whole-trajectory):**

Every step gets the same advantage:

```
Suppose group mean = -0.3, group std = 0.8

A = (-1.0 - (-0.3)) / 0.8 = -0.875

A_0 = A_1 = A_2 = A_3 = A_4 = -0.875
```

GRPO treats all moves equally within a trajectory. The smart See The Future
is penalized along with the wasteful Nope. But this requires no value
function — just a group of trajectories for comparison.

**DPO (trajectory-level preference):**

DPO doesn't compute per-step advantages at all. It compares this entire
trajectory (as the loser) against the winner's entire trajectory:

```
log_ratio(tau_lose) = SUM of [ log pi(a_t|s_t) - log pi_ref(a_t|s_t) ]  for all 5 steps
```

Every action in the losing trajectory — including the smart See The Future —
is collectively made less likely. Every action in the *winner's* trajectory
is collectively made more likely. DPO's signal is the coarsest of the three:
it never tries to figure out *which* actions were responsible.

**So why does DPO still work?**

The same statistical averaging argument applies: over thousands of games,
See The Future appears in both winning and losing trajectories. The net effect
is that its probability changes reflect its *average contribution to winning*,
not any single game. But the averaging takes longer than PPO's per-step
credit assignment.

| | PPO | GRPO | DPO |
|---|---|---|---|
| Credit assignment | Per-step (GAE) | Per-trajectory (group-relative) | Per-trajectory-pair (binary preference) |
| Smart move in losing game | Partially credited | Penalized (temporarily) | Penalized (temporarily) |
| Learning signal | Advantage per action | Group-relative return | Winner vs. loser comparison |
| Needs value function? | Yes | No | No |
| Needs reward model? | Yes (implicit in returns) | No (just game outcome) | No (just game outcome) |
| Data efficiency | Highest | Medium | Lowest (one pair per game) |
| Stability | Clipping | Clipping + KL + reference | Reference policy regularization |
| Best for | Long games, sparse rewards | Episodic games, outcome-driven | Games with clear winners and losers |

---

## Why Preferences Instead of Rewards?

Traditional RL methods (PPO, SAC) need a **reward function**: a number
assigned to every action or every state. In Exploding Kittens, the natural
reward is sparse — you only truly know who won at the end of the game.
Intermediate rewards (like "you drew a safe card: +0.1") are **reward
shaping** — someone has to design them, and getting them wrong can teach the
agent bizarre strategies.

DPO sidesteps this entirely. Instead of asking "how many points was this move
worth?", it asks a simpler question:

> "Given two complete games, which outcome was better?"

In Exploding Kittens, this question answers itself: **the winner's game was
better.** No human needs to assign point values. No reward model needs to be
trained. The game outcome is the preference label, given for free by the
environment.

**Concrete example of reward shaping failure:**

Suppose you design intermediate rewards for Exploding Kittens:

- Play Defuse card: +2.0 (save yourself from explosion)
- Play Skip: +0.1 (avoid drawing)
- Play Nope: +0.5 (block opponent)
- Draw safely: +0.05

An RL agent trained with these rewards might learn to **hoard Defuse cards
and deliberately trigger Exploding Kittens** just to play Defuse for the +2.0
reward. This is a well-known failure mode called **reward hacking** — the
agent exploits the reward function in unintended ways.

DPO is immune to this because it never sees intermediate rewards. It only
sees: "this game was won, that game was lost." There is no reward to hack.

**The trade-off:** DPO gives up the ability to learn from individual moves.
It cannot say "this specific Nope card play was brilliant." It can only say
"games where I played more Nope cards tended to win more often." This makes
learning slower but more robust — the agent cannot overfit to a poorly
designed reward function because there is no reward function to overfit to.

---

## Inference

At inference time, the DPO agent behaves identically to other policy-based
agents:

1. Receive a 512-dim observation and a 186-dim legal action mask.
2. Pass the observation through the TransformerBackbone to get a 256-dim feature
   vector.
3. Pass features and action mask through the MaskedPolicyHead to get
   log-probabilities over legal actions.
4. Sample an action from the resulting categorical distribution.

The reference policy is not used during inference. Only the current (trained)
policy network is needed.

## Hyperparameters

| Parameter | Default | Description |
|---|---|---|
| `lr` | 1e-4 | Adam learning rate for both BC and DPO stages |
| `beta` | 0.1 | DPO preference strength. Lower = softer updates, higher = more aggressive preference enforcement |
| `ref_update_interval` | 500 | Steps between reference policy refreshes. Too frequent = weak regularization; too rare = stale reference |
| `bc_epochs` | 5 | Number of full passes over the BC buffer during pretraining |
| `batch_size` | 32 | Number of preference pairs sampled per DPO update; also controls BC mini-batch size |
| `d_model` | 256 | Transformer hidden dimension (shared with backbone) |
| `device` | "cpu" | Torch device for all tensors and networks |
| `PreferenceBuffer capacity` | 10,000 | Maximum stored preference pairs (oldest discarded first) |
| `BC buffer cap` | 10,000 | Maximum stored BC transitions |
| `BC trigger threshold` | batch_size * 10 | Minimum BC samples before pretraining fires (default: 320) |
| `Trajectory truncation` | 16 steps | Max steps per trajectory used in log-ratio computation |
| `Gradient clip norm` | 0.5 | Max gradient norm during DPO updates |

## Strengths and Weaknesses

### Strengths

- **No reward model needed.** Unlike PPO or SAC, DPO does not require a value
  function or reward shaping. The game outcome is the only signal, which
  eliminates an entire source of approximation error.
- **Stable training.** The reference policy acts as a natural regularizer,
  preventing the current policy from changing too drastically in any single
  update. This avoids the catastrophic policy swings that can plague policy
  gradient methods.
- **Simple implementation.** The core DPO loss is a single line of code. There
  are no GAE computations, no clipping ratios, no dual optimization. The entire
  update loop fits in under 40 lines.
- **Direct from preferences.** In multi-agent games, you always know who won.
  DPO converts this naturally available signal into policy improvement without
  intermediate steps.
- **Low variance.** Because DPO operates on trajectory-level comparisons rather
  than per-step rewards, it avoids the high variance of per-step policy gradient
  estimates.

### Weaknesses

- **Credit assignment is coarse.** DPO attributes an entire trajectory as
  "good" or "bad" based on the game outcome. A brilliant early move that was
  undone by a single late mistake gets penalized along with the mistake. This
  makes it harder to learn fine-grained strategy.
- **Requires a BC warm start.** The policy must be reasonable before DPO can
  extract useful signal from preference comparisons. Random vs. random games
  produce noisy, uninformative pairs.
- **Data efficiency.** Each game produces exactly one preference pair. Methods
  that extract per-step signal (like PPO with GAE) can learn more from the same
  number of games.
- **Reference staleness.** If the reference policy is updated too infrequently,
  the log-ratios grow large and the sigmoid saturates, producing near-zero
  gradients. If updated too frequently, the regularization effect is lost.
  The 500-step interval is a tuned compromise.
- **Trajectory length sensitivity.** The 16-step truncation means that long
  games lose information from later moves. Short games may not provide enough
  signal for meaningful log-ratio differences.
- **No exploration mechanism.** DPO has no explicit exploration bonus. It relies
  on the stochasticity of the categorical sampling and the diversity of
  opponents to avoid converging to a narrow strategy.

## Code Reference

The implementation lives in a single file:

- **Agent**: `src/agents/dpo_agent.py` -- contains `DPOAgent` and
  `PreferenceBuffer`
- **Networks**: `src/agents/networks.py` -- `TransformerBackbone` and
  `MaskedPolicyHead` (shared with other agents)

Key methods in `DPOAgent`:

| Method | Purpose |
|---|---|
| `select_action(obs, action_mask)` | Sample action from current policy |
| `update(episode_data=...)` | Route to BC or DPO depending on training stage |
| `_behavioral_cloning()` | Stage 1: negative log-likelihood pretraining |
| `_dpo_update()` | Stage 2: DPO loss on sampled preference pairs |
| `_compute_log_ratio(traj)` | Sum of `log pi - log pi_ref` over a trajectory |
| `save(path)` / `load(path)` | Checkpoint backbone, policy head, optimizer state, and pretrain flag |
