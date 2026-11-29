# DREAM Agent (Deep Regret Minimization / Neural CFR)

> **DREAM** = **D**eep **Re**gret minimization with **A**dvantage baselines and **M**odel-free learning

DREAM is a neural network variant of Counterfactual Regret Minimization (CFR).
Unlike policy-gradient or value-based RL agents that try to maximize expected
reward, DREAM minimizes *regret* -- how much better it could have done in
hindsight. This approach has a remarkable theoretical property: it provably
converges to a Nash equilibrium in finite two-player zero-sum games, even
against adversarial opponents.

**Important disambiguation:** DREAM is CFR-based, not related to the
Dreamer/world-model family of algorithms. There is no learned dynamics model
here. The "dream" in the name refers to *regret minimization*, not
imagination-based planning.

---

## Intuition

Imagine a chess player who, after every tournament game, sits down and reviews
the position at each move she played. She does not just ask "did I win?" --
she asks a more pointed question: **"Is there a move I would regret not
having played?"**

If she chose move A and won, she still checks: could move B have won more
convincingly? If she chose move A and lost, she checks: would move B have
avoided the loss? Over hundreds of games she builds up a mental ledger of
regret for every move she did *not* play in every position. The next time she
reaches a similar position, she plays moves in proportion to how much regret
she has accumulated for not playing them in the past. Moves she has never
regretted ignoring stay rare; moves she has repeatedly regretted skipping get
played more and more often.

Over time, this player's strategy converges to one that no single opponent
can exploit -- a Nash equilibrium. That is exactly what DREAM does, except the
"mental ledger" is a neural network and the "tournament games" are simulated
episodes of Exploding Kittens.

---

## What is CFR?

**Counterfactual Regret Minimization (CFR)** is a family of algorithms for
solving imperfect-information games. It was introduced by Zinkevich et al.
(2007) and is the foundation behind super-human poker AIs like Libratus and
Pluribus.

### Core idea in one sentence

> Track how much you *regret* not having played each action at every decision
> point, then bias your future strategy toward actions with the highest
> cumulative regret.

### Walkthrough with Rock-Paper-Scissors

Consider a single round of Rock-Paper-Scissors (RPS). You choose Rock; your
opponent chose Paper; you lose.

**Step 1 -- Compute counterfactual values.**
Ask: "What would have happened if I had played each action instead?"

| Action played | Outcome vs. Paper | Reward |
|---------------|-------------------|--------|
| Rock          | Lose              | -1     |
| Paper         | Draw              |  0     |
| Scissors      | Win               | +1     |

**Step 2 -- Compute instantaneous regrets.**
Regret for an action = (what I *would* have gotten) - (what I *actually* got).

| Action   | Counterfactual value | Actual value | Regret |
|----------|----------------------|--------------|--------|
| Rock     | -1                   | -1           |  0     |
| Paper    |  0                   | -1           | +1     |
| Scissors | +1                   | -1           | +2     |

**Step 3 -- Accumulate regrets.**
Add these to a running total (initially zero):

| Action   | Cumulative regret |
|----------|-------------------|
| Rock     | 0                 |
| Paper    | 1                 |
| Scissors | 2                 |

**Step 4 -- Regret matching.**
Next round, play in proportion to positive cumulative regret:

```
P(Rock)     = max(0, 0) / (0 + 1 + 2) = 0.00
P(Paper)    = max(0, 1) / (0 + 1 + 2) = 0.33
P(Scissors) = max(0, 2) / (0 + 1 + 2) = 0.67
```

**Step 5 -- Repeat.**
Over many rounds, the cumulative regret for each action tends toward equality.
The strategy converges to the Nash equilibrium of RPS: play each action with
probability 1/3.

### Why does this work?

The **regret matching theorem** guarantees that if cumulative regret grows
sub-linearly (i.e., average regret goes to zero), the *average strategy*
converges to a Nash equilibrium. CFR achieves this by construction: the
regret-matched strategy ensures that no single action accumulates unbounded
regret.

---

## CFR Applied to Exploding Kittens

The RPS example demonstrates regret matching in a single-decision game.
Exploding Kittens adds several layers of complexity that make CFR both harder
and more interesting.

**Multiple decisions per game.** In RPS you make one choice. In Exploding
Kittens, you make 10-30 decisions per game. Each decision point has its own
regret values (or, in DREAM, its own regret prediction from the neural
network).

**Imperfect information.** You cannot see the deck or other players' hands.
Two states that look identical to you (same hand, same discard pile) might
have completely different hidden card arrangements. CFR handles this naturally
through **information sets** — groups of states that are indistinguishable
from the agent's perspective.

**Variable action sets.** In RPS you always have 3 actions. In Exploding
Kittens, the legal action set changes every turn. You might have 2 legal
actions (draw or play your only card) or 15 (multiple cards, combinations,
targeting options). Regret matching adapts automatically — it distributes
probability over however many actions are legal.

### Walkthrough: A 3-Decision Winning Game

Suppose the DREAM agent plays a 3-decision game and **wins** (+1 reward):

| Decision | State (what agent sees) | Legal actions | Action taken |
|----------|------------------------|---------------|-------------|
| 0 | Hand: [Defuse, Skip, Cat], deck has 5 cards | {Draw, Play Skip, Play Cat Pair} | Play Skip |
| 1 | Hand: [Defuse, Cat], deck has 5 cards | {Draw, Play Cat Pair} | Draw |
| 2 | Hand: [Defuse, Cat, Shuffle], deck has 4 cards | {Draw, Play Shuffle} | Play Shuffle |

The agent won, so `game_reward = +1.0`. Now compute regrets for each
decision:

**Decision 0** (3 legal actions, 2 steps remaining):

```
counterfactual_value = +1.0 * 0.99^2 = +0.9801
baseline = +0.9801 / 3 = +0.3267

regrets[Play Skip] = +0.9801 - 0.3267 = +0.6534   (took this, and won!)
regrets[Draw]      =  0.0    - 0.3267 = -0.3267   (didn't take)
regrets[Cat Pair]  =  0.0    - 0.3267 = -0.3267   (didn't take)
```

Interpretation: The agent does **not** regret playing Skip — it has positive
regret for that action (meaning "I'm glad I played it, and I regret not
playing it even more often in the past"). It has negative regret for the
alternatives (meaning "I don't regret skipping them"). Next time, regret
matching will assign *more* probability to Skip and *less* to the
alternatives.

**Decision 1** (2 legal actions, 1 step remaining):

```
counterfactual_value = +1.0 * 0.99^1 = +0.99
baseline = +0.99 / 2 = +0.495

regrets[Draw]      = +0.99 - 0.495 = +0.495   (took this, won)
regrets[Cat Pair]  =  0.0  - 0.495 = -0.495   (didn't take)
```

**Decision 2** (2 legal actions, 0 steps remaining):

```
counterfactual_value = +1.0 * 0.99^0 = +1.0
baseline = +1.0 / 2 = +0.5

regrets[Play Shuffle] = +1.0 - 0.5 = +0.5    (took this, won)
regrets[Draw]         =  0.0 - 0.5 = -0.5    (didn't take)
```

Notice how the discount factor `0.99^steps_remaining` assigns the most credit
to Decision 2 (closest to the outcome) and the least to Decision 0 (furthest
away). This is DREAM's version of temporal credit assignment — actions near
the end of the game have a stronger connection to the outcome.

### Contrast with a Losing Game

Now compare with the losing game from the Simple Example below. When the agent
**loses**, the signs flip — the taken action gets negative regret ("I wish I
hadn't done that") and the alternatives get positive regret ("I should have
tried those instead").

This asymmetry is how DREAM learns: wins reinforce chosen actions, losses
encourage alternatives. Over thousands of games, the accumulated regret for
each action at each state reflects its true strategic value.

### After Many Games

After 100 games, the AdvantageNetwork has seen states similar to Decision 0
many times — sometimes the agent won after playing Skip, sometimes it lost.
The network's predicted regret for "Play Skip in this kind of state" reflects
the average across all those games:

- If Skip leads to wins more often than not, predicted regret is positive,
  and regret matching gives it high probability.
- If Skip leads to losses more often, predicted regret is negative, clamped
  to zero, and Skip gets low probability.

This is how neural CFR generalizes: the network doesn't memorize each exact
state (impossible with the astronomically large state space of Exploding
Kittens). Instead, it learns **patterns** like "playing Skip when you have a
Defuse as insurance and the deck is still large tends to be good."

---

## From Tabular CFR to Neural CFR

Classic CFR stores a regret value for every (information-set, action) pair in
a lookup table. This works for small games, but Exploding Kittens has an
astronomically large state space:

- Partial observability (hidden cards in the deck, other players' hands)
- Variable-length action sequences (plays, Nopes, See-the-Future, etc.)
- Combinatorial card interactions

A lookup table would need entries for every possible information set -- far
too many to enumerate, let alone store. **Neural CFR** (and specifically
DREAM) replaces the table with a neural network that *generalizes* across
similar information sets:

| Aspect              | Tabular CFR                           | Neural CFR (DREAM)                       |
|---------------------|---------------------------------------|------------------------------------------|
| Regret storage      | Explicit table per info-set           | AdvantageNetwork predicts regrets        |
| Strategy storage    | Explicit table per info-set           | StrategyNetwork predicts avg. strategy   |
| Memory              | O(info-sets x actions)                | O(network parameters) -- fixed size      |
| Generalization      | None (each info-set independent)      | Shares structure across similar states   |
| Convergence proof   | Exact in theory                       | Approximate (empirically strong)         |

The trade-off is that neural approximation introduces error, so formal
convergence guarantees are weaker. In practice, Deep CFR and DREAM still
produce strong, hard-to-exploit strategies.

---

## Architecture

DREAM uses **two independent neural networks**, each with its own Transformer
backbone. They do not share weights.

```
                         DREAM Agent
          ______________________________________
         |                                      |
         |   AdvantageNetwork          StrategyNetwork
         |   (predicts regrets)        (predicts avg. strategy)
         |                                      |
         |   obs (512)                 obs (512)
         |      |                         |
         |   [TransformerBackbone]    [TransformerBackbone]
         |      |                         |
         |   features (256)           features (256)
         |      |                         |
         |   Linear(256->186)         Linear(256->186)
         |      |                         |
         |   raw regrets (186)        logits (186)
         |                                |
         |                           mask + softmax
         |                                |
         |                           probs (186)
         |______________________________________|

TransformerBackbone detail:

  obs (512)
     |
  reshape -> 8 segments of 64 dims
     |
  Linear(64 -> 256) + learnable positional embeddings
     |
  TransformerEncoder (2 layers, 4 heads, GELU, pre-norm)
     |
  mean-pool over 8 token positions
     |
  LayerNorm
     |
  features (256)
```

### AdvantageNetwork

- **Input:** 512-dim observation vector
- **Output:** 186-dim vector of predicted cumulative regrets (one per action)
- **No masking** at the network level; masking is applied after output during
  regret matching

### StrategyNetwork

- **Input:** 512-dim observation vector + 186-dim action mask
- **Output:** 186-dim probability distribution over actions
- Illegal actions are masked to `-inf` before softmax
- Safety fallback: if all actions are masked, returns uniform distribution

### ReservoirBuffer (x2)

Each network has its own `ReservoirBuffer` using reservoir sampling to
maintain a fixed-capacity buffer that gives uniform probability to all samples
ever seen, regardless of when they arrived. This avoids recency bias, which
is important because CFR theory requires the network to approximate
*cumulative* regret, not just recent regret.

```
ReservoirBuffer (capacity=100,000)
   |
   |-- add(sample):
   |     if buffer not full -> append
   |     else -> replace random entry with probability (capacity / total_seen)
   |
   |-- sample(n):
         return n random entries without replacement
```

---

## How It Learns

DREAM follows a five-phase loop each iteration:

### Phase 1: Play a game trajectory

The agent plays a full episode of Exploding Kittens using the current
regret-matched strategy (see "Regret Matching" below). The game engine
records, for each of the agent's decision points:

- `obs` -- the 512-dim observation
- `action` -- the action taken (integer 0..185)
- `action_mask` -- binary mask of legal actions
- `player_idx` -- which player made this decision

### Phase 2: Compute instantaneous regrets

After the episode ends, we know the final outcome: win (+1), lose (-1), or
draw (0). For each of the agent's decision points, working forward through
the trajectory:

```
game_reward = +1.0 if agent won, -1.0 if agent lost, 0.0 otherwise

for each decision step i (of N total agent steps):
    steps_remaining = N - i - 1
    counterfactual_value = game_reward * 0.99^steps_remaining

    regrets = zeros(186)
    regrets[taken_action] = counterfactual_value

    legal_actions = actions where mask == 1
    baseline = counterfactual_value / len(legal_actions)

    for each legal action a:
        regrets[a] -= baseline
```

The discount factor `0.99^steps_remaining` gives more credit to decisions
closer to the end of the game, where the connection between action and outcome
is stronger.

### Phase 3: Store training data

Each decision point produces two training samples:

- **Advantage buffer:** `(obs, regrets, mask, iteration)` -- used to train
  the AdvantageNetwork to predict regrets
- **Strategy buffer:** `(obs, action, mask, iteration)` -- used to train the
  StrategyNetwork to reproduce the current policy

Both buffers use reservoir sampling, so old data is gradually replaced as new
games are played. The reservoir's uniform sampling property is critical here:
CFR theory requires the network to approximate *cumulative* regret over the
entire training history, not just recent regret. Reservoir sampling ensures
that early-game experiences and late-game experiences are weighted equally in
the training batches.

### Phase 4: Train the AdvantageNetwork

Sample a mini-batch from the advantage buffer and minimize masked MSE:

```
predicted_regrets = AdvantageNetwork(obs) * mask
target_regrets    = stored_regrets * mask
loss = MSE(predicted_regrets, target_regrets)
```

Only legal actions contribute to the loss (illegal actions are zeroed by the
mask). Gradients are clipped to max norm 1.0.

### Phase 5: Train the StrategyNetwork

Sample a mini-batch from the strategy buffer and minimize negative
log-likelihood of the actions that were actually taken:

```
probs = StrategyNetwork(obs, mask)   # softmax output
loss  = -mean( log(probs[taken_action]) )
```

This is standard cross-entropy: the strategy network learns to reproduce the
*average* of all policies that have been used throughout training. By CFR
theory, this average converges to the Nash equilibrium strategy.

---

## Loss Function Intuition

DREAM trains two independent neural networks. Each has a different loss
function with a different purpose. Think of them as **two specialists**
working together.

### Specialist 1: AdvantageNetwork — *"What should I regret?"*

```
predicted_regrets = AdvantageNetwork(obs) * mask
target_regrets    = stored_regrets * mask
loss = MSE(predicted_regrets, target_regrets)
```

The AdvantageNetwork is a **regret predictor**. Given a game state, it
answers: "For each legal action, how much cumulative regret has the agent
built up for not playing it?"

**Why MSE?** This is a straightforward regression task — the target regrets
are numbers computed from game outcomes, and we want the network to predict
those numbers accurately. MSE penalizes large prediction errors more heavily,
so the network focuses on correcting its biggest mistakes first.

**Why masking?** The 186-action output includes illegal actions. We zero them
in both prediction and target so the network is not penalized for its
predictions on actions that were never legal. This keeps the learning signal
clean and avoids wasting gradient on irrelevant outputs.

**Exploding Kittens example:**

The agent is in a state where it holds [Defuse, Skip, Attack]. The legal
actions are {Draw, Play Skip, Play Attack}. Over 50 games through similar
states:

- Playing Attack when holding Defuse as insurance led to wins 60% of the
  time, accumulating positive regret for Attack when not chosen.
- Drawing blindly led to explosion 30% of the time, accumulating negative
  regret for Draw when chosen.

The AdvantageNetwork learns to predict:

```
regrets = [Draw: -0.8, Skip: +0.3, Attack: +1.5, ...]
```

These predicted regrets feed directly into regret matching (see below),
which converts them to action probabilities: Attack gets the most weight,
Skip gets moderate weight, Draw is clamped to zero.

### Specialist 2: StrategyNetwork — *"What have I been doing on average?"*

```
probs = StrategyNetwork(obs, mask)
loss  = -mean( log(probs[taken_action]) )
```

The StrategyNetwork learns to reproduce the **average policy** across all
training iterations. This is critical for CFR theory: while the *current*
regret-matched policy may oscillate between strategies, the *average* of all
policies converges to a Nash equilibrium.

**Why negative log-likelihood (cross-entropy)?** This is the standard loss
for classification: given a state, predict which action was taken. It is
equivalent to minimizing the KL divergence between the network's output
distribution and the empirical distribution of actions taken.

**Why track the average?** Imagine the agent oscillates between two
strategies:

- Iteration 1-10: "Always play Nope aggressively" (works against passive
  opponents)
- Iteration 11-20: "Save Nope for critical moments" (works against aggressive
  opponents)

Neither strategy alone is optimal — an opponent can exploit either one. But
the **average** strategy ("Play Nope aggressively sometimes, save it
sometimes") is harder to exploit. The StrategyNetwork captures this average,
and by CFR theory, it converges to the Nash equilibrium — the strategy that
no opponent can exploit.

**Exploding Kittens example:**

Over 1000 training iterations, the agent has encountered "opponent plays
Steal, I have a Nope card" 200 times. Early on, it Noped 90% of the time.
After opponents learned to bait out Nopes, it switched to Noping only 40% of
the time. The StrategyNetwork tracks the average: approximately 65% Nope, 35%
allow Steal. This mixed strategy is closer to the game-theoretic optimum than
either extreme.

### How the Two Specialists Work Together

| Network | Question it answers | Training signal | Used at inference? |
|---------|---------------------|----------------|-------------------|
| AdvantageNetwork | "What should I regret?" | Regret targets from game outcomes (MSE) | **Yes** — drives regret matching |
| StrategyNetwork | "What have I been doing?" | Actions taken under regret matching (NLL) | No (stores average for convergence) |

The AdvantageNetwork is the **decision-maker**: it drives action selection
via regret matching. The StrategyNetwork is the **historian**: it records the
average behavior, which is the theoretically convergent quantity. In
deployment, you could use either — the AdvantageNetwork for the current
best-response, or the StrategyNetwork for the equilibrium strategy.

---

## Regret Matching

Regret matching is the bridge between learned regrets and an actual action
distribution. It is used every time the agent needs to pick an action.

### Algorithm

```
Input: predicted regrets R (186-dim), action mask M (186-dim)

1. Apply mask:       R' = R * M
2. Clamp negatives:  R+ = max(0, R')
3. Normalize:
   if sum(R+) > 0:
       probs = R+ / sum(R+)
   else:
       probs = M / sum(M)       # uniform over legal actions
4. Sample action from Categorical(probs)
```

### Why clamp to positive?

A negative regret means "I'm glad I did NOT play this action." There is no
reason to play it more often. By zeroing negative regrets, regret matching
focuses probability mass on actions the agent genuinely regrets having missed.

### Concrete example

Suppose the agent is at a decision point with 4 legal actions (out of 186).
The AdvantageNetwork predicts:

| Action | Predicted regret | After masking | After clamping |
|--------|------------------|---------------|----------------|
| 0      | +3.2             | +3.2          | 3.2            |
| 1      | -1.5             | -1.5          | 0.0            |
| 2      | +0.8             | +0.8          | 0.8            |
| 3      | +2.0             | +2.0          | 2.0            |
| ...    | (illegal)        | 0.0           | 0.0            |

Sum of positive regrets = 3.2 + 0.0 + 0.8 + 2.0 = 6.0

```
P(action 0) = 3.2 / 6.0 = 0.533
P(action 1) = 0.0 / 6.0 = 0.000
P(action 2) = 0.8 / 6.0 = 0.133
P(action 3) = 2.0 / 6.0 = 0.333
```

The agent samples from this distribution. Action 0 -- the one with the
highest regret for not playing -- gets the most probability.

---

## Simple Example

Let us walk through one complete cycle with concrete numbers.

### Setup

- 2-player Exploding Kittens game
- DREAM agent is player 0
- The agent makes 3 decisions during the episode
- The agent **loses** (game_reward = -1.0)

### Episode trajectory (agent's decisions only)

| Step | obs (abbreviated) | action taken | legal actions |
|------|-------------------|--------------|---------------|
| 0    | obs_A             | 12 (play Shuffle) | {5, 12, 44} |
| 1    | obs_B             | 5  (draw card)    | {5, 23}      |
| 2    | obs_C             | 44 (play Nope)    | {5, 44}      |

### Regret computation

`game_reward = -1.0`, `N = 3` agent steps.

**Step 0** (i=0, steps_remaining=2):
```
counterfactual_value = -1.0 * 0.99^2 = -0.9801
baseline = -0.9801 / 3 = -0.3267

regrets[12] = -0.9801 - (-0.3267) = -0.6534   (took this action)
regrets[5]  =  0.0    - (-0.3267) = +0.3267   (did not take)
regrets[44] =  0.0    - (-0.3267) = +0.3267   (did not take)
```

Interpretation: the agent regrets having played action 12. It wishes it had
played action 5 or 44 instead.

**Step 1** (i=1, steps_remaining=1):
```
counterfactual_value = -1.0 * 0.99^1 = -0.99
baseline = -0.99 / 2 = -0.495

regrets[5]  = -0.99 - (-0.495) = -0.495
regrets[23] =  0.0  - (-0.495) = +0.495
```

**Step 2** (i=2, steps_remaining=0):
```
counterfactual_value = -1.0 * 0.99^0 = -1.0
baseline = -1.0 / 2 = -0.5

regrets[44] = -1.0 - (-0.5) = -0.5
regrets[5]  =  0.0 - (-0.5) = +0.5
```

### Buffer updates

All 3 `(obs, regrets, mask)` tuples are added to the advantage buffer.
All 3 `(obs, action, mask)` tuples are added to the strategy buffer.

### Network training

**AdvantageNetwork:** A batch of 64 samples is drawn from the advantage buffer
(which now includes these 3 new entries among older data). The network
predicts regrets for each sample, and MSE loss is computed against the stored
target regrets (masked to legal actions only). Backpropagation updates the
network.

**StrategyNetwork:** A batch of 64 samples is drawn from the strategy buffer.
For each sample, the network outputs a probability distribution, and the loss
is the negative log probability of the action that was actually taken.
Backpropagation updates the network.

### New Strategy: What Happens Next?

Next time the agent encounters a state similar to `obs_A`, the
AdvantageNetwork will predict regrets that reflect the accumulated experience.
If the regrets suggest that actions 5 and 44 deserve more play than action 12,
regret matching will shift probability away from action 12 and toward the
alternatives.

**Let's trace the regret matching for `obs_A` (Step 0):**

After this losing game, the stored regrets for that state are:

```
regrets[5]  = +0.3267    (positive -- "I regret not drawing")
regrets[12] = -0.6534    (negative -- "I regret playing Shuffle")
regrets[44] = +0.3267    (positive -- "I regret not playing Nope")
```

If these were the only data point, regret matching would produce:

```
After clamping negatives:  R+ = [0.3267, 0.0, 0.3267]
Sum = 0.6534

P(Draw)     = 0.3267 / 0.6534 = 0.50
P(Shuffle)  = 0.0    / 0.6534 = 0.00
P(Nope)     = 0.3267 / 0.6534 = 0.50
```

The agent would completely stop playing Shuffle and split evenly between
Draw and Nope. But this is based on a single game — the AdvantageNetwork
smooths across many games, so the actual shift is gentler. The network might
predict regrets of `[+0.1, -0.2, +0.15]` — still favoring the alternatives,
but less dramatically.

**After hundreds of iterations,** the accumulated regrets for states like
`obs_A` reflect the *average* outcome of each action across many games. If
Shuffle turns out to be good in some situations (e.g., when the Exploding
Kitten is near the top of the deck), its regret accumulates positive
contributions from those wins, partially offsetting the negative contributions
from losses. The strategy converges toward one that is difficult for any
opponent to exploit.

### Convergence: Why the Average Strategy Matters

Over thousands of iterations, the regret-matched strategy may oscillate — one
batch of games teaches "play aggressively," the next teaches "play
conservatively." But CFR theory guarantees that the **average strategy** (what
the StrategyNetwork tracks) converges to a Nash equilibrium.

In Exploding Kittens terms: the agent might alternate between "always Nope
aggressively" and "save Nope for critical moments." Neither extreme is
optimal. But the average — "Nope sometimes, hold back sometimes" — is a
mixed strategy that no opponent can reliably exploit.

This is fundamentally different from PPO or GRPO, which converge to a **best
response** against the current opponent. A best response can be exploited if
the opponent adapts. A Nash equilibrium cannot.

---

## DREAM vs Policy Gradient Methods

DREAM and policy-gradient methods (PPO, GRPO, DPO) approach the same problem
from fundamentally different angles.

**Scenario:** The agent plays a 5-step game and loses.

| Step | Action | Was it a good move? |
|------|--------|---------------------|
| 0 | See The Future | Good — checked the deck |
| 1 | Skip | Good — avoided an EK on top |
| 2 | Play Nope (wasted) | Bad — Noped an irrelevant Favor |
| 3 | Draw | Forced (only legal action) |
| 4 | Draw (EK!) | Forced (only legal action) |

**PPO:** Assigns different advantages per step. Steps 0-1 get mild negative
advantages, step 2 gets heavy blame, steps 3-4 get the most blame. Smart
moves are somewhat protected by the value function.

**GRPO:** Assigns the same advantage to all steps based on how this game
compared to the group. All five steps get the same negative advantage, around
-0.875.

**DREAM:** Computes **regrets** for each step independently:

```
Step 0 (See The Future): regret[STF] = negative (took it, lost)
                         regret[alternatives] = positive (wish I'd tried them)

Step 2 (Nope wasted):   regret[Nope] = negative (took it, lost)
                         regret[alternatives] = positive (wish I'd tried them)
```

At first glance, DREAM makes the same mistake as GRPO — penalizing See The
Future along with the wasteful Nope. But there is a crucial difference:
**regrets accumulate additively across games**.

After this losing game, the regret for "See The Future in this state" goes
down. But in the *next* game where the agent uses See The Future and *wins*,
the regret goes back up. Over many games:

- See The Future: regret accumulates to a **positive** value (it helps more
  often than it hurts).
- Wasteful Nope: regret accumulates to a **negative** value (it hurts more
  often than it helps).

Regret matching then allocates probability proportional to positive
regrets — See The Future gets high probability, wasteful Nope gets zero
probability (negative regret is clamped to zero).

**The key advantage of DREAM:** Unlike PPO and GRPO (which try to maximize
reward), DREAM minimizes *regret*. The distinction matters in adversarial
games:

- A reward-maximizing agent can be **exploited** if the opponent learns its
  strategy.
- A regret-minimizing agent converges to a **Nash equilibrium** — a strategy
  that no opponent can exploit, regardless of what they do.

| | PPO | GRPO | DPO | DREAM |
|---|---|---|---|---|
| Objective | Maximize reward | Maximize reward (group) | Match preferences | Minimize regret |
| Credit assignment | Per-step (GAE) | Per-trajectory | Per-trajectory-pair | Per-step (regret) |
| Converges to | Best response | Best response (group) | Winner-imitating policy | Nash equilibrium |
| Can be exploited? | Yes (fixed strategy) | Yes (fixed strategy) | Yes (fixed strategy) | No (equilibrium) |
| Theoretical guarantee | Local convergence | Local convergence | Consistency | Convergence to NE in 2p zero-sum |
| Best for | Fast learning with shaped rewards | Outcome-driven episodic games | Games with clear winners | Adversarial games with bluffing |

---

## Inference

At inference time (actual game play), the DREAM agent uses only the
**AdvantageNetwork** and regret matching:

```python
obs_t    = torch.FloatTensor(obs).unsqueeze(0)       # (1, 512)
mask_t   = torch.FloatTensor(action_mask).unsqueeze(0) # (1, 186)

regrets  = advantage_net(obs_t).squeeze(0)            # (186,)
regrets  = regrets * mask_t.squeeze(0)                # mask illegal
positive = torch.clamp(regrets, min=0)                # zero negatives
total    = positive.sum()

if total > 0:
    probs = positive / total
else:
    probs = mask_t.squeeze(0) / mask_t.sum()          # uniform fallback

action = Categorical(probs).sample()
```

The StrategyNetwork is **not** used at inference time. Its purpose is solely
to track the *average* strategy across all training iterations (which is the
quantity that converges to Nash equilibrium). It could be used for final
deployment if one wanted the converged equilibrium strategy directly, but the
current implementation uses regret matching at inference.

---

## Hyperparameters

| Parameter          | Default   | Description                                                     |
|--------------------|-----------|-----------------------------------------------------------------|
| `obs_dim`          | 512       | Dimensionality of the observation vector                        |
| `num_actions`      | 186       | Total number of discrete actions in the game                    |
| `d_model`          | 256       | Hidden dimension of the Transformer backbone                    |
| `nhead`            | 4         | Number of attention heads in the Transformer                    |
| `num_layers`       | 2         | Number of Transformer encoder layers                            |
| `num_segments`     | 8         | Number of segments the observation is split into (512/8 = 64)   |
| `dropout`          | 0.1       | Dropout rate in the Transformer                                 |
| `lr`               | 1e-3      | Learning rate for both Adam optimizers                           |
| `buffer_capacity`  | 100,000   | Maximum size of each ReservoirBuffer                            |
| `batch_size`       | 64        | Mini-batch size for network updates                             |
| `min_buffer_size`  | 128       | Minimum buffer occupancy before training begins                 |
| `discount`         | 0.99      | Discount factor for counterfactual value (`0.99^steps_remaining`) |
| `grad_clip`        | 1.0       | Maximum gradient norm (applied to both networks)                |
| `device`           | `"cpu"`   | PyTorch device (`"cpu"` or `"cuda"`)                            |

---

## Strengths and Weaknesses

### Strengths

- **Theoretical grounding.** CFR has formal convergence guarantees to Nash
  equilibrium in two-player zero-sum games. While neural approximation
  weakens these guarantees, the underlying principle remains sound.

- **Robust against adversarial opponents.** Unlike reward-maximizing agents
  (PPO, DQN) that can be exploited by an adversary who learns their policy,
  CFR-based agents converge to an unexploitable strategy. This is especially
  valuable in Exploding Kittens where opponents can bluff and deceive.

- **Handles imperfect information naturally.** CFR was designed for
  imperfect-information games. It reasons about information sets (what the
  agent knows) rather than true game states.

- **No opponent modeling required.** The strategy converges regardless of
  what the opponent does. There is no need to predict or model the opponent's
  behavior.

- **Separate advantage and strategy networks.** Decoupling regret prediction
  from strategy representation allows each network to specialize and avoids
  interference between the two learning objectives.

- **Reservoir sampling.** Ensures uniform coverage of the entire training
  history, which aligns with CFR's requirement that regrets be accumulated
  over all iterations.

### Weaknesses

- **Sample efficiency.** CFR-based methods typically require many iterations
  to converge. Each iteration produces only one episode of data, and the
  regret estimates from a single trajectory are high-variance.

- **Approximate convergence only.** Neural function approximation means the
  regrets stored in the network are imprecise. This can cause oscillation or
  failure to converge in complex games.

- **Simplified counterfactual estimation.** The implementation uses a
  baseline approximation (`counterfactual_value / num_legal_actions`) rather
  than true counterfactual values, which would require re-playing the game
  under alternative actions. This is a practical compromise that introduces
  bias.

- **Single-player perspective.** The current implementation only tracks
  regrets for player 0. In a full CFR implementation, regrets would be
  tracked for all players simultaneously.

- **No external sampling or pruning.** Advanced CFR variants (Monte Carlo
  CFR with external sampling, regret-based pruning) are not implemented,
  which limits scalability.

- **Large action space.** With 186 possible actions, the regret vector is
  sparse (most actions are illegal at any given state). The network must
  learn to produce meaningful regrets despite this sparsity.

---

## Code Reference

All source code lives under `src/agents/`:

| File                          | Contents                                                  |
|-------------------------------|-----------------------------------------------------------|
| `src/agents/dream_agent.py`   | `DREAMAgent`, `AdvantageNetwork`, `StrategyNetwork`, `ReservoirBuffer` |
| `src/agents/networks.py`      | `TransformerBackbone` (shared backbone architecture)       |
| `src/agents/base_agent.py`    | `BaseAgent` (abstract interface all agents implement)      |

### Key methods in `DREAMAgent`

| Method               | Purpose                                                         |
|----------------------|-----------------------------------------------------------------|
| `select_action()`    | Regret matching: predict regrets, clamp, normalize, sample      |
| `update()`           | Entry point for training; calls `_process_episode`, trains nets |
| `_process_episode()` | Converts episode trajectory into regret and strategy samples    |
| `_train_advantage_net()` | MSE loss on predicted vs. target regrets (masked)           |
| `_train_strategy_net()`  | Negative log-likelihood loss on taken actions               |
| `save()` / `load()`     | Checkpoint advantage net, strategy net, and iteration count |
