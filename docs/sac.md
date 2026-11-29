# SAC Agent (Soft Actor-Critic, Discrete)

Discrete Soft Actor-Critic for multi-agent Exploding Kittens, with twin
Q-networks, a categorical policy, and auto-tuned entropy temperature.

---

## Intuition

Imagine a seasoned poker player sitting at a high-stakes table.  A purely
greedy player would always raise with strong hands and fold with weak ones --
but the opponents would quickly read that pattern and exploit it.  A skilled
player instead **mixes in bluffs and unexpected plays**, not randomly, but in a
principled way that keeps opponents guessing while still leaning toward
profitable decisions.

SAC formalises exactly this trade-off.  It maximises not only the expected
reward but also the *entropy* (randomness) of the policy.  The agent is
rewarded for winning **and** for remaining unpredictable.  A learnable
"temperature" knob (alpha) controls how much weight the agent places on
staying random versus exploiting known good moves.  Early in training alpha is
high (explore broadly); as the agent gains confidence, alpha shrinks and the
policy sharpens.

In Exploding Kittens, this is exactly the right inductive bias: you want to
play strong cards at the right time, but you also want to remain
unpredictable -- sometimes Defusing early, sometimes Noping when opponents
don't expect it -- so that your opponents cannot build a reliable model of
your behaviour.

---

## Why Discrete SAC?

The original SAC paper (Haarnoja et al., 2018) was designed for **continuous**
action spaces (e.g. robotic joint torques).  It reparameterises a Gaussian
policy and uses the "squashing trick" to bound actions.

Exploding Kittens has a **discrete** action space (186 possible card plays).
The discrete variant, introduced by Christodoulou (2019), makes the following
adaptations:

| Aspect | Continuous SAC | Discrete SAC (this impl.) |
|---|---|---|
| Policy output | Mean + std of Gaussian | Categorical distribution over all actions |
| Q-network output | Single scalar Q(s, a) | Vector of Q-values for **all** actions simultaneously |
| Entropy computation | Differential entropy of Gaussian | Shannon entropy: -sum pi log pi |
| Action selection | Sample from squashed Gaussian | Sample from categorical distribution |
| Reparameterisation | Gaussian reparameterisation trick | Not needed -- use expectation over discrete actions directly |

The discrete formulation is a natural fit because:

1. **All Q-values in one forward pass.** The critic outputs a 186-dim vector,
   so we can compute expectations over actions without looping.
2. **Exact entropy.** Shannon entropy of a categorical is exact, unlike the
   approximation required for continuous distributions.
3. **Action masking.** Illegal actions are masked to probability zero in the
   policy head, which integrates cleanly with the categorical formulation.

---

## Architecture

```
                          SAC Agent
  ================================================================

  ACTOR (policy network)
  ----------------------
  obs (512)
    |
    v
  TransformerBackbone           8 segments of 64 dims
    | segment_proj(64->256)     + learnable positional embeddings
    | 2-layer Transformer       4 heads, GELU, pre-norm
    | mean-pool over 8 tokens
    v
  features (256)
    |
    v
  MaskedPolicyHead              Linear(256 -> 186)
    | apply action mask          illegal actions -> -inf
    | log_softmax
    v
  log pi(a|s) (186)             categorical log-probabilities


  TWIN CRITICS (Q-networks, separate from actor)
  ------------------------------------------------
  obs (512)          obs (512)
    |                  |
    v                  v
  TransformerBackbone  TransformerBackbone     (independent weights)
    |                  |
    v                  v
  features (256)     features (256)
    |                  |
    v                  v
  Linear(256->256)   Linear(256->256)
  GELU               GELU
  Linear(256->186)   Linear(256->186)
    |                  |
    v                  v
  Q1(s, .) (186)     Q2(s, .) (186)          Q-value per action


  TARGET NETWORKS (frozen EMA copies of twin critics)
  ----------------------------------------------------
  Q1_target          Q2_target
  (deep copy of Q1)  (deep copy of Q2)
  Updated via:  target = tau * online + (1-tau) * target   [tau=0.005]
  Gradients:    frozen (requires_grad=False)


  TEMPERATURE
  -----------
  log_alpha  (scalar, learnable parameter, init=0 -> alpha=1.0)
  alpha = exp(log_alpha)
  Optimised to drive policy entropy toward target_entropy.
```

Key points:

- The **actor** and each **critic** have their own independent
  `TransformerBackbone`.  There is no weight sharing between actor and
  critics.
- Each `TransformerBackbone` splits the 512-dim observation into 8 segments
  of 64 dims, projects each to 256 dims, runs 2 layers of multi-head
  self-attention (4 heads, GELU activation, pre-norm), and mean-pools the
  8 output tokens into a single 256-dim feature vector.
- The actor's `MaskedPolicyHead` is a single linear layer (256 -> 186) that
  masks illegal actions to `-inf` before `log_softmax`.
- Each critic's Q-head is a two-layer MLP:
  `Linear(256, 256) -> GELU -> Linear(256, 186)`, outputting one Q-value per
  action.

---

## How It Learns

SAC is **off-policy**: it stores transitions in a replay buffer and samples
random mini-batches for each update.  Each update step has four phases.

### Step 1: Critic Update (Twin Q-networks)

**Goal:** Make Q1 and Q2 accurate estimates of the soft Q-function.

First, compute the **target** using the next-state value:

```
V(s') = sum_a  pi(a|s') * [ Q_min_target(s', a)  -  alpha * log pi(a|s') ]
```

where `Q_min_target = min(Q1_target, Q2_target)` (clipped double-Q to reduce
overestimation).

Then the Bellman target is:

```
y = r + gamma * (1 - done) * V(s')
```

The loss for each critic is the mean squared error between its prediction for
the action actually taken and this target:

```
L_Q1 = MSE( Q1(s, a),  y )
L_Q2 = MSE( Q2(s, a),  y )
```

Each critic is updated with its own optimizer (Adam, lr=3e-4).

**Why twin critics?** Taking the minimum of two independently trained
Q-networks combats the well-known overestimation bias of Q-learning.  If one
network overestimates, the other is unlikely to overestimate the same action
by the same amount.

### Step 2: Actor Update

**Goal:** Push the policy toward actions with high Q-value while maintaining
entropy.

```
L_actor = E_s [ sum_a  pi(a|s) * ( alpha * log pi(a|s)  -  Q_min(s, a) ) ]
```

Expanding the intuition: for each state, the actor considers every legal
action.  It wants to increase probability on actions where `Q_min(s, a)` is
large (high value) and where `log pi(a|s)` is low (not already confident).
The alpha term controls how much it cares about staying entropic.

Note: Q-values are computed with `torch.no_grad()` to stop gradients from
flowing back through the critics during the actor update.

### Step 3: Temperature (alpha) Update

**Goal:** Automatically adjust how much the agent values exploration vs.
exploitation.

```
target_entropy = -log(1 / |A|) * 0.5  =  log(186) * 0.5  ~  2.61

L_alpha = log_alpha * (H(pi) - target_entropy)
```

where `H(pi) = -sum_a pi(a|s) log pi(a|s)` is the current policy entropy.

- If entropy is **below** the target (policy is too deterministic), the loss
  gradient pushes `log_alpha` **up** (increase alpha), which strengthens the
  entropy bonus and encourages more exploration.
- If entropy is **above** the target (policy is too random), the loss gradient
  pushes `log_alpha` **down** (decrease alpha), which weakens the entropy
  bonus and lets the policy sharpen.

The target entropy is set to half the maximum entropy of a uniform
distribution over 186 actions.  This is a heuristic that works well in
practice: the agent should be somewhat stochastic, but not maximally random.

### Step 4: Soft Target Update

**Goal:** Slowly track the online critics with the target critics for stable
Bellman targets.

```
theta_target = tau * theta_online + (1 - tau) * theta_target
```

With `tau = 0.005`, only 0.5% of the online weights bleed into the target
each step.  This is far more stable than periodically hard-copying weights (as
in DQN) because the target changes smoothly.

---

## Loss Function Intuition

SAC's update step orchestrates four components, each tackling a different
question. Think of them as **four advisors** who meet after every batch of
experience.

### Advisor 1: Twin Critics — *"How good was that move, really?"*

```
y = r + gamma * (1 - done) * V(s')
L_Q1 = MSE(Q1(s, a), y)
L_Q2 = MSE(Q2(s, a), y)
```

The critics answer the most basic question in RL: **"If I'm in state s and
play action a, what total (soft) reward can I expect?"**

Both critics are trained to predict the same Bellman target `y`. The twist
is that the target uses the **minimum** of the two *target* critics'
estimates, not the online critics. This double-min prevents a vicious cycle
where an overestimating critic inflates its own training targets, leading to
runaway value estimates.

**Exploding Kittens example:**

The agent played a **Skip card** in a state where the top card was an
Exploding Kitten (revealed by a prior See The Future). Critic Q1 estimates
this Skip was worth 3.0 (smart move, avoided death). Critic Q2 estimates 2.8.
The actual Bellman target (computed from the next state) is 3.2.

Both critics underestimated the value of this defensive play. The MSE loss
pushes Q1 up by (3.0 - 3.2)^2 = 0.04 and Q2 up by (2.8 - 3.2)^2 = 0.16.
Over many such updates, the critics learn that "Skip when you know an EK is
on top" is a high-value move.

**Why two critics instead of one?** Consider what happens with a single
critic. If it overestimates "playing Attack blindly" at Q = 5.0 (the true
value is 2.0), the actor shifts probability toward Attack. The critic then
trains on transitions where Attack was taken — but the target for those
transitions uses the same overestimating critic, so the error persists or
even grows. Twin critics break this feedback loop: the *minimum* of two
independent estimates is far less likely to be overestimated.

### Advisor 2: Actor — *"Which moves should I play more often?"*

```
L_actor = E_s [ sum_a  pi(a|s) * ( alpha * log pi(a|s)  -  Q_min(s, a) ) ]
```

The actor uses the critics' Q-values as a guide to **redistribute probability
across actions**. Unlike PPO (which only learns from actions actually taken),
SAC's actor considers *all* legal actions simultaneously through the critics'
full 186-dim Q-value output.

The loss has two competing forces for each action:

- **`-Q_min(s, a)`**: "Put more probability on high-value actions." This is
  the exploit signal.
- **`alpha * log pi(a|s)`**: "Don't concentrate too much on any single
  action." This is the explore signal.

**Exploding Kittens example:**

In a state where the agent has [Skip, Attack, Nope], the critics say:

- Skip: Q = 2.0 (safe but passive)
- Attack: Q = 3.5 (forces opponent to draw — strong!)
- Nope: Q = 1.0 (no one is playing anything to block)

The actor wants to shift probability toward Attack (highest Q). But if it
goes all-in on Attack (pi = 0.95), it pays a heavy entropy penalty for
ignoring the alternatives. The equilibrium might be pi = [0.25, 0.55, 0.20]
— favoring Attack but keeping some weight on alternatives.

This is strategically smart in Exploding Kittens: if you *always* Attack,
your opponents will start holding Nope cards specifically to counter you. By
sometimes playing Skip or holding back, you remain unpredictable.

### Advisor 3: Alpha (Temperature) — *"Am I exploring enough?"*

```
L_alpha = log_alpha * (H(pi) - target_entropy)
```

Alpha is the **thermostat** that controls the explore-exploit balance. It asks
one question: "Is the policy's entropy (randomness) at the target level?"

| Situation | Entropy vs. target | Alpha adjustment | Effect on actor |
|---|---|---|---|
| Policy too deterministic | H < target | Alpha increases | Stronger entropy bonus, more exploration |
| Policy too random | H > target | Alpha decreases | Weaker entropy bonus, sharper exploitation |
| Just right | H ~ target | Alpha stable | Balanced play |

**Why this matters in Exploding Kittens:**

Early in training, the critics are inaccurate, so Q-values are noisy. Alpha
stays high, keeping the agent exploring. Late in training, the critics have
converged and Q-values clearly show which moves are best. Alpha drops, letting
the policy sharpen — but not *too* sharp, because a predictable strategy in a
card game is an exploitable strategy.

### Advisor 4: Soft Target Update — *"Don't change the goalposts too fast"*

```
theta_target = 0.005 * theta_online + 0.995 * theta_target
```

The target critics provide stable Bellman targets for critic training. If the
targets changed as fast as the online critics, training would be like trying
to hit a moving target — each update would shift the goalposts, and the
critics would chase their own tails.

**Analogy:** Imagine calibrating a scale. You have a "working scale" (online
critic) that you adjust frequently, and a "reference scale" (target critic)
that you adjust very slowly. You calibrate the working scale against the
reference. If you adjusted both at the same rate, you'd have no anchor —
errors could compound. The slow-moving reference provides the stability
needed for the system to converge.

### Putting the Four Together

| Component | Question | Signal | Card game analogy |
|---|---|---|---|
| Twin Critics | "How good was that move?" | Bellman regression (MSE) | "Review each play and estimate its true value" |
| Actor | "Which moves to play more?" | Q-guided probability shift | "Adjust your playbook toward high-value moves" |
| Alpha | "Am I exploring enough?" | Entropy vs. target | "Stay unpredictable enough to prevent opponents from reading you" |
| Soft Target | "Are my targets stable?" | EMA of critic weights | "Update your reference slowly to avoid chasing noise" |

All four run on every training step, using a single mini-batch from the
replay buffer. The order matters: critics first (so the actor has up-to-date
Q-values), then actor (so alpha can measure the resulting entropy), then
alpha, then target update.

---

## Simple Example

Suppose the action space has only 3 actions for clarity, and the current
mini-batch has a single transition:

```
s = [0.1, 0.2, ...]    (some observation)
a = 1                   (action taken was action index 1)
r = +1.0                (reward)
s' = [0.3, 0.4, ...]   (next observation)
done = False
alpha = 0.2
gamma = 0.99
```

Think of this as: the agent was in some game state `s`, played action 1 (say,
a Skip card), got a +1.0 reward (opponent drew an Exploding Kitten!), and
the game continued into state `s'`. Now SAC needs to learn three things from
this single experience: *how good was that action?* (critics), *should I do
it more often?* (actor), and *am I exploring enough?* (alpha).

**What is `gamma`?** The **discount factor** (`gamma = 0.99`) answers: *"How
much do I care about future rewards compared to immediate ones?"*

- `gamma = 1.0` → a reward 100 steps from now is as valuable as one right
  now. Fully far-sighted.
- `gamma = 0.0` → only the immediate reward matters. Completely myopic.
- `gamma = 0.99` → a reward `k` steps ahead is worth `0.99^k` of its face
  value. So 10 steps ahead ≈ 90%, 50 steps ahead ≈ 61%. The agent is very
  far-sighted but gently prefers sooner rewards.

Why discount at all in Exploding Kittens? Two reasons: (1) **mathematical
stability** — without discounting, Q-values can grow unboundedly in long
games; (2) **credit assignment** — a small discount tells the agent "winning
sooner is better," which helps it prioritise moves that lead to faster wins
rather than unnecessarily prolonging the game.

---

### Critic targets (Step 1) — "How good was taking action 1 in state s?"

**The core question:** If the agent is in state `s` and takes action `a = 1`,
what is the total future (soft) reward it can expect? The critics' job is to
answer this question accurately.

**Why do we need the *next* state?** Because the value of taking an action is
not just the immediate reward — it also includes everything that happens
afterwards. We need to estimate "how good is state `s'`?" so we can form:
`value of (s, a) = immediate reward + discounted future value`.

The actor gives probabilities for s':  `pi(.|s') = [0.5, 0.3, 0.2]`
and log-probs:  `log pi(.|s') = [-0.69, -1.20, -1.61]`

The target critics give Q-values for s':

```
Q1_target(s', .) = [2.0, 3.0, 1.0]
Q2_target(s', .) = [2.5, 2.8, 1.2]
Q_min(s', .)     = [2.0, 2.8, 1.0]   (element-wise min)
```

**Why take the element-wise min?** This is the *clipped double-Q* trick.
Q-learning has a well-known tendency to **overestimate** values — if one
network accidentally thinks an action is great, ordinary Q-learning would
happily run with that inflated estimate. By training two independent critics
and always taking the **pessimistic** (lower) estimate, we counteract this
bias. It is like getting two appraisals on a house and using the lower one to
avoid overpaying.

For example, action 1 in s': Q1 says 3.0, Q2 says 2.8. We use 2.8 — the
more conservative estimate. Action 0: Q1 says 2.0, Q2 says 2.5. We use 2.0.

**The soft value of s':**

```
V(s') = 0.5 * (2.0 - 0.2*(-0.69))
      + 0.3 * (2.8 - 0.2*(-1.20))
      + 0.2 * (1.0 - 0.2*(-1.61))

      = 0.5 * 2.138  +  0.3 * 3.04  +  0.2 * 1.322
      = 1.069 + 0.912 + 0.264
      = 2.245
```

**What is this computing?** This is the expected value of the next state,
but with a twist: SAC adds an **entropy bonus**. For each action `a` the
agent might take in `s'`:

- `Q_min(s', a)` = how much reward we expect if we take action `a`
- `-alpha * log pi(a|s')` = a **bonus for being uncertain**. Actions the
  agent is *less sure about* (low probability → very negative log prob)
  get a bigger bonus.

The formula multiplies each `(Q_value + entropy_bonus)` by the probability
of actually picking that action, then sums — it is a weighted average over
all possible futures, where unpredictability is literally rewarded.

Look at action 0: `Q_min = 2.0`, `log pi = -0.69`.
The entropy-adjusted value is `2.0 - 0.2*(-0.69) = 2.0 + 0.138 = 2.138`.
The `+0.138` is a small bonus for the agent not being 100% committed to this
action. It makes SAC gently prefer policies that spread probability around.

**The Bellman target:**

```
y = 1.0 + 0.99 * (1 - 0) * 2.245 = 1.0 + 2.223 = 3.223
```

This reads: *"The true soft Q-value of (s, a=1) should be the immediate
reward (1.0) plus the discounted soft value of where we ended up (2.245
discounted by 0.99)."* The `(1 - done)` factor ensures that if the game
had ended (`done = True`), there would be no future value — just the final
reward.

**The critic loss:**

Suppose `Q1(s, a=1) = 3.0` and `Q2(s, a=1) = 2.8`:

```
L_Q1 = (3.0 - 3.223)^2 = 0.050
L_Q2 = (2.8 - 3.223)^2 = 0.179
```

Both critics **underestimated** the true value (3.223). The MSE gradient
will push Q1 up by a little (it was close: off by 0.223) and Q2 up by more
(it was further off: off by 0.423). Over thousands of such updates, both
critics converge toward accurate Q-value predictions.

**Why MSE and not something else?** MSE is a natural regression loss —
we are teaching each critic to predict a number (the Bellman target). The
squared term means larger errors are penalised more heavily, so the critics
fix their biggest mistakes first.

---

### Actor update (Step 2) — "Should I play action 1 more often?"

**The core question:** Given what the critics have learned about Q-values,
how should the policy redistribute probability across actions to maximise
reward *while staying unpredictable*?

Current policy at s: `pi(.|s) = [0.6, 0.3, 0.1]`, `log pi = [-0.51, -1.20, -2.30]`
Q_min at s: `[2.0, 3.5, 1.0]`

```
L_actor = 0.6 * (0.2*(-0.51) - 2.0)
        + 0.3 * (0.2*(-1.20) - 3.5)
        + 0.1 * (0.2*(-2.30) - 1.0)

        = 0.6 * (-2.102) + 0.3 * (-3.740) + 0.1 * (-1.460)
        = -1.261 - 1.122 - 0.146
        = -2.529
```

**How to read this:** For each action, the term inside the sum is
`pi(a) * (alpha * log pi(a) - Q(a))`. Let's unpack what the two pieces
mean:

- **`-Q(a)`**: The actor wants to *increase* probability on high-Q actions.
  Action 1 has Q = 3.5, so its `(-Q)` term is the most negative: `-3.5`.
  This pulls the policy strongly toward action 1.

- **`alpha * log pi(a)`**: This is the *entropy cost*. Actions the agent is
  already very confident about (high probability → log pi close to 0) have a
  smaller penalty. Actions the agent is uncertain about (low probability →
  very negative log pi) get a bigger penalty. This term *resists* the policy
  collapsing to a single action — it says "yes, action 1 is good, but don't
  put ALL your eggs in that basket."

**Which action "wins"?** Let's look at the per-action contributions:

| Action | `pi` | Q-value | `alpha*log pi` | `alpha*log pi - Q` | `pi * (...)` |
|--------|-------|---------|----------------|---------------------|--------------|
| 0      | 0.6   | 2.0     | -0.102         | -2.102              | -1.261       |
| 1      | 0.3   | 3.5     | -0.240         | -3.740              | -1.122       |
| 2      | 0.1   | 1.0     | -0.460         | -1.460              | -0.146       |

Action 1 has the most negative `(alpha*log pi - Q)` value at `-3.740`,
meaning it has the strongest "pull." Even though it currently only gets 30%
of the probability mass, the gradient will shift probability *toward* it.
Action 0 gets 60% of the probability but its Q-value is only 2.0 — the
gradient will *reduce* its share. Action 2 has both low Q and low probability,
so it contributes the least to the loss.

**Why is the total loss negative?** We *minimise* the loss. More negative =
better. A policy that puts all probability on the highest-Q action would have
the most negative loss (ignoring entropy). But the `alpha * log pi` term
prevents full collapse — there is a sweet spot where the policy is *mostly*
on the best action but keeps some weight on alternatives.

**Contrast with PPO:** In PPO, the policy update uses advantages from
*actual trajectories* (on-policy). In SAC, the actor never looks at what
action was actually taken — it evaluates *all* actions through the critic
and reshuffles probability accordingly. This is why SAC is off-policy: it
can learn from anyone's experience, not just its own recent games.

---

### Alpha update (Step 3) — "Am I exploring enough?"

**The core question:** The entropy temperature `alpha` controls the
explore-exploit balance. Is the policy currently too random or too
deterministic?

```
H(pi) = -(0.6*(-0.51) + 0.3*(-1.20) + 0.1*(-2.30))
       = -(- 0.306 - 0.360 - 0.230)
       = 0.896

target_entropy = -log(1/3) * 0.5 = 1.099 * 0.5 = 0.549

L_alpha = log(0.2) * (0.896 - 0.549) = (-1.609) * 0.347 = -0.558
```

**What is entropy?** It measures how "spread out" the policy is:

- If the agent always plays the same action (`pi = [1, 0, 0]`),
  entropy = 0. Completely predictable.
- If the agent is perfectly uniform (`pi = [0.33, 0.33, 0.33]`),
  entropy = log(3) = 1.099. Maximum unpredictability for 3 actions.

Our policy `[0.6, 0.3, 0.1]` has entropy **0.896** — it is somewhat
concentrated on action 0, but still spreads probability across all actions.

**What is the target entropy?** It is half the maximum entropy:
`0.5 * log(3) = 0.549`. This is a design choice: we want the agent to be
*somewhat* stochastic (good for bluffing in Exploding Kittens) but not
maximally random (that would be pure chaos).

**The feedback loop:** Compare current entropy to the target:

| Situation | `H(pi) vs target` | What happens | Why |
|-----------|-------------------|--------------|-----|
| Entropy too low | `H < target` | `(H - target) < 0` → gradient increases `alpha` | Policy is too deterministic; crank up the entropy bonus to force exploration |
| Entropy too high | `H > target` | `(H - target) > 0` → gradient decreases `alpha` | Policy is too random; dial down the entropy bonus to let it sharpen |
| Entropy just right | `H ≈ target` | Loss ≈ 0, alpha stays put | The exploration level is on target |

In our example: entropy (0.896) > target (0.549), so the policy is **more
random than it needs to be**. The gradient will decrease `alpha` from 0.2
toward a smaller value. With a smaller alpha, the `alpha * log pi` term in
the actor loss becomes weaker, so the actor is freer to concentrate
probability on the best action.

**Why auto-tune instead of fixing alpha?** Because the right amount of
exploration changes over the course of training:

- **Early game:** The critics are inaccurate, Q-values are noisy. High
  entropy is good — explore broadly to discover which actions are actually
  valuable.
- **Late game:** The critics have converged, Q-values are reliable. The
  agent should sharpen its policy and exploit its knowledge, but keep
  *just enough* stochasticity to be unpredictable against opponents.

A fixed alpha cannot handle both regimes. Auto-tuning lets alpha **start
high and decay naturally** as the policy matures — no manual schedule
needed.

**Think of alpha as a thermostat:** you set the desired "temperature"
(target entropy), and the system automatically adjusts the heating/cooling
(alpha) to maintain it. Too cold (too deterministic)? Turn up the heat.
Too hot (too random)? Let it cool down.

---

## The Entropy Temperature (alpha)

Alpha is arguably the most important hyperparameter in SAC, and the whole
point of "auto-tuning" is to avoid having to set it manually.

### What alpha does

The SAC objective is:

```
J(pi) = E [ sum_t  gamma^t * ( r_t  +  alpha * H(pi(.|s_t)) ) ]
```

- **alpha = 0:** Pure reward maximisation (no exploration bonus).  The agent
  collapses to the greedy policy as fast as possible.
- **alpha large:** The entropy bonus dominates.  The agent acts nearly
  uniformly at random regardless of Q-values.
- **alpha just right:** The agent explores enough to discover good strategies
  but exploits enough to win.

### How auto-tuning works

Rather than picking a fixed alpha, SAC learns it by maintaining a
**constraint**:

> "Keep the policy entropy at least as high as `target_entropy`."

This is formulated as a dual optimisation.  `log_alpha` is a learnable scalar
with its own Adam optimizer (lr=3e-4).  The loss:

```
L_alpha = log_alpha * (H(pi) - target_entropy)
```

drives alpha up when the policy is too sharp and down when the policy is too
random.

### Target entropy

In this implementation:

```python
self.target_entropy = -np.log(1.0 / num_actions) * 0.5
                    =  np.log(186) * 0.5
                    ~  2.61
```

This is half the entropy of a uniform distribution over 186 actions (maximum
entropy ~ 5.23).  The 0.5 multiplier is a heuristic: the agent should be
somewhat stochastic but not maximally random.

### Practical behaviour during training

| Training phase | Typical alpha | Policy behaviour |
|---|---|---|
| Early (random weights) | ~1.0 (initial) | Exploring broadly, entropy is naturally high |
| Mid-training | 0.1 - 0.5 | Starting to prefer good actions, still mixing |
| Late-training | 0.01 - 0.1 | Confident strategy with some deliberate bluffing |

---

## SAC vs On-Policy Methods

SAC and PPO represent two fundamentally different approaches to learning in
Exploding Kittens. The core difference comes down to **data reuse**.

### The Data Reuse Gap

- **PPO (on-policy):** Collects a batch of games, updates the policy,
  **throws away the data**. The next update requires fresh games played with
  the new policy.
- **SAC (off-policy):** Stores every transition in a replay buffer and
  **reuses them repeatedly**. A single game contributes to dozens of future
  gradient updates.

### Side-by-Side Comparison

| Aspect | PPO (on-policy) | SAC (off-policy) |
|---|---|---|
| Data efficiency | Low — each transition used ~4 times (PPO epochs) then discarded | High — each transition reused until overwritten (~100k buffer) |
| Learning from past mistakes | Only from recent games | From any stored game, even thousands of steps old |
| Policy lag risk | None — always learning from current policy's data | Moderate — buffer contains data from old policies |
| Memory usage | Small (4096-step rollout buffer) | Large (100k-transition replay buffer) |
| Opponent adaptation | Fast (only recent data, no stale habits) | Slower (old data may reflect outdated opponent strategies) |
| Exploration | Entropy bonus only | Entropy bonus + alpha auto-tuning + stochastic policy |
| Credit assignment | Per-step advantages (GAE) | Per-transition Q-values |
| Number of networks | 1 backbone + 2 heads (actor, critic) | 3 backbones + 5 heads (actor, 2 critics, 2 targets) |

### Concrete Example of the Data Efficiency Gap

Suppose the agent plays a game where it discovers that using **See The
Future before drawing** is a strong strategy. In that game, this move
happens at step 7.

- **PPO:** This discovery contributes to at most 4 gradient updates (4 PPO
  epochs). Then the rollout buffer is cleared and the transition is gone
  forever. The agent must rediscover this pattern in future games for it
  to stick.
- **SAC:** This transition is stored in the replay buffer and can be sampled
  in hundreds of future mini-batches. Every time it is sampled, the critics'
  estimate of "See The Future before drawing" gets refined, and the actor
  shifts probability accordingly. The learning compounds.

### Where PPO Wins

When the opponent changes strategy (e.g., starts playing more Nope cards to
counter Attacks), PPO adapts immediately -- its next batch of games reflects
the new opponent behavior. SAC's replay buffer still contains 100,000
transitions from the old opponent, which can slow adaptation.

In practice, SAC's data efficiency often wins for learning basic strategy,
but PPO's freshness can be an advantage in rapidly evolving self-play
dynamics.

### Why SAC's Entropy Bonus is Different from PPO's

Both PPO and SAC have entropy bonuses, but they work very differently:

- **PPO:** Fixed coefficient (0.01) in the loss function. The bonus is always
  the same strength, regardless of how well the agent is playing. This is a
  simple heuristic.

- **SAC:** Adaptive temperature (alpha) that auto-tunes to maintain a target
  entropy level. Early in training, alpha is high (explore broadly). Late in
  training, alpha drops (exploit knowledge, but keep some unpredictability).
  The target entropy is half the maximum, which means the agent is always
  somewhat stochastic -- a genuine strategic advantage in card games where
  opponents can learn your patterns.

In Exploding Kittens, this distinction matters. PPO's fixed entropy bonus
might be too high late in training (making the agent too random when it
should be exploiting) or too low early on (not exploring enough). SAC's
auto-tuned alpha handles both regimes automatically.

---

## Inference

At inference time (the `select_action` method):

1. Receive observation `obs` (512-dim) and `action_mask` (186-dim binary).
2. Forward pass through actor backbone: `features = actor_backbone(obs)`.
3. Forward pass through policy head with mask: `log_probs = actor_head(features, mask)`.
4. Convert to probabilities: `probs = exp(log_probs)`.
5. Clamp and re-normalise for numerical safety.
6. **Sample** from `Categorical(probs)` -- the agent is stochastic even at
   test time (entropy is part of the objective).
7. Return the sampled action index.

If no legal actions exist (`action_mask.sum() == 0`), the agent falls back to
action 0 (draw) as a safety measure.

Note: unlike PPO or DQN, SAC does **not** switch to argmax at test time.  The
stochasticity is a feature, not a bug -- it prevents opponents from predicting
the agent's moves.

---

## Hyperparameters

| Parameter | Default | Description |
|---|---|---|
| `lr` | 3e-4 | Learning rate for actor and critic optimizers (Adam) |
| `alpha_lr` | 3e-4 | Learning rate for temperature optimizer (Adam) |
| `gamma` | 0.99 | Discount factor for future rewards |
| `tau` | 0.005 | Soft target update rate (EMA coefficient) |
| `batch_size` | 64 | Mini-batch size sampled from replay buffer |
| `buffer_capacity` | 100,000 | Maximum replay buffer size (circular buffer) |
| `min_buffer_size` | 256 | Minimum transitions before training begins |
| `d_model` | 256 | Transformer hidden dimension and Q-head width |
| `target_entropy` | log(186) * 0.5 ~ 2.61 | Entropy target for alpha auto-tuning |
| `obs_dim` | 512 | Observation vector dimension |
| `num_actions` | 186 | Size of the discrete action space |

### Transformer backbone (per network)

| Parameter | Value | Description |
|---|---|---|
| `num_segments` | 8 | Observation split into 8 chunks of 64 |
| `nhead` | 4 | Multi-head attention heads |
| `num_layers` | 2 | Transformer encoder layers |
| `dim_feedforward` | 1024 | Feed-forward hidden dim (4 * d_model) |
| `dropout` | 0.1 | Dropout rate in transformer layers |

---

## Strengths and Weaknesses

### Strengths

- **Sample efficient.** Off-policy learning with a replay buffer means every
  transition can be reused many times, unlike PPO which discards data after
  each update.

- **Stable training.** Twin critics + soft target updates + auto-tuned
  temperature give three layers of stability compared to naive policy gradient.

- **Built-in exploration.** The entropy bonus means the agent explores
  systematically without needing epsilon-greedy schedules or manual noise
  injection.

- **Robust to hyperparameters.** Alpha auto-tuning removes the most sensitive
  knob.  The remaining hyperparameters (lr, tau, gamma) are well-understood
  and rarely need aggressive tuning.

- **Strategic unpredictability.** In adversarial games like Exploding Kittens,
  a stochastic policy is genuinely better than a deterministic one because
  opponents cannot exploit a fixed strategy.

### Weaknesses

- **Memory cost.** The replay buffer stores 100k full transitions (each with
  two 512-dim observations and two 186-dim masks).  This is significant
  compared to on-policy methods.

- **Five networks.** Actor backbone + actor head + two critics + two target
  critics = a lot of parameters.  Each critic has its own full
  `TransformerBackbone`, so the total parameter count is roughly 3x that of
  a single actor-critic model.

- **Sensitive to stale data.** If the environment distribution shifts (e.g.
  opponent strategy changes), the replay buffer contains old data from a
  different distribution.  This can slow adaptation compared to on-policy
  methods.

- **Discrete adaptation is approximate.** The original continuous SAC has
  elegant theoretical guarantees via the reparameterisation trick.  The
  discrete version loses some of these guarantees, though it works well
  empirically.

- **Action masking adds complexity.** Ensuring that illegal actions are
  properly masked in both the actor (log-probs) and the soft value
  computation (next-state expectations) requires careful implementation to
  avoid NaN or incorrect gradient flow.

---

## Code Reference

| Component | File | Class/Function |
|---|---|---|
| SAC agent | `src/agents/sac_agent.py` | `SACAgent` |
| Q-network | `src/agents/sac_agent.py` | `QNetwork` |
| Transformer backbone | `src/agents/networks.py` | `TransformerBackbone` |
| Masked policy head | `src/agents/networks.py` | `MaskedPolicyHead` |
| Replay buffer | `src/training/replay_buffer.py` | `ReplayBuffer` |
| Base agent interface | `src/agents/base_agent.py` | `BaseAgent` |

### Key methods

- **`SACAgent.select_action(obs, action_mask) -> int`** -- Forward pass through
  actor, sample from categorical distribution.
- **`SACAgent.store_transition(next_obs, reward, done, next_mask)`** -- Push
  one transition into the replay buffer.
- **`SACAgent.update(**kwargs) -> dict`** -- Sample a batch, run all four
  update phases, return loss metrics.
- **`SACAgent._update_step(batch) -> dict`** -- The core training logic:
  critic loss, actor loss, alpha loss, soft target update.
- **`SACAgent._soft_update(source, target)`** -- EMA update of target network
  parameters.
- **`SACAgent.save(path)` / `SACAgent.load(path)`** -- Checkpoint the actor,
  critics, and log_alpha.
