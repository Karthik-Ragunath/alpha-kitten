# Phase 1 SAC Training: the Full Loop, With Shapes

Companion to `docs/phase2-league-training-loops.md`, which does the same for
the two Phase-2 league algorithms. This one covers discrete SAC as it runs in
Phase 1 self-play.

SAC is the odd one out in our five specialists. PPO, GRPO, DPO and DREAM all
learn from games they just played. SAC learns mostly from games it played
thousands of episodes ago. Everything else about it follows from that.

Concrete numbers throughout, from `configs/sac.yaml` and
`src/agents/sac_agent.py`:

```
obs_dim      512      observation vector
num_actions  186      flat action space
d_model      256      transformer backbone width
batch_size    64      replay samples per gradient step
buffer_cap   100000   transitions held
min_buffer   256      updates start once the buffer has this many
gamma       0.99      discount
tau        0.005      soft target update rate
lr          3e-4      actor, both critics, and alpha
```

---

## Part 0: the three things that make SAC different

**1. Off-policy with a replay buffer.** PPO and GRPO throw their data away
after one update, because the moment the weights change the data is stale.
SAC keeps 100,000 transitions and reuses them. A single good game can be
sampled into hundreds of later gradient steps.

**2. Maximum entropy.** SAC does not maximize reward. It maximizes
`reward + alpha * entropy`. Staying unpredictable is written into the
objective, not bolted on as a bonus. `alpha` is itself learned.

**3. Twin critics with target networks.** Two Q-networks, and the smaller of
the two is always used. That is a deliberate pessimism bias to stop the
critic talking itself into fantasy values.

---

## Part 1: Collection, one episode

Identical to the other Phase-1 agents. The learner is always seat P0; the
opponent is a historical snapshot of itself or the random filler.

```python
# SelfPlayManager.collect_episode  (src/training/self_play.py)

env = ExplodingKittensEnv(num_players=2, max_turns=500, seed=episode)
trajectory = []

while not done:
    obs    = env.observe(current_player)   # (512,)   float32
    mask   = env.action_mask(current_player)  # (186,) float32, 1 = legal
    action = agents[current_player].select_action(obs, mask)   # int in [0, 186)
    env.step(action)
    trajectory.append({
        "player_idx": current_player,       # 0 = learner, 1 = opponent
        "obs": obs, "action_mask": mask,
        "action": action, "reward": r,
    })

# one 2-player base game: ~59 steps total, of which the LEARNER made ~30
# (measured on the live run: avg 58.6 steps/game)
```

Note what is *not* here: no value estimate, no `log_prob` stamped at play
time. PPO and GRPO must record those because their updates compare the new
policy against the policy that actually acted. SAC never makes that
comparison, so it does not need them. That is what "off-policy" buys.

---

## Part 2: the replay buffer

After the episode, only the learner's moves are stored, as 7-tuples:

```python
# SACAgent._store_episode
learner_steps = [s for s in trajectory if s["player_idx"] == 0]   # ~30 steps

for i, step in enumerate(learner_steps):
    done      = (i == len(learner_steps) - 1)
    next_step = learner_steps[i+1] if i+1 < len(learner_steps) else step

    buffer.add(
        obs              = step["obs"],              # (512,)
        action           = step["action"],           # int
        reward           = step["reward"],           # float
        next_obs         = next_step["obs"],         # (512,)
        done             = done,                     # bool
        action_mask      = step["action_mask"],      # (186,)
        next_action_mask = next_step["action_mask"], # (186,)
    )
```

Two details worth pausing on.

**`next_obs` skips the opponent's turn.** `learner_steps[i+1]` is the
learner's *next own move*, which in a 2-player game is after the opponent has
acted. So one SAC "transition" spans a full round trip. The opponent's reply
is folded into the environment dynamics, which is exactly the assumption that
later makes SAC a poor fit for league training (see Part 6).

**`next_action_mask` is stored too.** Required: the critic has to evaluate
`V(s')`, and in a masked action space that means knowing which actions were
legal at `s'`. Forget this and the critic prices moves that could never be
played.

The buffer is a `deque(maxlen=100000)`. At ~30 transitions per episode it
fills after about **3,300 episodes** and from then on holds a rolling window
of roughly the last 3,300 games.

---

## Part 3: how many updates per episode

```python
# SACAgent.update
num_new = len([s for s in trajectory if s["player_idx"] == 0])   # ~30

for _ in range(num_new):
    batch   = replay_buffer.sample(64)   # uniform, WITHOUT replacement
    metrics = self._update_step(batch)
```

**One gradient step per learner move, every episode.** That is the single most
important number in this document:

```
~30 update steps per episode
 x 3 networks with their own backward pass (q1, q2, actor) + alpha
 = ~120 backward passes per episode
```

Compare: PPO in Phase 1 does a handful of epochs over one episode's data.
This is why SAC is both the most sample-efficient agent we have and by far
the slowest in wall clock. On the live run, SAC reached 51k episodes in the
time PPO reached 222k, a **4.4x** slowdown.

---

## Part 4: one update step, with every shape

`_update_step(batch)`. All shapes below are exact. `B = 64`, `A = 186`.

### The batch

```python
obs         (64, 512)   float32    states
actions     (64,)       int64      which action was taken, in [0, 186)
rewards     (64,)       float32    +1 win / -1 loss / 0 otherwise
next_obs    (64, 512)   float32    the learner's NEXT own state
dones       (64,)       float32    1.0 on the final learner move
masks       (64, 186)   float32    legal actions at obs
next_masks  (64, 186)   float32    legal actions at next_obs
```

These 64 rows come from 64 *different games*, played at 64 *different times*
in training. Nothing in the batch is contemporaneous. That is the whole point.

### Step 1: the critic's target (no gradient)

```python
with torch.no_grad():
    next_features  = actor_backbone(next_obs)        # (64, 256)
    next_log_probs = actor_head(next_features, next_masks)   # (64, 186)
                                                     # illegal -> -inf -> exp 0
    next_probs     = next_log_probs.exp().clamp(min=1e-8)    # (64, 186)

    q1_next = q1_target(next_obs)                    # (64, 186)
    q2_next = q2_target(next_obs)                    # (64, 186)
    q_next  = torch.min(q1_next, q2_next)            # (64, 186)   pessimism

    # V(s') = sum_a pi(a|s') * [ Q(s',a) - alpha * log pi(a|s') ]
    v_next = (next_probs * (q_next - alpha * next_log_probs)).sum(dim=-1)
    #        (64, 186)   *  (64, 186)                   -> sum over A -> (64,)

    target = rewards + gamma * (1 - dones) * v_next   # (64,)
```

**This is the discrete-SAC trick** (Christodoulou 2019). In continuous SAC you
cannot enumerate the actions, so you sample one and take a single-sample
estimate of the expectation. Here there are only 186 actions, so the sum over
`a` is computed **exactly**. No sampling noise in the critic target at all.
That alone is a large part of why discrete SAC is so sample-efficient.

The `- alpha * log pi` term is the entropy bonus living inside the value
function: a state is worth more if the policy still has options there.

A worked row. Suppose at `s'` only 3 actions are legal, the min-critic says
`Q = [0.8, 0.2, -0.5]`, the policy says `pi = [0.6, 0.3, 0.1]`, and
`alpha = 0.02`:

```
log pi      = [-0.51, -1.20, -2.30]
Q - a*logpi = [0.810,  0.224, -0.454]
V(s')       = 0.6*0.810 + 0.3*0.224 + 0.1*(-0.454) = 0.509
target      = 0 + 0.99 * 1 * 0.509 = 0.504          (non-terminal, r=0)
```

### Step 2: critic losses

```python
q1_vals = q1(obs).gather(1, actions.unsqueeze(1)).squeeze(1)   # (64, 186) -> (64,)
q2_vals = q2(obs).gather(1, actions.unsqueeze(1)).squeeze(1)   # (64,)

q1_loss = F.mse_loss(q1_vals, target)   # scalar
q2_loss = F.mse_loss(q2_vals, target)   # scalar
```

`gather` picks out the Q-value of the action actually taken. The network
predicted all 186; only one is trained per row, because only one has a target.

Both critics regress on the **same** target but start from different random
inits and see gradients in a different order, so they disagree, and `min`
exploits that disagreement as a pessimism signal.

### Step 3: actor loss

```python
features  = actor_backbone(obs)              # (64, 256)
log_probs = actor_head(features, masks)      # (64, 186)
probs     = log_probs.exp().clamp(min=1e-8)  # (64, 186)

with torch.no_grad():
    q_pi = torch.min(q1(obs), q2(obs))       # (64, 186)   LIVE critics, not targets

actor_loss = (probs * (alpha * log_probs - q_pi)).sum(dim=-1).mean()
#             (64,186) * (64,186)              -> sum over A -> (64,) -> scalar
```

Read it as: **minimize** `E_a[alpha * log pi(a) - Q(a)]`, i.e. **maximize**
`E_a[Q(a)] + alpha * H(pi)`. Push probability toward high-Q actions, but pay
a price for becoming deterministic.

Again the expectation over 186 actions is exact, not sampled. Contrast PPO,
whose policy loss only ever touches the single action that was played:

```
PPO  :  ratio * advantage          <- one action per row gets a gradient
SAC  :  sum over ALL 186 actions   <- every legal action gets a gradient
```

That is the second big sample-efficiency lever, and it only exists because the
action space is discrete and small.

### Step 4: auto-tuned temperature

```python
with torch.no_grad():
    entropy = -(probs_det * log_probs_det).sum(dim=-1).mean()   # scalar

    num_legal       = masks.sum(dim=-1)                   # (64,)  e.g. 4..30
    max_entropy     = torch.log(num_legal.clamp(min=1.0)) # (64,)  log of legal count
    target_entropy  = (max_entropy * 0.5).mean()          # scalar

alpha_loss = log_alpha * (entropy - target_entropy).detach()
```

Our target entropy is **dynamic**: half the entropy of a uniform policy over
whatever is legal in that state. That matters a lot here, because legal-action
counts in Exploding Kittens swing from 1 (empty hand, only DRAW) to ~30 (full
hand, many targets). A fixed target would demand the same randomness in a
forced move as in a wide-open one.

The sign does the obvious thing: too deterministic (`entropy < target`) pushes
`log_alpha` up, raising the entropy price; too random pushes it down.

### Step 5: soft target update

```python
for sp, tp in zip(q1.parameters(), q1_target.parameters()):
    tp.data.copy_(0.005 * sp.data + 0.995 * tp.data)
# same for q2
```

The targets crawl toward the live critics at 0.5% per step. With ~30 steps per
episode the target network is effectively an exponential average over roughly
the last 200 gradient steps, about 7 episodes. Slow enough to stop the critic
chasing its own tail, fast enough to keep up.

---

## Part 5: the whole thing in one block

```python
# ===== per episode =====================================================
trajectory    = collect_episode(learner, opponent)     # ~59 env steps
learner_steps = [s for s in trajectory if s.player_idx == 0]   # ~30

for step in learner_steps:
    buffer.add(obs, action, reward, next_obs, done, mask, next_mask)
# buffer: deque(maxlen=100_000), full after ~3,300 episodes

for _ in range(len(learner_steps)):        # ~30 gradient steps per episode
    batch = buffer.sample(64)              # 64 rows from 64 different games

    # --- critic target (no grad) --------------------------------------
    v_next = SUM_over_186( pi(a|s') * [min(Q1t,Q2t)(s',a) - alpha*log pi(a|s')] )
    target = r + 0.99 * (1-done) * v_next                       # (64,)

    # --- critics ------------------------------------------------------
    q1_loss = MSE(Q1(s)[a_taken], target);  step(q1_opt)        # (64,)
    q2_loss = MSE(Q2(s)[a_taken], target);  step(q2_opt)

    # --- actor --------------------------------------------------------
    actor_loss = MEAN_over_64( SUM_over_186(
                     pi(a|s) * [alpha*log pi(a|s) - min(Q1,Q2)(s,a)] ) )
    step(actor_opt)

    # --- temperature --------------------------------------------------
    target_H   = mean(0.5 * log(num_legal_actions))
    alpha_loss = log_alpha * (H(pi) - target_H)
    step(alpha_opt)

    # --- targets ------------------------------------------------------
    q1_target <- 0.005*q1 + 0.995*q1_target
    q2_target <- 0.005*q2 + 0.995*q2_target
```

---

## Part 6: why SAC is fast to learn and slow to run

**Sample-efficient**, three independent reasons:

1. Every transition is replayed many times instead of once.
2. Expectations over actions are computed exactly over all 186, so every
   legal action gets gradient on every row, not just the one that was played.
3. Twin critics plus target networks make the value estimate stable enough to
   bootstrap aggressively.

**Slow in wall clock**, same three reasons inverted: ~30 gradient steps per
episode across 3 networks, each doing a full `(64, 512) -> (64, 256)`
transformer pass, plus two more forward passes through the target critics.
Roughly 120 backward passes per episode against PPO's handful.

This is visible right now in the live Phase-1 run. At matched episode counts
SAC is joint-best; in wall clock it is 4.4x behind and setting the pace for
the whole stage.

| agent | win rate @51k episodes |
|---|---:|
| grpo | 0.834 |
| **sac** | **0.832** |
| ppo | 0.765 |
| dpo | 0.708 |
| dream | 0.699 |

---

## Part 7: why this loop cannot be used for league training

Covered in `docs/why-ppo-grpo-for-league-training.md`; the short version in
terms of the shapes above.

The critic learns `Q(s, a)`, and the target is
`r + gamma * V(s')` where `s'` is the learner's next own state, i.e. **after
the opponent has replied**. The opponent's policy is therefore baked into the
transition dynamics the critic is fitting.

In Phase 1 that is fine: the opponent pool changes slowly. In a league it is
fatal. The buffer holds 100,000 transitions, roughly 3,300 games, collected
against opponents the matchmaker may never select again. The critic ends up
fitting a weighted average over a museum of dead opponents, and `Q` answers a
question nobody asked: "what is this move worth against the mixture of
opponents I happened to face over the last few thousand games?"

PPO and GRPO do not have this problem because they discard data after one
update, so their value estimates only ever describe the opponent distribution
in front of them right now.

---

## Part 8: live numbers from the current run

From the paper's training run, SAC at ~52k of 250k episodes:

| scalar | first | last | min | max |
|---|---:|---:|---:|---:|
| `train/alpha` | 0.9915 | **0.0172** | 0.0124 | 0.9915 |
| `train/entropy` | 0.5977 | **0.6795** | 0.4186 | 1.0466 |
| `train/q1_loss` | 0.2604 | **0.0251** | 0.0027 | 0.9549 |
| `train/q2_loss` | 0.2622 | **0.0251** | 0.0020 | 0.8994 |
| `train/actor_loss` | -1.1716 | -0.4810 | -6.5878 | -0.2360 |
| `eval/win_rate_vs_random` | 0.81 | **0.82** | 0.76 | 0.91 |

How to read these:

- **`alpha` fell 58x, from 0.99 to 0.017.** The temperature controller
  working exactly as designed: early on it had to pay a lot to stay random,
  and as the policy found genuinely good moves it stopped needing to be
  pushed.
- **`entropy` went UP while alpha collapsed**, 0.598 to 0.680. That is the
  healthy signature. Entropy is being sustained by the policy finding real
  alternatives, not by the temperature term forcing it. A collapse would look
  like entropy falling *with* alpha.
- **Both critics agree to 4 decimal places** (0.0251 vs 0.0251) and fell 10x.
  Twin critics converging together means the pessimism bias is small and
  honest, not two networks diverging.
- **No non-finite values in any scalar.**

---

## Appendix: shape reference

| tensor | shape | where |
|---|---|---|
| `obs` | `(64, 512)` | replay batch |
| `actions` | `(64,)` int64 | replay batch |
| `rewards`, `dones` | `(64,)` | replay batch |
| `masks`, `next_masks` | `(64, 186)` | replay batch |
| backbone output | `(64, 256)` | `TransformerBackbone` |
| `log_probs`, `probs` | `(64, 186)` | `MaskedPolicyHead` |
| `q1(obs)`, `q2(obs)` | `(64, 186)` | Q over ALL actions |
| `q1_vals` after gather | `(64,)` | only the taken action |
| `v_next`, `target` | `(64,)` | summed over the 186 |
| `q1_loss`, `actor_loss`, `alpha_loss` | scalar | |

The recurring pattern: **`(64, 186)` collapsed to `(64,)` by a sum over
actions.** PPO and GRPO collapse the same way with a `gather` of one action.
SAC sums over all of them, and that single difference explains most of what
separates the two loops.
