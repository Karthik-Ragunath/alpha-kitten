# Phase 2 League Training: the Full Loop, With Shapes

This document walks through exactly how the rebuilt Phase-2 league training works
after the 2026-09-30 rework: how games are collected across 8 concurrent blocks,
how GRPO and PPO each turn those games into gradient steps, what GAE actually
computes, and why PPO merges the whole burst into one update while GRPO must not.

Concrete numbers used throughout: 8 blocks x 64 games = 512 games per burst.
The learner makes about 33 moves per game, so one block is about 2,112
learner-steps and a whole burst is about 16,896. An observation is 512 floats,
there are 186 possible actions.

---

## Part 1: Collection (identical for both branches)

All 512 games are played by the current weights, call them theta_0. No learning
happens anywhere in this part.

```python
# 1. Matchmaking: one opponent per block, chosen by PFSP.
block_opponents = []
for b in range(8):
    block_opponents.append(pfsp.pick_opponent())
# e.g. [snapshot_120k, grpo_teacher, snapshot_310k, rule_based, ...]

# 2. 512 game slots. Each slot remembers which block it belongs to.
slots = []
for i in range(512):
    slots.append(GameSlot(
        env      = ExplodingKittensEnv(seed = base_seed + i),
        block_id = i // 64,       # slots 0-63 -> block 0, 64-127 -> block 1 ...
        traj     = [],            # this game's recorded learner-steps
    ))

# 3. The tick loop. One tick = advance every unfinished game by one move.
while any slot is unfinished:

    # --- 3a. split unfinished games by whose turn it is -------------------
    learner_slots  = [s for s in unfinished if s.env.current_turn == LEARNER]
    opponent_slots = [s for s in unfinished if s.env.current_turn == OPPONENT]

    # --- 3b. LEARNER moves: one batched forward across ALL blocks ---------
    R = len(learner_slots)                      # varies per tick, ~150-400
    obs   = stack([s.observe() for s in learner_slots])     # (R, 512)
    masks = stack([s.legal_mask() for s in learner_slots])  # (R, 186)

    with no_grad():                             # acting, not learning
        feats      = backbone(obs)              # (R, 512)
        log_probs  = moe_policy(feats, masks)   # (R, 186)
        vals       = value_head(feats)          # (R,)   [PPO branch needs these]
        actions    = sample(exp(log_probs))     # (R,)   one move per game
        logp_taken = log_probs.gather(actions)  # (R,)   log-prob OF the move taken

    for i, s in enumerate(learner_slots):
        s.env.step(actions[i])
        s.traj.append({
            "obs":          obs[i],             # (512,)
            "mask":         masks[i],           # (186,)
            "action":       actions[i],         # int
            "reward":       reward_from_env,    # 0.0 mid-game; +1/-1 at the end
            "old_log_prob": logp_taken[i],      # float. STAMPED AT PLAY TIME:
                                                #   "how likely theta_0 made this
                                                #   move at the moment it played it"
            "value":        vals[i],            # float. theta_0's critic guess
        })                                      #   (used only by the PPO branch)

    # --- 3c. OPPONENT moves: batched per opponent --------------------------
    for opp in distinct opponents among opponent_slots:
        group = [s for s in opponent_slots if s.opponent is opp]
        if opp is a neural network:
            obs_o   = stack(group observations)        # (R_o, 512)
            masks_o = stack(group masks)               # (R_o, 186)
            actions_o = opp.select_actions_batch(obs_o, masks_o)   # ONE forward
        else:                                          # rule_based / random
            actions_o = [opp.select_action(s) for s in group]
        step each game in group with its action
        # opponent moves are NOT recorded for training
```

Why play-time stamping matters: the old code recomputed `old_log_prob` at
STORAGE time with whatever the weights were by then. In a 512-game burst, a game
processed late would get stamped by weights hundreds of steps newer than the
ones that chose its moves, so the ratio compared the policy against nearly
itself and the true staleness was silently hidden. Stamped at play time, the
ratio corrects the real gap.

---

## Part 2: GRPO branch: 8 updates, one per block

Blocks are processed one at a time. Weights move after each block:
theta_0 -> theta_1 -> ... -> theta_8. Block b's data was played by theta_0 but
judged by theta_b; the ratio term corrects that gap.

```python
for b in range(8):
    games = blocks[b]                              # 64 games vs ONE opponent

    # ----- Step 1: grade the games against each other ----------------------
    returns = [g.final_reward for g in games]      # 64 values, +1 / -1
    mean, std = mean(returns), std(returns)        # e.g. 36W/28L: 0.125, 0.992
    game_adv = [(r - mean) / (std + 1e-8) for r in returns]
    # win -> +0.88   loss -> -1.13. Computed ONLY from this block, so this
    # opponent's difficulty sits inside the mean and cancels out.

    # ----- Step 2: flatten 64 games into one batch of steps ----------------
    all_obs, all_masks, all_actions, all_advs, all_old_logp = [], [], [], [], []
    for g_idx in range(64):
        for step in games[g_idx].traj:             # ~33 steps in this game
            all_obs.append(step["obs"])
            all_masks.append(step["mask"])
            all_actions.append(step["action"])
            all_advs.append(game_adv[g_idx])       # SAME grade for every step
            all_old_logp.append(step["old_log_prob"])   # theta_0's stamp

    obs      = stack(all_obs)        # (2112, 512)
    masks    = stack(all_masks)      # (2112, 186)
    actions  = tensor(all_actions)   # (2112,)  ints
    advs     = tensor(all_advs)      # (2112,)  only 64 distinct values inside
    old_logp = tensor(all_old_logp)  # (2112,)  from PLAY time, theta_0

    # ----- Step 3: the learning forward pass (gradients ON) ----------------
    feats     = backbone(obs)                      # (2112, 512)
    log_probs, lb_loss = moe_policy(feats, masks)  # (2112, 186), scalar
    new_logp  = log_probs.gather(actions)          # (2112,)  same moves, theta_b

    # ----- Step 4: the loss -------------------------------------------------
    ratio = exp( clamp(new_logp - old_logp, -20, +20) )        # (2112,)
    #  block 0: theta_b == theta_0, so ratio == 1.0 everywhere.
    #  block 7: theta_7 is 7 updates past theta_0; ratio spreads to ~[0.85, 1.18].
    #  clamp(-20, 20) makes exp() overflow IMPOSSIBLE. The PPO-branch explosion
    #  at game 115k came from exactly this line lacking a clamp.
    surr1 = ratio * advs                                        # (2112,)
    surr2 = clamp(ratio, 0.8, 1.2) * advs                       # (2112,)
    policy_loss = -min(surr1, surr2).mean()                     # scalar

    with no_grad():
        ref_log_probs = reference_policy(obs, masks)            # (2112, 186)
    probs   = exp(log_probs)                                    # (2112, 186)
    kl      = (probs * (log_probs - ref_log_probs)).sum(-1).mean()   # scalar
    entropy = -(probs * log_probs).sum(-1).mean()                    # scalar

    loss = policy_loss + kl_coeff*kl - ent_coeff*entropy + lb_coeff*lb_loss

    # ----- Step 5: guards, then ONE optimizer step --------------------------
    if not isfinite(loss):
        zero_grad(); count rejection; continue     # NaN CANNOT sneak past:
                                                   # isfinite, never a ">" test
    snapshot = copy(weights)                       # pre-update save
    loss.backward()
    grad_norm = clip_grad_norm(all_params)
    if not isfinite(grad_norm):
        zero_grad(); count rejection; continue     # gate BEFORE the optimizer:
                                                   # a NaN gradient must never
                                                   # reach Adam's momentum buffers
    optimizer.step()                               # update b of 8

    with no_grad():                                # measure what the step DID
        drift = (old_logp - policy(obs, masks).gather(actions)).mean()
    if not isfinite(drift) or drift > drift_ceiling:
        restore(snapshot); count rejection         # ceiling calibrated at FULL
                                                   # scale, not inherited from
                                                   # smoke runs (the old 10x0.01
                                                   # tripwire rejected 53% of
                                                   # perfectly normal updates)

    # ----- Step 6: reference refresh: scheduled, with a veto ----------------
    updates_done += 1
    if updates_done % 10 == 0 and last_update_was_not_rejected:
        reference_policy = copy(current_policy)
    # A rejection delays the refresh to the NEXT multiple of 10. It can
    # postpone the refresh, never freeze it forever. (The old rule required a
    # "healthy" update and froze the anchor for 570k games when none qualified.)
```

---

## Part 3: GAE, from scratch (PPO needs it next)

### delta: the one-step surprise

GAE is built from one quantity per move:

```
delta_t = r_t + 0.99 * V(s_{t+1}) - V(s_t)
```

Why are `r_t` and `V(s_{t+1})` on the same side? Because together they are ONE
thing: a second, better estimate of exactly what `V(s_t)` estimates. `V(s_t)`
promises "total reward from here to the end of the game". That total is, by
definition, the next reward plus everything after it, and "everything after it"
is what the next state's value promises:

```
V(s_t)  ~  r_t  +  0.99 * V(s_{t+1})
           next     everything after the next step
           reward   (= the next state's promise)
```

So delta compares two beliefs about the same total:

```
delta_t = [ belief AFTER seeing one real step ] - [ belief BEFORE ]
```

Positive delta = the move improved my prospects beyond expectation. Negative =
it damaged them. Sanity check with the wrong sign: `r - 0.99*V(s')` would give
every mid-game move (r = 0) a score of minus the value of where it landed, i.e.
it would PUNISH moves for reaching good positions. The signs invert completely.

### The backward chain

One-step surprise is myopic: the fatal consequence of a move often arrives
several moves later. So GAE walks each game backward, letting every step
inherit a decayed share of the surprises that came after it:

```
A_t = delta_t + (0.99 * 0.95) * A_{t+1}          # 0.9405 decay per step
```

Unrolled, a move's grade is a decaying sum of all future surprises:

```
A_t = delta_t + 0.9405*delta_{t+1} + 0.9405^2*delta_{t+2} + ...
```

Read it as a principle of blame: you own your own surprise fully, and a
shrinking share of every surprise that came after you. Later surprises might be
consequences of your move; the shrinking share exists because every intervening
step inserts another decision and another card draw between cause and effect,
diluting your responsibility by a roughly constant factor per step. Constant
dilution per step IS exponential decay. At 0.9405, responsibility halves about
every 11 moves.

### Worked example

One lost game, 4 learner moves. Play-time critic values
`V = [0.30, 0.45, 0.55, 0.20]`, rewards `[0, 0, 0, -1]`, `V(s_4) = 0` (game over):

```
t=3:  delta = -1 + 0.99*0    - 0.20 = -1.200
      A_3   = -1.200
t=2:  delta =  0 + 0.99*0.20 - 0.55 = -0.352
      A_2   = -0.352 + 0.9405*(-1.200) = -1.481
t=1:  delta =  0 + 0.99*0.55 - 0.45 = +0.094      <- locally GOOD move
      A_1   = +0.094 + 0.9405*(-1.481) = -1.298
t=0:  delta =  0 + 0.99*0.45 - 0.30 = +0.146
      A_0   = +0.146 + 0.9405*(-1.298) = -1.075
```

The move adjacent to the disaster gets the most blame (-1.481); the moves the
critic judged locally good (positive deltas at t=0, t=1) get progressively
less. GRPO would have given all four moves the identical game grade (~-1.13).
This per-move discrimination is what PPO buys with its extra machinery.

### The critic's homework: ret = gae + value

Each step also gets a target for training the critic:

```
ret_t = A_t + V(s_t)
```

This is not subtract-then-add cancelling out. The subtraction (inside delta)
builds the POLICY's product: a grade relative to expectations, so an action is
not credited for standing in an already-winning position. The addition builds
the CRITIC's product: an absolute estimate ("your old prediction, corrected by
the measured surprise"), because the critic must predict totals, not surprises.
Expanding the algebra, V(s_t) cancels completely:

```
ret_t = r_t + 0.99*V(s_{t+1}) + 0.9405*delta_{t+1} + 0.9405^2*delta_{t+2} + ...
```

So the critic's target never depends on its own current opinion of this state
(a target that agreed with itself would teach nothing), and it equals the
plain one-step target plus decayed future surprises. Check against the example
at t=2: one-step target 0 + 0.99*0.20 = 0.198, tail 0.9405*(-1.200) = -1.129,
sum -0.931 = the A_2 + V_2 = -1.481 + 0.55 computed above.

### The two losses in simple words

The policy is the player; the critic is the forecaster.

Critic loss: pure forecast grading. It predicted 0.55 for a moment that was
really worth -0.93; loss = (0.55 - (-0.93))^2. Push the prediction down.
Nothing about moves.

Policy loss: for each recorded move, the advantage says push up or push down,
and how hard: `-(probability_of_move x advantage)`, dressed with the ratio
("how much have I already moved on this since it was played?") and the clip
("once you have moved 20% on a move from this data, stop pushing").

They interlock: the forecaster's predictions turn outcomes into fair grades;
the grades teach the player; the player's new games are the forecaster's new
homework.

---

## Part 4: PPO branch: ONE update over the whole burst

All 8 blocks concatenated into one rollout. Every step was played by theta_0
and the update starts from theta_0, so ratio starts at exactly 1.0 for ALL
data: no cross-block staleness exists in this design.

```python
N = 16896                                   # 512 games x ~33 learner-steps

# ----- Step 1: GAE, per game (never across game boundaries) ----------------
advs = zeros(N);  rets = zeros(N)
for each game in all 512 games:             # 512 independent backward walks
    gae, V_next = 0.0, 0.0                  # V_next = 0: nothing after game end
    for t in reversed(range(len(game.traj))):
        step  = game.traj[t]
        delta = step.reward + 0.99 * V_next - step.value   # step.value = the
        gae   = delta + 0.9405 * gae                       # PLAY-TIME critic
        advs[index(game, t)] = gae                         # stamp from theta_0
        rets[index(game, t)] = gae + step.value
        V_next = step.value

# ----- Step 2: flatten -------------------------------------------------------
obs      = stack(all steps' obs)            # (16896, 512)
masks    = stack(all steps' mask)           # (16896, 186)
actions  = tensor(all steps' action)        # (16896,)
old_logp = tensor(all steps' old_log_prob)  # (16896,)  play-time, theta_0
# advs (16896,): genuinely per-move, all different (unlike GRPO's 64 values)
# rets (16896,): the critic's homework answers

snapshot = copy(weights)                    # theta_0, for the snap-back guard

# ----- Step 3: 4 epochs of minibatches ---------------------------------------
for epoch in [1, 2, 3, 4]:
    for mb in shuffle(range(N)).split(64):  # ~264 minibatches per epoch
        feats     = backbone(obs[mb])                    # (64, 512)  grad ON
        log_probs, lb = moe_policy(feats, masks[mb])     # (64, 186), scalar
        new_logp  = log_probs.gather(actions[mb])        # (64,)
        values    = value_head(feats)                    # (64,)      grad ON

        ratio = exp( clamp(new_logp - old_logp[mb], -20, +20) )  # (64,)
        surr1 = ratio * advs[mb]
        surr2 = clamp(ratio, 0.8, 1.2) * advs[mb]
        policy_loss = -min(surr1, surr2).mean()

        value_loss = ((values - rets[mb])**2).mean()
        entropy    = -(exp(log_probs)*log_probs).sum(-1).mean()

        loss = policy_loss + 0.5*value_loss - ent_coeff*entropy + lb_coeff*lb
        if not isfinite(loss): zero_grad(); continue      # skip poisoned batch
        loss.backward()
        grad_norm = clip_grad_norm(all_params)
        if not isfinite(grad_norm): zero_grad(); continue # never reaches Adam
        optimizer.step()                    # ~1,056 small steps per burst total

    # ----- epoch boundary: drift check over the WHOLE buffer ----------------
    with no_grad():
        new_all = policy(obs, masks).gather(actions)     # (16896,) chunked
        drift   = (old_logp - new_all).mean()            # scalar
    if not isfinite(drift) or drift > 10 * kl_target:
        restore(snapshot); break            # catastrophe: discard whole update
    if drift > 3 * kl_target:
        break                               # data squeezed dry: KEEP progress

buffer.clear()                              # always; next burst starts at ratio = 1
```

---

## Part 5: Why merging works for PPO but not GRPO

The structural diff, stripped to the loops:

```python
# GRPO: outer loop over blocks. 8 updates, ONE gradient step each.
for b in range(8):                              # <- the loop is OVER BLOCKS
    advs  = standardize(returns of blocks[b])   # this block only
    batch = flatten(blocks[b])                  # (2112, ...)
    loss  = clipped_surrogate(batch) + kl_penalty + entropy + lb
    loss.backward(); optimizer.step()           # 1 gradient step
# TOTAL: 8 steps / 512 games  ->  ~15,600 steps over 1M games
```

```python
# PPO: no loop over blocks. ONE update, the loops live INSIDE it.
batch = flatten(blocks[0] + ... + blocks[7])    # (16896, ...)
advs  = GAE(batch)                              # per-move; block identity
                                                # irrelevant (baseline = critic)
for epoch in range(4):                          # <- loops INSIDE the update
    for mb in shuffle(batch).split(64):
        loss = clipped_surrogate(mb) + value_loss(mb) + entropy + lb
        loss.backward(); optimizer.step()       # 264 steps per epoch
    if buffer_drift() > 3x: break
# TOTAL: ~1,056 steps / 512 games  ->  ~2 steps per game, same as GRPO
```

```python
# HYPOTHETICAL merged GRPO: why we do NOT do this.
advs  = concat([standardize(blocks[b]) for b in range(8)])   # still fine!
batch = flatten(all 8 blocks)                   # (16896, ...)
loss  = clipped_surrogate(batch) + kl_penalty + entropy + lb
loss.backward(); optimizer.step()               # 1 gradient step. That's it.
# GRPO has no epoch/minibatch machinery to loop with.
# TOTAL: 1 step / 512 games -> ~1,950 steps over 1M games -> 8x LESS learning
```

The diff in one glance:

```
                  where the loop lives              steps per 512 games
GRPO (chosen)     OUTSIDE the update (8 blocks)             8    ~2/game
PPO  (chosen)     INSIDE the update (4 epochs x 264 mb)  ~1,056  ~2/game
GRPO (merged)     nowhere: one bare step                    1    8x starved
```

PPO carries its own inner loops, so merging the data just gives those loops
more to chew: the step count self-adjusts and the merge buys perfect freshness
for free. GRPO's update body has no loops (one flatten, one loss, one step);
its only way to scale steps with data is the outer per-block loop, and the
per-block boundary is also semantic (the group mean IS the per-opponent
baseline). Take the outer loop away and you starve it 8x.

The invariant both designs preserve is the one that keeps the paper's ablation
fair: about 2 gradient steps per game played, each algorithm consuming the
identical collected games in its own textbook form. The remaining difference
between the branches is exactly the thing being measured: a measured
per-opponent group baseline (GRPO) versus a learned value baseline (PPO).
