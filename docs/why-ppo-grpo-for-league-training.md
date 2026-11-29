# Why PPO and GRPO Work for League Training (and DPO, SAC, DREAM Don't)

We train our super-agent in a league: it plays blocks of games against a rotating pool of opponents (frozen teachers, a rule-based bot, random, and snapshots of its own past self), and it learns from nothing but the games it just played and whether it won them. We use PPO and GRPO for this stage. People keep asking, reasonably: we have five trained algorithms from Phase 1, why do only two of them get to drive the league?

This document answers that slowly. First the jargon, then each algorithm, with the actual shape of its update written out as pseudo-code, and a concrete example of where it breaks in a league.

---

## 1. The jargon, in plain words

**Policy.** The thing being trained. A function that looks at the current game situation and outputs a probability for each legal move. "The policy" is just "the player."

**Trajectory.** The record of one game from the learner's point of view: at each of my turns, what I saw (observation), what moves were legal (mask), what I played (action), and at the very end, whether I won (+1) or lost (-1). Notice what is NOT in it: why the opponent played what it played, or anything about the opponent's brain.

**Return.** The total reward of a game. In our setup a game's return is just +1 or -1, delivered at the last step.

**On-policy.** An algorithm is on-policy if it can only learn from games played by the current version of the policy. Play, learn, throw the games away, play new ones. PPO and GRPO are on-policy.

**Off-policy.** An algorithm is off-policy if it can learn from games played by anyone at any time, including old versions of itself, stored in a big pile. SAC is off-policy.

**Replay buffer.** That big pile. A memory of old (situation, action, result) pieces that an off-policy algorithm keeps re-sampling from.

**Advantage.** The core quantity of policy-gradient learning. For a move, the advantage answers: "was the outcome after this move better or worse than what we expected?" Positive advantage means push the move's probability up, negative means push it down. Every policy-gradient method is really just a different answer to "expected by whom?"

**Baseline.** The "expected" part of the advantage. PPO learns a baseline (a value network). GRPO measures one (the average of a group of games). This one word is where our whole ablation lives.

**Value network (critic).** A second output head that looks at a game situation and predicts "from here, how likely am I to win?" PPO uses its prediction as the baseline.

**Nonstationarity.** A fancy word for "the world keeps changing under you." A league is nonstationary twice over: the opponent changes every block (PFSP picks a new one), and the learner itself changes every update. Most of this document is about which algorithms tolerate that and which quietly assume it away.

**Preference pair.** Two candidate behaviors from the same starting point, with a label saying which one was better. This is the input DPO needs, and the league does not naturally produce it.

**World model.** A learned simulator of the environment: "if I play X here, what will the next situation look like?" DREAM learns one and trains inside it.

---

## 2. What a league actually feeds the learner

Every learning algorithm is a machine with an input socket of a specific shape. The league produces exactly one shape of data:

```
64 finished games against ONE opponent (this block's PFSP pick), each game:
    [(obs_1, mask_1, action_1), (obs_2, mask_2, action_2), ..., final result +1 or -1]
```

That's it. No pairs of alternatives. No stable environment to memorize. No guarantee the next block's opponent resembles this one. The question "which algorithm can drive a league" reduces to: whose input socket matches this plug with no adapter?

---

## 3. PPO: fits, with one known weakness

PPO wants exactly what the league produces: fresh games from the current policy, with outcomes. Its update, in pseudo-code:

```
# One PPO update (one block of 64 games)
rollout = play_block(policy, opponent, n_games=64)   # trajectories + outcomes

for each step in rollout:
    V = value_head(step.obs)                  # critic's prediction: "will I win from here?"
    step.advantage = GAE(rewards, V)          # outcome vs. the critic's expectation
    step.old_log_prob = log policy(step.action | step.obs)   # frozen snapshot

for epoch in 1..4:                            # reuse the same 64 games 4 times
    for minibatch in rollout:
        new_log_prob = log policy(action | obs)               # current policy
        ratio = exp(new_log_prob - old_log_prob)              # "how much more likely now?"
        loss  = -min(ratio * adv, clip(ratio, 1-eps, 1+eps) * adv)   # clipped surrogate
        loss += value_loss + entropy_bonus
        gradient_step(loss)
    if drift_from_rollout_policy > 3 x target: stop epochs early   # keep progress
discard rollout, play next block
```

Why it fits: every ingredient above is computable from games plus outcomes. Nothing else is required. The clipping and the drift check exist because of the 4-epoch reuse: the ratio math is only honest while the current policy is still close to the one that played the games, so PPO deliberately limits how far one update can travel.

Why it struggles specifically in a league: the value head answers "will I win from here?" but the true answer depends on WHO the opponent is, and the observation barely says. Concretely: the critic sees a mid-game situation and predicts 0.7 because most recent blocks were against a weak snapshot. This block's opponent is the GRPO teacher, and the true win chance is 0.45. Every advantage in the block is now computed against a wrong baseline: ordinary moves in lost games get punished as if they were blunders, ordinary moves in won games get overpraised. The critic eventually catches up, and then PFSP switches opponents and it's wrong again. The learning signal carries permanent noise that tracks the matchmaking schedule, not the quality of play.

---

## 4. GRPO: fits, and the league design plugs its baseline in directly

GRPO throws the critic away and replaces the learned baseline with a measured one: the average outcome of the group itself.

```
# One GRPO update (one block = one group of 64 games vs. ONE opponent)
group = play_block(policy, opponent, n_games=64)     # e.g. 36 wins, 28 losses

mean = average(returns)                              # (36 - 28) / 64 = 0.125
std  = std(returns)                                  # ~0.99
for each game in group:
    game.advantage = (game.return - mean) / std      # win: +0.88   loss: -1.14
    # every step of a game inherits that game's advantage

for each step in all games:
    ratio = exp(log policy(action|obs) - old_log_prob)
    loss  = -min(ratio * adv, clip(ratio) * adv)
    loss += kl_penalty(policy, frozen_reference)     # leash: stay near the last save point
    loss += entropy_bonus + load_balance_loss
one gradient step; discard group; play next block
# guard: if KL to reference > 10 x target, reject the step and snap back
```

Now look at why the league's blocked matchmaking makes this baseline exact. All 64 games in a group were played against the SAME opponent. So "better than the group mean" cannot mean "got an easier opponent"; it can only mean "played better against this exact opponent." The opponent's difficulty, whatever it is, sits inside the mean and cancels out of every advantage. The thing PPO's critic has to estimate and keeps getting wrong, GRPO measures for free, per block, with zero lag.

The cost: GRPO gets one gradient step per 64 games while PPO squeezes up to 4 epochs from the same games, so GRPO learns from fewer updates per game played. Whether the cleaner baseline beats the extra sample reuse is exactly what our two-branch ablation measures.

---

## 5. DPO: the input socket is the wrong shape

DPO does not learn from rewards at all. Its native input is a preference pair:

```
# What DPO needs per training example:
(same starting situation, behavior_A, behavior_B, label: "A was better")

# The DPO update:
loss = -log sigmoid( beta * [ (log pi(A)/pi_ref(A)) - (log pi(B)/pi_ref(B)) ] )
# meaning: increase A's probability relative to a reference policy, decrease B's
```

In Phase 1 we manufactured pairs from self-play: take a won game and a lost game, treat the winner's trajectory as A and the loser's as B. That works when games are short and all opponents are the same (self-play mirror matches), because then "won vs. lost" mostly reflects play quality.

In a league that manufacturing step falls apart. Take two games from one training slice: game 1 was a win against the random bot, game 2 was a loss against the GRPO teacher. Pair them and DPO learns "whatever happened in game 1 is preferable to whatever happened in game 2." But game 1 might have been full of blunders that random failed to punish, and game 2 might have been excellent play that lost narrowly to a stronger opponent. The label is measuring the opponents, not the behavior. This is the same opponent-difficulty confound that hurts PPO's critic, except DPO has no equivalent of a baseline to absorb it: the confound goes straight into the labels.

To make league-DPO sound you would need same-state paired rollouts against the same opponent (play the position twice, compare), a pairing scheme, a reference policy schedule, and an answer for what "the same starting position" even means in a game with hidden hands and a shuffled deck. Each of those is a design decision with no published standard answer for league self-play. That's the sense in which it is a research project, not a config flag.

---

## 6. SAC: the replay buffer becomes a museum of dead opponents

SAC's whole value proposition is reusing old experience. It learns a Q-function, "how good is action a in situation s," by bootstrapping from a replay buffer:

```
# One SAC update
batch = sample(replay_buffer)                        # experience from ANY past time
for (s, a, reward, s_next) in batch:
    target = reward + gamma * (min Q_target(s_next, a') - alpha * log pi(a'|s_next))
    loss_Q = (Q(s, a) - target)^2                    # trust old experience to grade Q
    loss_pi = alpha * log pi(a|s) - Q(s, a)          # follow the Q landscape
```

The hidden assumption in `target`: the world that produced `(s, a, reward, s_next)` is the world I still live in. In a fixed environment that's true and replay is a superpower, one game teaches you forever.

In a league it is false in both directions. An experience tuple from 100k games ago encodes the reaction of an opponent that is no longer scheduled, collected by a version of me that no longer exists. Concretely: the buffer says "playing Skip in this situation led to a win," but it led to a win because the opponent back then never punished Skips. Today's opponents do. The Q-function is being trained, with full confidence, on the physics of a world that has been demolished. The technical phrase is that off-policy learning under nonstationarity has a stale-target problem; the practical result in our Phase 1 was SAC's Q-loss exploding into the hundreds while everyone else converged, and that was in plain self-play, the mild version of the problem.

You can attack this with importance corrections, opponent-conditioned Q-functions, or aggressive buffer expiry. All real research directions, none of them a thing you turn on. It is not an accident that AlphaStar and OpenAI Five, the two famous league-style systems, both used on-policy methods.

---

## 7. DREAM: the opponent is part of the physics

DREAM is model-based: it learns a simulator of the environment and trains the policy inside the simulator, which is very sample-efficient when the environment holds still.

```
# DREAM's loop
world_model.train(real_games)          # learn: "if I play X here, what happens next?"
for many imagined rollouts:
    trajectory = world_model.imagine(policy)   # play thousands of cheap fake games
    policy.update(trajectory)                   # learn inside the dream
```

Here's the problem in one sentence: in a two-player game, "what happens next" includes what the opponent does, so the opponent's policy is baked into the world model. The model isn't learning the rules of Exploding Kittens, it is learning "Exploding Kittens as played against last week's opponent mix."

Concrete failure: the world model, trained mostly on games against the rule-based bot, learns that Attacks are usually answered with a Nope. PFSP switches to an old snapshot that never Nopes. The policy now trains inside a dream where its Attacks keep getting cancelled, and it learns to stop attacking, an adaptation to an opponent that isn't on the schedule. Every opponent switch invalidates part of the model, so the model must either relearn constantly (losing the sample-efficiency that justified it) or be conditioned on opponent identity, which is opponent modeling, its own subfield.

---

## 8. The pattern, and the summary table

Line the four failures up and one pattern appears. PPO and GRPO need only what every league trivially produces: fresh games and their outcomes. Each of the other three needs one extra ingredient, and league play specifically destroys that ingredient:

| Algorithm | Extra ingredient it needs | What the league does to it |
|---|---|---|
| PPO | none (learned baseline has known noise) | works; critic lags opponent switches |
| GRPO | none (baseline measured per block) | works; block design makes the baseline exact |
| DPO | comparable preference pairs | outcomes reflect opponent difficulty, so labels lie |
| SAC | a stationary world for its replay buffer | old experience encodes dead opponents |
| DREAM | a learnable, stable environment | the opponent IS the environment, and it keeps changing |

One last point so nobody reads this as "DPO, SAC and DREAM were wasted work": all three are inside the super-agent. Each Phase-1 specialist became a teacher and an expert head during distillation, so their styles of play are part of what the league-trained gate learns to route between. They contribute the knowledge; PPO and GRPO contribute the update rule that can survive the league.
