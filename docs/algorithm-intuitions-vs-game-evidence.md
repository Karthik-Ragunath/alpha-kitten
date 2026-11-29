# What We Guessed, and What the Games Actually Show

A move-by-move audit of every intuition in the blog series against 3.3 million
logged games.

---

## Why this document exists

Across parts 1 through 4 of the blog I made a lot of confident-sounding claims
about why each algorithm would play the way it plays. PPO tracks every move, so
it should learn fine tactics. GRPO grades whole games, so it should be stabler
but blunter. SAC hoards experience in a replay buffer, so one good game should
keep paying off. DREAM minimizes regret, so it should end up mixed and hard to
exploit. DPO only knows who won, so it should pick up habits rather than
timing.

Those were predictions. They were written before the environment was fixed,
before the agents were retrained, and in several cases before I knew my own
code was doing something different from what the paper said. Now there is
enough data to check them properly: every move of every game was logged, and
there are 3.3 million games on disk.

So this document does something simple and slightly uncomfortable. It takes each
claim, states what the algorithm's original paper actually predicts, derives a
measurable signature from that, goes and measures it, and then says plainly
whether the guess was right, wrong, or accidentally right for the wrong reason.

Where the evidence supports a claim, there are concrete games to point at, with
the specific moves that show it. Where the evidence refutes a claim, that is
written down too, because the wrong guesses turned out to be more interesting
than the right ones.

---

## How to read this

**The data.** Everything comes from one campaign:

```
CAMPAIGN = <run folder>/
  phase1/logs/game-moves/<agent>/     1.25M training games (5 agents x 250k)
  phase2-{grpo,ppo}/.../game-moves/   2M league games (1M per branch)
  evals/game-moves/                   2,700 head-to-head eval games
  tournament/.../game-moves/          31,500 round-robin tournament games
```

A logged game looks like this, and that is the entire raw material:

```
=== GAME 4312 | seed=4312 | P0=ppo P1=player_1 P2=player_2 P3=player_3 ===
[P0 ppo] Play ATTACK
[P2 player_2] Play NOPE!
[P3 player_3] Play NOPE!
[P1 player_1] Play SKIP
[P0 ppo] Pass (no nope)
[...]
--- GAME 4312 OVER in 85 steps | winner=P3 player_3 ---
```

(That is early-training PPO, game 4,312 of 250,000, verbatim from
`phase_1-ppo-games_0004000-0004999-20260922_025259.log` with the middle
elided. It opens with an Attack that gets noped twice, which is exactly the
behavior the trained agent later abandons completely.)

Phase 1 is 4-player self-play and P0 is always the learning agent. Phase 2 and
everything after is 2-player with alternating seats.

**That gap matters and is worth stating plainly up front.** The five
specialists were *trained* in four-player games but *evaluated, distilled from
and deployed* in two-player games, and under the official 2022 rules those are
materially different: four players means three exploding kittens and six
defuses, two players means one kitten and four defuses. So the Phase-1 "win
rate versus random" numbers measure transfer from one game to the other rather
than in-distribution skill, and several findings below are four-player
phenomena that cannot occur heads-up. The two clearest are the Nope-depletion
result, which depends on three opponents acting before play returns to the
learner, and the Favor deadlock, which needs a third player to nope the
target's nope. Both are flagged again where they appear.

**The claim IDs.** Blog claims keep the IDs assigned during the audit:
`P1-PPO-19` is the nineteenth claim about PPO in part 1, `P15-SAC-02` is from
part 1.5, and so on. Every one carries the verbatim quote and its line number,
so you can go back to the source and check I am not paraphrasing in my own
favor.

**The verdicts.** Each claim gets one of:

- **CONFIRMED** - the measurement matches the prediction, with numbers.
- **CONFIRMED (different mechanism)** - the prediction came true but not for
  the stated reason.
- **REFUTED** - the measurement contradicts the prediction.
- **UNTESTABLE** - would need an ablation or instrumentation we do not have.
- **ARTIFACT** - the claim was about the buggy environment and no longer
  applies; recorded for provenance.

**What is cited.** Every statistic names the files it came from and the
computation that produced it. Every game excerpt names its file and game
number, and is quoted verbatim; where lines are omitted the excerpt either says
so or shows `[...]`, and several excerpts quote only the learner's own moves,
which is stated where it happens. Two independent verification passes re-ran
the computations and re-checked every quote and excerpt against the source;
their corrections are folded in, and the places where a measurement did not
survive scrutiny are called out rather than quietly dropped.

---

## The headline numbers, for orientation

Everything below is in service of explaining this table. These are the five
Phase-1 specialists after 250,000 training episodes each, in the fixed
environment:

| Agent | Win rate vs random | Policy entropy, start to end | Shape of the learning curve |
|---|---|---|---|
| PPO | 0.848 | 0.592 to 0.231 | climbing all the way to the end |
| GRPO | 0.728 | 0.734 to **0.075** | plateaued at ~55k episodes |
| DPO | 0.674 | not logged | slow, steady |
| SAC | 0.663 | 1.006 to **0.645** | **0.72 at the very first eval**, then drifts down |
| DREAM | 0.624 | not logged | nearly flat throughout |

Three things in that table are worth holding onto while reading, because most
of the document is about them. PPO won and kept improving. GRPO's entropy
collapsed by a factor of ten and its learning stopped at roughly the same time.
SAC was already at 0.72 after one thousand episodes, before any other agent was
above 0.62, and then never got better: its 250,000-episode finish of 0.663 is
*below* where it started.

---

## What the original papers actually predict

Before testing the blog's intuitions it is worth writing down what the
algorithms' own papers commit to, because in several places the blog's
intuition is stronger than anything the paper claims. These were extracted by
reading the source papers directly.

### PPO (Schulman et al. 2017; GAE, Schulman et al. 2016)

With gamma 0.99 and lambda 0.95, the GAE credit window is 1/(1 - gamma*lambda)
which is about **17 of the agent's own decisions**, with half-weight at about
11 moves back. That single number drives most of the predictions:

1. **Information before risk.** With no intermediate reward, delta_t reduces to
   gamma*V(s_t+1) - V(s_t), so credit for an information-gathering move lands
   on that move via the value jump it causes. Signature: the rate of See The
   Future immediately before a draw should rise above its base rate.
2. **Conditional follow-through.** A revealed kitten collapses V(s_t+1) unless
   the agent escapes, so Skip-after-bad-reveal should carry a large positive
   advantage. Signature: the next-action distribution after See The Future
   should depend strongly on what was revealed.
3. **Graded defensive play.** Advantage is a signed continuous value increment,
   so a Nope cast on a harmless action gets negative advantage while the same
   card under threat gets positive. Signature: Nope frequency becomes a
   function of danger rather than a flat rate.
4. **Bounded ramps, never jumps.** Clipping at epsilon 0.2 caps per-iteration
   log-probability movement at ln(1.2) = 0.182 nats, so driving a tactic from
   1% to 50% takes at least 22 iterations. Signature: action frequencies move
   as straight lines on a log axis.
5. **Endgame first.** Terminal reward reaches a move with weight 0.9405^(moves
   remaining): 100% at the last move, 50% at 11 moves out, 12% at 34. Signature:
   policy change is front-loaded in the last ~17 own-decisions.
6. **A blunder floor.** The entropy bonus keeps every legal action at nonzero
   probability, so the rate of clearly bad moves decays to a nonzero plateau,
   not to zero.

What PPO's papers do **not** predict: monotone improvement (the clipped
objective explicitly drops TRPO's guarantee), anything about opponents or
equilibria (both papers are single-agent), and any absolute performance level.

### GRPO (DeepSeekMath, Shao et al. 2024)

The advantage is (r_i - mean(r)) / std(r), broadcast to **every** move of game
i. The gradient coefficient is therefore state-independent within a trajectory,
and that is the root of every prediction:

1. **A base-rate policy, not a conditional one.** In the limit, the only thing
   estimable is each action's marginal correlation with winning. Signature:
   weak dependence of action choice on game state.
2. **Rare pivotal moves stay near-random.** A Nope opportunity shares the same
   per-game signal as every routine draw, so its signal-to-noise is far lower.
   Signature: Nope timing and defuse depth stay near their initialization while
   the overall win rate rises.
3. **Monotone entropy collapse.** The entropy change is approximately the
   negative covariance between log-probability and advantage; likely actions
   with positive advantage drive entropy down and there is no entropy bonus in
   the objective to oppose it. Signature: entropy falls monotonically and the
   win rate saturates as it approaches zero.
4. **Frozen openings.** Turn-1 to turn-5 states are nearly identical across
   games, so the collapse accumulates fastest there. Signature: the same first
   three to five moves game after game, late in training.
5. **Zero-variance groups waste samples.** If all games in a group win, every
   advantage is zero and the gradient vanishes. As the agent gets strong against
   fixed opponents, all-win groups proliferate. Signature: the plateau arrives
   when the all-win group fraction rises.
6. **Long-loss stalling.** Per-trajectory normalization makes the per-move
   penalty of a loss shrink with game length, mildly rewarding prolonging a
   lost game.

What GRPO's paper does **not** predict: which action the policy collapses onto,
when it collapses, or that collapse is causally responsible for a plateau.

### DPO, adapted to trajectory pairs (Rafailov et al. 2023)

Our adaptation labels the winner's whole trajectory preferred and the loser's
dispreferred. The Bradley-Terry likelihood constrains only the **sum** of
per-move log-ratios, so per-move values are unidentified:

1. **Macro yes, micro no.** Coarse, high-frequency regularities are learnable;
   whether a specific Nope was wasted is not. Signature: card-usage rates rise
   while context-appropriateness stays flat.
2. **Mode seeking.** The reverse-KL constraint trades diversity for alignment.
   Signature: narrowing action mix, strongest at the opening.
3. **Likelihood displacement.** The gradient controls only the margin, so the
   argmax can drift to an action neither player took, and this is worst when
   the paired trajectories are similar - which, in self-play, the early game
   always is.
4. **Length bias.** Winners take more moves by construction, so turn-extending
   plays get positive gradient regardless of value.
5. **Luck-induced label noise.** The label is the game outcome, which is a noisy
   function of play quality, so behavior in rare states should be erratic.
6. **Superstitious correlates.** Actions merely correlated with winning get the
   same positive gradient as causal ones. Signature: See The Future frequency
   rises without the following move becoming more information-dependent.

### SAC, discrete (Haarnoja et al. 2018; Christodoulou 2019)

1. **Fastest start.** Each transition is resampled many times before eviction,
   versus once or four times for on-policy methods. Signature: highest win rate
   at the first evaluation.
2. **Competence fills in backwards.** Sparse terminal reward propagates one
   bootstrap hop per target-network time constant (tau 0.005, so roughly 200
   updates per ply). Signature: correct last-ply play long before correct
   mid-game play.
3. **Mixing, not randomness.** The optimal max-entropy policy is proportional to
   exp(Q/alpha), so near-tied actions share mass and dominated actions are
   exponentially suppressed. Entropy of 0.69 nats means about 2 effective
   actions out of 8 to 12 legal ones.
4. **State-conditional entropy.** Forced decisions (play Defuse when exploding)
   should be near-deterministic while value-tied decisions (Nope or hold)
   should be the highest-entropy class. A flat entropy profile across decision
   types would falsify the max-entropy story.
5. **Longer games.** The entropy bonus accrues per timestep, so a max-entropy
   agent is literally paid to prolong episodes. Signature: elevated
   Skip/Attack/Shuffle relative to drawing.
6. **Replay staleness under self-play.** The buffer holds thousands of episodes
   of obsolete opponents, so counter-strategies lag by about one buffer
   turnover.

### DREAM (Steinberger et al. 2020; Deep CFR lineage)

1. **Highest action entropy, but sparse support.** Regret matching mixes over
   positive-regret actions and assigns exactly zero elsewhere.
2. **Equilibrium is not exploitation.** A Nash-ish strategy guarantees not
   losing much but maximizes nothing against a weak opponent. Signature: beats
   random, but by less than a reward-maximizer, and with unusually *stable* win
   rate across opponent strengths.
3. **The near-zero-value degeneration.** With plus-or-minus-1 terminal reward
   and roughly even games, positive and negative regrets cancel, the advantage
   network regresses toward zero everywhere, and regret matching over a
   near-zero vector falls back to uniform. Signature: the action distribution
   tracks *legality* rather than value, and behavior stops depending on
   context.
4. **No opponent adaptation.** Self-play CFR computes a fixed profile; there is
   no opponent model.
5. **Multiplayer breaks the guarantee.** Convergence holds for two-player
   zero-sum only. Our Phase 1 is 4-player.

What this theory does **not** predict: the absolute win rate, the tournament
ranking, or whether a flat learning curve means healthy convergence or a broken
advantage network. Only the degeneration diagnostics separate those two.

---


---

# PPO: did per-move credit actually buy fine tactics?

**The blog's central PPO claim** was P1-PPO-19 (part 1, line 1397): *"PPO might
nail the tactical details (it tracks every single move)."* Supporting it,
P1-PPO-07's worked GAE example argued that in a lost game a smart See The
Future and a wasted Nope receive *different* blame, and P1-PPO-10 predicted the
entropy bonus would keep the policy mixed rather than deterministic.

Measured on 3,000 games each from the start (games 0 to 2,999), middle (124,000
to 126,999) and end (247,000 to 249,999) of PPO's 250,000-episode run.

Win rate against three opponents, where chance is 0.25: **0.281 to 0.470 to
0.562**. It doubles, and the last window is still climbing.

### CONFIRMED: PPO learned to act on information

This is the claim I most wanted to be true, and it is, though not in the shape I
expected. (For the strongest version of this result, with ground truth behind
it rather than a behavioral proxy, see the bomb-avoidance test later on.) Here is what PPO does with its own See The Future, as a function of
training:

| P0's next move after its own See The Future | EARLY | MID | LATE |
|---|---|---|---|
| Draw from top | **76.5%** | 40.8% | **51.9%** |
| Play SKIP | 2.5% | 27.9% | **18.7%** |
| Play ATTACK | 0.8% | 3.2% | **9.3%** |
| **Escape (Skip or Attack) combined** | **3.3%** | 31.2% | **28.1%** |

Read that bottom row twice. Early PPO peeked at the deck and then drew anyway,
three times out of four, regardless of what it saw. The peek was decoration.
Late PPO converts a bad peek into an escape **28% of the time, an 8.5-fold
increase**, and its reflexive drawing drops from 76% to 52%.

This matters because of a subtlety. The naive metric, "how often does See The
Future get followed by a draw," *falls* over training, and if you only tracked
that you would conclude PPO got worse at using information. The opposite is
true. Information is only valuable if it sometimes changes your mind. A policy
that always draws after peeking has learned nothing; a policy that draws when
the top card is safe and escapes when it is not has learned exactly the
conditional that GAE is supposed to teach. PPO is the only agent that shows
this (SAC sits at 65% draw-after-peek from its very first thousand games to its
last; GRPO ends at literally 100%).

The paper-level prediction was "the next-action distribution after See The
Future should depend strongly on what was revealed." We cannot see the revealed
cards in the logs, but we can see the distribution shift, and it shifted in
exactly the predicted direction with the predicted magnitude.

### CONFIRMED, with a twist: the policy becomes deterministic where it should, and stays varied where it should

P1-PPO-10 predicted the entropy bonus would keep behavior mixed. The overall
action mix does stay mixed, and almost perfectly flat: Shannon entropy over
PPO's twelve action types is **1.775 nats early and 1.802 nats late**, a change
of 1.5% across a quarter of a million games.

But the opening move tells a completely different story:

| | EARLY | MID | LATE |
|---|---|---|---|
| Most common opening | Play ATTACK (34.6%) | Cat Pair (41.0%) | **Draw from top (93.5%)** |
| Opening entropy | 1.566 nats | 1.094 | **0.292 nats** |
| Distinct openings used | 8 | 6 | 4 |
| Opening as ATTACK or SKIP | 48.2% | 0% | **exactly 0%** |

Opening entropy falls **81%** while global action entropy does not move at all.
PPO converged on an almost deterministic opening book: on turn one, when the
deck is at its largest and the kitten density is at its lowest, just draw and
keep your cards. Spending a premium card on the safest turn of the game is a
beginner mistake, and PPO stopped making it entirely.

The lesson for anyone monitoring training: **a flat global entropy curve told us
nothing here.** If I had been watching action-mix entropy as a convergence
signal across those 250,000 episodes, I would have seen a flat line and
concluded nothing was happening, while the agent was in fact going from eight
openings to one. The learning is context-conditional, so only
context-conditional measurements can see it.

### REFUTED: PPO learned to Nope much more, and never learned to Nope better

This is the blog's own worked example (P1-GRPO-04 and P1-GRPO-05, part 1 lines
586 to 594), the one where a wasted Nope on an irrelevant Favor gets heavy
blame under GAE and only diffuse blame under GRPO. The prediction was that
PPO's per-move credit would teach it to spend Nopes on things that matter.

Nope usage exploded. It is the single largest behavioral change in the corpus:

| | EARLY | MID | LATE |
|---|---|---|---|
| Nopes per game | 0.116 | 0.916 | **1.281** |
| P(play Nope given the chance) | 1.1% | 13.0% | **83.8%** |

An eleven-fold increase. PPO went from hoarding its Nope cards to spending them
on sight. And then:

| What the Nope was cast on | EARLY | MID | LATE |
|---|---|---|---|
| A cat-pair combo (low value) | 25.2% | 20.6% | 22.4% |
| A Favor (low value) | 12.0% | 14.4% | **18.2%** |
| See The Future (low value) | 16.9% | 17.0% | 16.2% |
| **An ATTACK (high value)** | **12.3%** | 13.5% | **12.5%** |
| A Shuffle, a Skip, or another Nope | 33.6% | 34.5% | 30.7% |

The target distribution is frozen. Noping an Attack, which forces the agent to
take two extra turns and is the most damaging thing an opponent can do to it,
sits at 12.3% early and 12.5% late. Noping a harmless Favor **rises** from 12.0%
to 18.2%. After 250,000 games the distribution of what PPO nopes has barely moved, and
the shifts that did occur went the wrong way.

So the blog was half right about the mechanism and wrong about the outcome. PPO
did learn something about Nopes, but what it learned was the coarse,
frequency-level fact ("Nope cards are worth playing") and not the fine,
conditional fact ("this Nope is worth more than that one"). That is precisely
the kind of distinction GAE was supposed to deliver, and for this particular
sub-skill it did not.

### The game where it costs PPO the win

`phase_1-ppo-games_0249000-0249999-20260922_025259.log`, GAME 249433, a game
PPO lost after 250,000 episodes of training:

```
 22  [P0 ppo] Play NOPE!              <- spends its Nope on a cat-pair combo
 23  [P2 player_2] Draw from top
 24  [P2 player_2] Insert EK at slot 6
 25  [P0 ppo] Draw from top
 26  [P1 player_1] Draw from top
 27  [P2 player_2] Play ATTACK        <- the Nope-worthy move arrives
 28  [P0 ppo] Play Cat Pair combo         and PPO has nothing left to answer with
 29  [P0 ppo] Draw from top           <- first of two forced draws; hits the kitten
 30  [P0 ppo] Insert EK at slot 0     <- buries it on TOP of the deck
 31  [P0 ppo] Draw from top           <- second forced draw: pulls back its own kitten
```

Line 22 is the wasted Nope, cast on the most common and least dangerous target
in the data. Line 27 is the Attack that actually mattered, arriving five plies
later, with PPO's Nope already spent. Line 30 is a second, separate failure
worth its own section. PPO never appears in the log again; the game runs
fourteen more steps without it.

### The slot-0 boomerang, a genuinely new finding

Nothing in the blog anticipated this, and it turned up independently in PPO's,
GRPO's and DPO's logs.

When a player defuses the kitten they choose where to reinsert it. Slot 0 means
the top of the deck, so the next person to draw gets it. In a four-player game
that next person is an opponent about 94% of the time, which makes slot 0 a
sharp, aggressive choice, and all three agents learned to prefer it.

The 6% case is the problem. If you are under Attack you owe a second turn, so
*you* are the next person to draw. Putting the kitten on top then is suicide.

| | PPO late | GRPO late |
|---|---|---|
| Share of defuses placed at slot 0 | 50.2% | 75.4% |
| Of those, the agent itself draws next | 3.5% | 11.4% |
| Win-rate cost when it happens | -5.1 points | fatal in 206 games |
| Share of all the agent's losses | - | **10.7%** |

For GRPO the number is startling: **learning the slot-0 heuristic made it kill
itself more often than before it learned anything**, from 51 self-inflicted
deaths per 1,000 games early to 87 at mid-training, settling at 69 late. One in
ten of GRPO's losses is this exact self-own.

PPO is better at it, and getting better: its self-hit rate halved from 6.5% to
3.5% and the cost fell from -13.7 points to -5.1. That difference between the
two agents, on a tactic that requires conditioning on a single bit of state
("do I owe another draw?"), is the fine-tactics claim showing up in the one
place it can be cleanly measured.

### The game where PPO plays beautifully

For balance, here is late-training PPO at its best.
`phase_1-ppo-games_0249000-0249999-20260922_025259.log`, GAME 249579:

```
 26  [P3 player_3] Play ATTACK            <- PPO now owes two draws
 27  [P0 ppo] Play Favor -> Player 3      <- before drawing, it robs the attacker
 28  [P3 player_3] Give DEFUSE (favor)    <- and takes a Defuse
 29  [P0 ppo] Play SEE_THE_FUTURE         <- only now does it buy information
 30  [P0 ppo] Draw from top               <- first forced draw, safe
 31  [P0 ppo] Draw from top               <- second forced draw: the kitten
 32  [P0 ppo] Insert EK at slot 7         <- not slot 0: it owes no further draws,
                                             but burying mid-deck keeps it in play
```

The ordering is what makes this good, and it is the ordering a GAE-trained
agent should discover: get insurance, then buy information, then take the risk.
Being attacked raises the value of a Defuse, and PPO played Favor into the
attacker before drawing. (It could not have known the attacker held a Defuse;
hand contents are not observable. What the log shows is a Favor played at the
right moment, which happened to land the best card in the game.) Then at the
last line it declines the slot-0 habit, because the aggressive placement buys
nothing when no opponent is about to draw. PPO won this game, and the outcome
was decided in those six moves.

---

# GRPO: the entropy collapse, located

The blog predicted GRPO would be the robust, stable one: P1-GRPO-11 (line 1398)
*"GRPO might be more robust to the noise (it only cares about who won)"*, and
P1-GRPO-07 (line 596) *"GRPO just needs more games than PPO to get there."* The
theory, from the DeepSeekMath paper, predicts the opposite risk: with no entropy
bonus in the objective and advantage broadcast uniformly across a game, entropy
should fall monotonically and learning should stop when it does.

The theory won, and the logs show exactly where the collapse happened.

### CONFIRMED and then some: the collapse is real, and it lives in a single decision

The headline training metric was policy entropy falling from 0.734 to **0.075**.
I assumed that was diffuse, a general sharpening everywhere. It is not. Look at
GRPO's Nope decision in isolation, conditioning on the agent actually having the
choice:

| | EARLY | MID | LATE |
|---|---|---|---|
| P(play Nope given the chance) | 31.8% | 34.7% | **98.5%** |
| Entropy of that binary choice | **0.625 nats** | 0.645 | **0.077 nats** |

**0.625 to 0.077.** The globally logged policy entropy over the same run went
from roughly 0.73 to 0.075. The endpoints land in the same place, and the nope
decision is the one recurring context where a collapse of that size is
visible, which makes it the leading candidate for where most of the global
collapse lives. I have not decomposed the global number across every context,
so treat "essentially all of it is the nope decision" as the best available
reading rather than a proven accounting.

It is also *bistable* rather than smoothly decaying. Tracked chunk by chunk, the
policy flips between "almost never nope" (around 3%) and "always nope" (around
98%), with the binary entropy below 0.10 in 57% of the chunks between episodes
125,000 and 199,000. That is bang-bang oscillation, and it is what you expect
when the credit signal cannot distinguish the cases.

### CONFIRMED: three actions went extinct

| Share of GRPO's moves | EARLY | LATE |
|---|---|---|
| See The Future | 1.38% | **0.05%** |
| Shuffle | 5.76% | **0.09%** |
| Pass (no nope) | 13.36% | **0.12%** |

GRPO played See The Future **23 times in 3,000 games**. PPO, DPO, SAC and DREAM
played it between 1,935 and 2,759 times over the same number of games. And on
all 23 occasions, the very next move was a blind draw: **P(draw after peek) =
100.0%**. The agent still occasionally buys information and then never, not
once, acts on it.

This is the sharpest possible illustration of the credit-assignment argument.
See The Future pays off only through the move that follows it. Under GRPO every
move in a won game gets the same credit, so a peek-then-escape is rewarded
exactly as much as a peek-then-blind-draw, and there is no gradient that
separates them. With nothing to distinguish the useful case, the card's net
value collapses to its cost, and the policy drops it. Both halves of that
prediction, the extinction and the 100% blind-draw rate, are in the data.

### What GRPO became instead

With its information tools gone, GRPO converged on aggression:

| | EARLY | LATE |
|---|---|---|
| Attacks per game | 0.673 | **1.125** |
| Skips per game | 0.54 | 1.04 |
| Most common opening | Favor (26.6%) | **ATTACK (47.6%)** |

It is the only one of the five agents whose first move is not a draw. The result
is a blunt instrument: open with Attack, nope everything reflexively, draw, and
put the kitten on top. The style is coherent and it is clearly *learned*, but it
plateaued at 35.8% in four-player self-play (chance is 25%), fourth of five on
that measure and second of five on win rate against random.

### REFUTED: "GRPO just needs more games"

Part 1 predicted GRPO would be slower but would get there. It did not get there,
and more games would not have helped. Win rate by training block:

```
episodes 0-5k      31.1%
episodes 5k-54k    32.8%
episodes 55k-124k  31.8%
episodes 125k-199k 34.2%
episodes 200k-249k 35.4%
```

Essentially all of the learning happens in the first 5,000 episodes. The
remaining 245,000 episodes buy **4.3 percentage points**, and the policy spends
them converting variety into determinism: opening prefixes shrink from 366
distinct 3-move sequences to 178, every situational response entropy falls
between 8% and 35%, and the defuse choice goes from a 23-way decision to
effectively a 2-way one (entropy 2.00 nats down to 0.75).

This is the correction the blog needs. The cost of coarse credit is not slower
convergence to the same place. It is **premature convergence to a worse place**,
because without a per-move signal the policy cannot tell which of its sixteen
moves per game earned the win, so it sharpens whatever correlates and loses the
tools whose value is conditional.

### A late GRPO game, start to finish

`phase_1-grpo-games_0249000-0249999-20260922_025259.log`, GAME 249654, P0's
moves only:

```
step  0  [P0 grpo] Play ATTACK            <- the modal opening, 47.6% of games
step  5  [P0 grpo] Play NOPE!             <- the only nope opportunity, taken
step 15  [P0 grpo] Play Cat Pair combo
step 16  [P0 grpo] Play SKIP
step 26  [P0 grpo] Draw from top
step 35  [P0 grpo] Draw from top
step 45  [P0 grpo] Draw from top
step 49  [P0 grpo] Draw from top
step 50  [P0 grpo] Draw from top
step 51  [P0 grpo] Insert EK at slot 0
step 58  [P0 grpo] Draw from top
step 59  [P0 grpo] Insert EK at slot 0    <- identical placement, no adaptation
step 64  [P0 grpo] Draw from top
step 69  [P0 grpo] Draw from top
```

No See The Future, no Shuffle, not a single Pass. The endgame is a pure draw
loop. Both defuses go to slot 0 without reference to the board. This is what a
collapsed policy looks like when you read it move by move.

---

# SAC: the replay buffer paid off exactly as promised, and then charged rent

Two blog claims, both from part 1. P1-SAC-05 (line 835): *"This makes SAC the
most sample-efficient agent in the roster."* P1-SAC-01 and P1-SAC-09: the
max-entropy objective keeps it mixed and therefore hard to read.

### CONFIRMED, dramatically: 89% of SAC's lifetime learning happens in the first 11,000 games

| Games played | 0-999 | 1k-2k | 2k-3k | 5k-6k | 10k-11k | 124k-127k | 247k-250k |
|---|---|---|---|---|---|---|---|
| Win rate (chance 0.25) | **33.8%** | 40.4% | 40.7% | 44.5% | **49.4%** | 50.8% | **51.4%** |

SAC is 8.8 points above chance in its **first thousand games**, reaches 49.4% by
game 11,000, and then gains **2.0 points over the next 239,000 games**. That is
89% of its total improvement in 4% of its training.

Every supporting metric moves on the same clock. Mean game length does 96% of
its convergence by game 6,000. Slot-0 defuse placement jumps from 38.9% to 50.5%
in a single chunk and then does not move again for 249 chunks.

The replay-buffer prediction is confirmed as precisely as a log can confirm it.
Here is SAC at **game 42**, its forty-third game ever played:

```
[P0 sac] Play SEE_THE_FUTURE        <- look
[P0 sac] Draw from top              <- then act. The correct pairing already.
...
[P3 player_3] Play ATTACK           <- SAC now owes two draws
[P0 sac] Play Favor -> Player 1     <- it robs a player first
[P1 player_1] Give DEFUSE (favor)   <- and takes a Defuse
[P0 sac] Draw from top
[P0 sac] Draw from top              <- takes both forced draws insured
```

That is the same get-insurance-before-forced-risk pattern PPO found after
249,000 games. SAC found it after 42. One transition resampled hundreds of times
out of a 100,000-slot buffer is a genuinely different learning regime, and it
shows.

### CONFIRMED: the entropy stayed, exactly as advertised

SAC's action-mix entropy falls **3.6%** across the entire run, from 1.974 to
1.904 nats, which is 77% of the theoretical maximum. Its response to an opponent
Attack gets *more* varied over training (1.625 to 1.753 nats), and its top
response to that situation never exceeds 45%. Against an opponent's Favor it
still nopes 22.7% of the time at the end of training, having neither committed
to always-nope nor to never-nope.

One detail is a lovely confirmation of the auto-tuned temperature. SAC's opening
entropy is **non-monotone**: it falls to 0.636 nats around game 50,000 and then
*rebounds* to about 0.89 and stays there. That is the alpha thermostat pushing
back when the policy gets too sharp, which is exactly the mechanism P1-SAC-10
described and which GRPO, having no such term, entirely lacks.

Here is what sustained mixing looks like in one 25-line window of a late game
(`phase_1-sac-games_0249000-0249999...`, GAME 249646). Three times an opponent
plays Attack, and SAC answers three different ways:

```
[P3 player_3] Play ATTACK
[P0 sac] Play Favor -> Player 1      <- answer 1: steal a card
...
[P3 player_3] Play ATTACK
[P0 sac] Pass (no nope)              <- answer 2: absorb it
...
[P2 player_2] Play ATTACK
[P0 sac] Play NOPE!                  <- answer 3: refuse it
```

### REFUTED: mixing is not the same as strategic mixing, and here it is simply noise

The blog's claim was that this unpredictability is *strategically* valuable
(P1-SAC-17, line 1400: *"SAC might be the hardest to play against"*). The
measurements say the retained entropy is sitting in places where a correct
answer exists.

Three diagnostics, all late in training:

1. **P(draw after own See The Future) is 62.8% at game 1,000 and 65.7% at game
   250,000.** A quarter of a million games bought 2.9 points on the single most
   obviously correct conditional in the game. Meanwhile See The Future usage
   *fell* 37%.
2. **Nope targeting is at 93% of maximum entropy** (1.808 nats against a
   ceiling of 1.946). SAC nopes cat combos, shuffles and attacks at nearly
   indistinguishable rates.
3. **A specific self-sabotage gets more common with training.** Playing See The
   Future and then immediately Shuffling destroys the information just bought.
   SAC does this on 5.78% of peeks early and **6.98% late**, and games containing
   it are won 32.8% of the time against an overall 51.4%, an 18.6-point swing.

Here is that blunder ending a late game
(`phase_1-sac-games_0249000-0249999...`, GAME 249811), with all three defuses
already spent:

```
[P0 sac] Insert EK at slot 0        <- correct: bomb on top for the next player
[P1 player_1] Draw from top
[P2 player_2] Draw from top
[P0 sac] Play SEE_THE_FUTURE        <- correct: with no defuse left, look first
[P2 player_2] Pass (no nope)
[P0 sac] Play SHUFFLE               <- erases the information AND its own trap
[P2 player_2] Pass (no nope)
[P0 sac] Draw from top              <- blind draw, no defuse: dead
--- GAME 249811 OVER in 57 steps | winner=P2 player_2 ---
```

Two correct moves followed by one that throws away the second. By this point
the slot-0 trap has already done its work: P1 drew that kitten two plies
earlier and never appears in the log again. What the Shuffle destroys is the
peek, at the one moment in the game when SAC has no defuse and uncertainty is
fatal. It paid a card for information and then paid a second card to delete
it.

### The revised intuition

SAC's plateau at 51% is not the task's ceiling. It is the entropy floor. The
max-entropy objective bought the fastest start in the roster and then levied a
permanent tax: a single blunder class, at a 7% rate, accounts for roughly a
1.3-point drag on the final win rate, and the 2.0 points SAC gained across its
last 239,000 games are about the same size as the tax. The blog was right that
mixing is valuable in a bluffing game. It was wrong to assume the agent would
mix *where mixing helps*. Entropy applied uniformly is not a strategy, it is a
tax paid evenly across decisions that deserve it and decisions that do not.


---

# DPO: it learned a habit, and the habit has no judgment attached

The blog was unusually specific here. P1-DPO-11 (part 1, line 818): *"It cannot
say 'this specific Nope card play was brilliant.' It can only say 'games where
I played more Nope cards tended to win more often.'"* That is a precise,
falsifiable prediction about what trajectory-level preference can and cannot
teach, and the data vindicates it almost word for word.

### CONFIRMED, and this is the sharpest confirmation of a blog prediction in the study

Watch two numbers move in opposite directions.

**How often DPO nopes, given the opportunity:**

| | EARLY | MID | LATE |
|---|---|---|---|
| P(play Nope given a window) | 4.3% | 23.6% | **27.6%** |

A 6.4-fold increase. The habit was learned, exactly as predicted.

**How well it chooses, in the same windows:**

| Opponent action being noped | EARLY | LATE |
|---|---|---|
| Cat Pair combo (harmless) | 4.84% | **32.78%** |
| Favor (usually harmless) | 3.57% | 31.72% |
| **Shuffle (harmless)** | 4.74% | **29.13%** |
| **ATTACK (the dangerous one)** | **5.10%** | **26.79%** |
| Coefficient of variation across contexts | 0.290 | **0.152** |

Read the last two rows together. Late-training DPO nopes a harmless Shuffle
**more often** than it nopes an Attack. The discrimination ratio, Nope-on-Attack
divided by Nope-on-Shuffle, starts at 1.08 and ends at **0.92**: it crossed
below one. And the spread across contexts, measured as coefficient of
variation, **halved** from 0.290 to 0.152, meaning the policy became *more*
uniform across situations even as it became far more active.

The rate went up 6.4 times. The judgment went down. That is "games where I
played more Nope cards tended to win" implemented literally.

### CONFIRMED: the one unambiguous blunder never improved

Playing See The Future and then immediately Shuffling destroys the information
you just paid for. There is no board state where it is correct. It is the
easiest possible test of whether an agent can evaluate a single move.

| | EARLY | MID | LATE |
|---|---|---|---|
| Share of peeks followed by own Shuffle | 14.89% | 13.28% | **15.58%** |

Change from start to end: **+0.68 points, p = 0.51**. Across 250,000 games, no
improvement whatsoever. One peek in six is still self-nullified. The
trajectory-level objective assigns no credit to steps individually, so this
local contradiction is simply invisible to it.

### REFUTED: the macro claim does not hold for most cards

The prediction was that broadly good cards would see rising usage. Only Nope
did. Per P0 turn, Skip plus Attack plus See The Future went **17.2% to 18.7% to
16.3%**, which is *lower* at the end than at the start. Skip fell from 6.1% to
5.0%, Attack from 4.4% to 3.9%, and the share of games containing any attack
fell from 39.2% to 35.3%.

So the honest version of the blog's claim is narrower than what I wrote: DPO
learns the *frequency* of whichever single action most reliably correlates with
winning, and in this environment that happened to be Nope. It did not learn a
general "play good cards more" policy.

### NEW: DPO's answer to a hard decision is to stop making it

Nothing in the blog predicted this and it is a clean consequence of mode
seeking. Cat Triple combo, the rarest voluntary action, fell **sevenfold**, from
0.058 to 0.0083 plays per game (just 25 occurrences in 3,000 late games), and
the distribution of what follows it stayed at 76% of maximum disorder. Defuse
slot support collapsed from **20 distinct slots to 4**.

Faced with a situation too rare to get a reliable preference signal about, DPO
did not learn to handle it. It pruned the branch. That is mode seeking doing
exactly what the DPO literature says it does, expressed as a card-game policy.

### The two games side by side

A late game DPO **won**, showing real macro competence
(`phase_1-dpo-games_0249000-0249999...`, GAME 249000):

```
[P0 dpo] Play SEE_THE_FUTURE      <- buys information
[P0 dpo] Draw from top            <- and uses it
...
[P1 player_1] Insert EK at slot 0 <- opponent arms the top card
[P0 dpo] Play SKIP                <- declines to draw the known kitten
[P1 player_1] Draw from top       <- and is forced into its own trap
--- GAME 249000 OVER in 62 steps | winner=P0 dpo ---
```

A late game DPO **lost**, showing the micro failures
(`phase_1-dpo-games_0249000-0249999...`, GAME 249077):

```
[P1 player_1] Play SHUFFLE
[P0 dpo] Play NOPE!               <- wasted on a harmless Shuffle
[P2 player_2] Play ATTACK
[P1 player_1] Play NOPE!          <- a scripted opponent shows the right answer
...
[P0 dpo] Play SEE_THE_FUTURE      <- buys information
[P0 dpo] Play SHUFFLE             <- destroys it one move later
[P0 dpo] Draw from top            <- draws blind, two cards spent for nothing
```

The second excerpt contains both failures in eight lines, and a non-learning
scripted opponent demonstrating the correct Nope discipline that DPO never
acquired in a quarter of a million games.

---

# DREAM: the predictions were wrong, and the real story is more interesting

This is where I was most confident and most mistaken. The blog said DREAM would
converge toward a mixed, hard-to-exploit strategy (P1-DREAM-24, line 1401:
*"DREAM might find strategies that nobody can exploit"*). The theory agent, more
cautiously, predicted a specific failure: that near-zero counterfactual values
would collapse regret matching toward *uniform random* play.

**Both were refuted by the same measurement, in the same direction.**

### REFUTED: DREAM is the least mixed agent at the table, not the most

| | DREAM (P0) | The three opponents it faces |
|---|---|---|
| Action entropy, early | 1.508 nats | 1.545 |
| Action entropy, late | **1.432 nats** | 1.551 |
| Distance from uniform (KL), early | 0.572 | 0.534 |
| Distance from uniform (KL), late | **0.648** | 0.525 |

DREAM moves **away** from uniform over training, not toward it: the KL rises
from 0.572 to 0.648, with a t-statistic of +8.18 across 250 chunks. The defuse histogram, which
is the cleanest test because the full menu of slots is always available, goes
from nearly flat to sharply peaked: slot 0 rises from 29.3% to 43.0% and the
entropy falls from 2.52 to 2.27 nats.

Every quantitative prediction of the degeneration hypothesis fires the wrong
way. DREAM is not dissolving into randomness. It is sharpening.

### CONFIRMED, strongly: equilibrium play does not exploit

This half of the theory held up beautifully, and it explains DREAM's last-place
finish better than anything in the blog.

| | EARLY | LATE |
|---|---|---|
| Attacks per game | 0.842 | **0.716** (down 15%) |
| Favor targeting across three opponents | 31.7 / 35.7 / 32.6 | 40.1 / 28.4 / 31.5 |
| Mean game length | 68.9 steps | 68.8 steps |

DREAM's aggression **falls** as its skill rises. Its targeting stays within
seven points of a uniform split. Its game length does not move at all, meaning
it never converts an advantage into a faster kill. Here is the defensive core
of a late game it won, ten of its twenty-nine moves
(`phase_1-dream-games_0247000-0247999...`, GAME 247508, 73 steps):

```
[P0 dream] Draw from top
[P0 dream] Insert EK at slot 0     <- arm the trap
[P0 dream] Draw from top
[P0 dream] Insert EK at slot 0     <- again
[P2 player_2] Play Favor -> Player 0
[P0 dream] Play NOPE!              <- refuse a theft aimed at itself
[P3 player_3] Play ATTACK
[P0 dream] Play NOPE!              <- refuse an attack aimed at itself
[P0 dream] Draw from top
[P0 dream] Insert EK at slot 0
```

Across the whole game DREAM plays **no Attack at all**, and two of its three
Nopes are purely self-protective (the third cancels an opponent's Skip). It
wins **by not dying**, which is precisely what a strategy optimized for
not-losing rather than for winning looks like. The blog framed
unexploitability as an advantage; in a four-player game against exploitable
opponents, declining to exploit them is just leaving points on the table.

### NEW, and the most important finding about DREAM: it is context-blind from the very first game

This replaces both the blog's intuition and the theory's degeneration story.
Measure how much DREAM's choice of action depends on the situation it is in,
using mutual information between context and action:

| | EARLY | Q1 | MID | LATE |
|---|---|---|---|---|
| Mutual information (context; action) | 0.0082 nats | 0.0037 | 0.0041 | 0.0055 |
| **As a share of total action entropy** | **0.61%** | 0.28% | 0.32% | **0.43%** |

Under one percent. In every window, including the first. DREAM's policy is
roughly **99% an unconditional marginal distribution** from the beginning of
training, and it stays that way. It is not that DREAM lost its context
sensitivity; it never had any to lose.

So the ceiling is not uniformity and it is not exploitability. DREAM learned a
fixed recipe, play fewer cards, draw more, always defuse to slot 0, nope
reactively, which is worth about ten points above chance, and then stopped,
because essentially none of its capacity goes into conditioning on the board.
The same policy sampled twice produces a clean defensive win in one game and
this in another (GAME 247328, a loss):

```
[P3 player_3] Play ATTACK
[P0 dream] Play SEE_THE_FUTURE   <- answers an attack with information, not escape
[P3 player_3] Play NOPE!         <- which is cancelled anyway
...
[P0 dream] Play SEE_THE_FUTURE   <- buys information again
[P0 dream] Play SHUFFLE          <- and destroys it
[P0 dream] Draw from top
```

Nothing distinguishes the two games in DREAM's policy. The marginal still
assigns about 4% to Shuffle after a peek, and nothing in the network knows the
difference between the two situations.

---

# Phase 2: what one million league games actually taught the super-agent

Everything above is Phase 1. The super-agent starts as a distilled copy of all
five teachers plus a rule-based bot, then plays a million league games. This
section is about the GRPO branch, which produced the champion.

### Verified: the blocked matchmaking works exactly as designed

The paper's core method claim is that one matchmaking decision is held for a
block of 64 games so that the block can serve as a GRPO group. Across all
1,000,000 games there are 15,168 runs of consecutive same-opponent games:

| Run length | Share of runs |
|---|---|
| 64 | **97.1%** |
| 128 | 2.8% |
| 192 or 320 | 0.1% |

**Every single run length is an exact multiple of 64, with zero exceptions.**
The longer runs are consecutive independent blocks that happened to redraw the
same opponent. The mechanism is doing precisely what it says on the tin.

### The opponent pool becomes a hall of mirrors, and the agent does not forget

| Games | vs random | vs rule_based | vs teachers | vs own snapshots |
|---|---|---|---|---|
| First 100k | 6.6% | 6.4% | 49.4% | 37.6% |
| Last 100k | 0.7% | 0.6% | 4.4% | **94.3%** |

By the end, 94% of games are against frozen copies of the agent's own past.
This is exactly the setup that should produce forgetting, and it did not:

| Win rate | First 100k | Last 100k |
|---|---|---|
| vs random | 85.3% | **85.2%** |
| vs rule_based | 90.5% | **89.4%** |
| vs teachers | 77.1% | **81.8%** |
| vs own snapshots | 74.8% | **78.4%** |

Flat against the fixed external opponents, rising against the teachers, rising
against its own history. (A note on the snapshot number, which I expected to sit
near 50%: the pool samples uniformly across all 99 historical checkpoints, so
the median opponent is much weaker than the current policy, and the learner
always holds the first-move seat. The league is a broad historical gauntlet, not
a self-balancing ladder.)

### Three behaviors the league changed, and one it did not

(A note on numbers in this section versus the super-agent section further down:
these come from the **league training logs**, where the "before" window is the
first 3,000 league games, by which point the agent has already taken a few
updates. The later section measures the **saved distilled checkpoint** in
tournament games. The two therefore differ slightly on the same quantities, for
example a starting mean insert slot of 2.12 here against 3.44 there. Both are
reported as measured; neither has been adjusted to match the other.)

**1. The kitten went from hiding place to weapon.** This is the single biggest
change, and it is nearly total:

| | After distillation | After 1M league games |
|---|---|---|
| Mean defuse slot | 2.12 | **0.019** |
| Share placed at slot 0 | 79.4% | **99.83%** |

Slot 0 means the kitten goes straight back on top for the opponent to draw. The
distilled copy buried it; the league-trained agent arms it, essentially always,
and the transition completes within the first 100,000 games.

**2. Noping went from reflex to resource.** The distilled student noped **91.2%**
of every opportunity it was given. The league-trained agent nopes **54.5%**, and
crucially it varies that rate by opponent (see below). It learned to hold cards
in reserve.

**3. See The Future was abandoned, for a good reason.** Usage fell 54%, from
1.15 to 0.52 per game. This looks like the GRPO pathology from Phase 1 until you
notice the interaction: if you always place the kitten at slot 0 yourself, you
already know what the top card is. Scouting is redundant when you armed the
trap. The agent did not lose a capability; it made one unnecessary.

**4. What it did not learn: which Nopes matter.** The valuable-nope share, Attack
versus Favor targeting, went from 0.458 to 0.498. Flat. Across every agent and
both phases of this project, in 3.3 million logged games, **not one policy
ever learned to prefer noping an Attack over noping a Favor.**

### The league produced genuine opponent-adaptive play

This did not exist after distillation and it is the clearest evidence that the
league stage taught something qualitatively new. Measuring how differently the
agent plays against different opponent types (total variation distance between
action mixes, averaged over all pairs):

| | First 100k | Last 100k |
|---|---|---|
| Mean pairwise distance | 0.067 | **0.104** (+55%) |

Every one of the six pairwise distances grew. And the adaptation is
interpretable as effort metering:

| Late-training behavior | vs random | vs a near-peer snapshot |
|---|---|---|
| Nope rate | 14.7% | **57.1%** |
| Attacks per game | 0.31 | **0.71** |
| See The Future per game | 0.31 | **0.83** |
| Mean defuse slot | 0.63 | **0.087** |

Against a weak opponent it coasts. Against a copy of itself it nopes four times
as often, scouts nearly three times as much, and places the kitten almost
perfectly. After distillation the nope rate was 0.99 against *everyone* alike.

### One game that shows all of it

`phase_2-super_agent-grpo-games_0999000-0999999...`, GAME 999955, the champion
against a mid-training snapshot of itself, 17 steps:

```
[P0 super_agent] Draw from top
[P0 super_agent] Insert EK at slot 0          <- arms the trap
[P1 snapshot_500224] Play SEE_THE_FUTURE
[P0 super_agent] Play NOPE!                   <- denies the scout
[P1 snapshot_500224] Play SEE_THE_FUTURE
[P0 super_agent] Play NOPE!                   <- denies it again
[P1 snapshot_500224] Play SKIP
[P0 super_agent] Play NOPE!                   <- denies the escape
[P1 snapshot_500224] Play ATTACK
[P0 super_agent] Play ATTACK                  <- counter-attack, not a fourth Nope
[P1 snapshot_500224] Draw from top
[P1 snapshot_500224] Insert EK at slot 0
[P1 snapshot_500224] Draw from top
--- GAME 999955 OVER in 17 steps | winner=P0 super_agent ---
```

The agent arms the top card, then spends three Nopes in a row shutting down
every escape its opponent attempts: scout, scout again, skip. Then, when the
opponent plays Attack to bounce the forced draw back, it answers with its own
Attack rather than a fourth Nope, which both returns the obligation and stacks
it. The opponent now owes two draws into a deck it knows is poisoned. It defuses
the first, mirrors the slot-0 policy it shares with the champion, and
immediately draws its own kitten on the second forced turn.

The conserved Nopes, the effort metering, the slot-0 trap and the tempo
counter-attack are all behaviors the league added on top of distillation, in one
seventeen-step game.


---

# The teachers face each other: PPO's information channel, measured

Phase-1 win rates are all measured against a random opponent, which is a weak
instrument. The tournament put the two best teachers against each other for 300
games with alternating seats. **PPO beat GRPO 220 to 80, or 73.3%.**

More useful than the score is what the move logs show about *how*.

| Per-game behavior in the 300 head-to-head games | GRPO | PPO |
|---|---|---|
| See The Future played per game | **0.02** | **1.04** |
| Attack as a share of its turns | **8.0%** | 1.1% |
| Skip as a share of its turns | 7.7% | 2.3% |
| Kitten encounters per game | 2.14 | 1.70 |
| **Survived the kittens it drew** | **65.8%** | **84.3%** |

And here is the single number that validates the blog's central PPO claim:

| Probability the next draw hits a kitten | GRPO | PPO |
|---|---|---|
| Drawing with no recent peek | 14.15% | 9.65% |
| **Drawing immediately after its own See The Future** | **16.67%** | **3.54%** |

PPO's post-peek draws are **2.7 times safer** than its blind draws. It looks,
and when it does not like what it sees it does something else: after a peek it
declines to draw 51.7% of the time, choosing Skip (25.6%), Shuffle (16.2%) or
Attack (6.8%) instead.

GRPO's post-peek draws are *more* dangerous than its blind ones, which sounds
impossible until you see the sample size: it played See The Future **six times
in 300 games** and drew every single time. The number is noise around a policy
that has abandoned the card.

This is P1-PPO-19, *"PPO might nail the tactical details,"* confirmed with a
causal chain you can follow move by move: play the information card, read the
result, change the decision, take 2.7 times less risk, survive 84% of kittens
instead of 66%, win 73% of the games.

### The Nope discovery that contradicts everything I assumed

I expected GRPO to be the undiscriminating one. The opposite is true, in a way
that makes the situation worse rather than better:

| Probability of noping, given the opponent played... | GRPO | PPO |
|---|---|---|
| An **Attack** (the dangerous one) | **0 out of 88** | 29% |
| A Favor | 35% | 27% |
| A Cat Pair combo | 33% | 25% |
| A Cat Triple combo | 56% | - |
| A Skip | 5% | 25% |

GRPO *is* selective. It nopes card-advantage plays heavily and tempo plays
almost never. But it has learned the **wrong** selection rule: it never, not
once in eighty-eight opportunities, noped an Attack. Attacks are the single most
damaging thing an opponent can do, forcing two draws at 14% kitten risk each.
GRPO protects its hand and ignores threats to its life.

PPO is nearly uniform at 25 to 29% across everything, which is the
undiscriminating policy I predicted GRPO would have. So both agents fail the
Nope test, but for opposite reasons: PPO taxes everything equally, GRPO
discriminates sharply in a direction that costs it games.

### The slot-0 discrimination, where the two teachers separate cleanly

| Kitten reinsertion behavior | GRPO | PPO |
|---|---|---|
| Share placed at slot 0 (top of deck) | 75.7% | 45.5% |
| Of those, the **opponent** draws it next | 59.1% | **93.4%** |
| Of those, **the agent itself** draws it back | **40.9%** | **6.6%** |

Both learned that slot 0 is the aggressive placement. Only PPO learned *when*.
GRPO fires the move as an unconditional reflex and catches its own kitten more
than 40% of the time, because it places at slot 0 while it still owes a turn
from an Attack. PPO checks first.

That one conditional, requiring a single bit of state, accounts for most of the
gap in defuse survival (84.3% against 65.8%) and is the cleanest evidence in the
project that per-move credit buys conditional tactics that whole-game credit
does not.

---

# The rule-based bot finished below random, and the reason is worth the detour

In the final tournament the scripted heuristic bot rated **901** and the uniform
random agent rated **989**. A hand-written strategy lost to coin flips, across
4,200 games each. That demanded an explanation, and the move logs give a
complete one.

It is not an intransitivity artifact. The rule-based bot is worse than random
against **11 of their 13 common opponents**, and loses the direct match 37.3% to
62.7%.

Its entire voluntary repertoire across 7,607 decisions:

| | Draw | See The Future | Shuffle | Skip | Attack | Favor | Cat combos |
|---|---|---|---|---|---|---|---|
| Share | 82.2% | 10.0% | 7.7% | 0.05% | **0** | **0** | **0** |

Three actions, 0.855 bits of entropy, the most predictable entrant in the
tournament. Five concrete failures follow from it:

**1. It never plays a card that avoids a draw.** Skip, Attack, Favor and the cat
combos are exactly the actions that end a turn without drawing. It used them 4
times in 7,607 decisions. Consequence: **20.9 draws per game against random's
14.3**, and 2.14 kitten encounters per game against 1.50. It loses on dice
because it takes 45% more rolls.

**2. It plays the most See The Future of any entrant and then ignores it.** 2.53
peeks per game, the highest in the tournament, followed by a draw **88.7%** of
the time. Its post-peek kitten rate is 7.6% against a 10.6% baseline, a 1.4x
improvement, where PPO gets 2.7x from the same card.

**3. It donates its Attacks.** When Favored, it gives away an **Attack 59.6%**
of the time and a Skip another 24.7%: 84% of everything it surrenders is a tempo
card it was hoarding and would never have played. Measured consequence: random
plays **2.64 Attacks per game against it**, versus 1.66 against GRPO and 1.70
against PPO, a 55% higher rate financed entirely by these gifts, and every
Attack forces the bot to draw twice.

**4. It never plays Favor, so it is the only entrant that lets random keep its
Defuse.** GRPO extracts 75 Defuses from random over 300 games, PPO extracts 76,
the rule-based bot extracts **zero**. Random's defuse survival is 75.2% against
the bot and 53 to 56% against the teachers.

**5. Its kitten placement is both passive and self-harming.** It buries the
kitten at slot 4 or deeper 65.3% of the time, throwing away a free kill, and
when it does place on top it is mid-double-turn 22.2% of the time and redraws
its own kitten.

The lesson generalizes beyond this project: **an exploitable deterministic
heuristic can be worse than noise, because noise at least plays the whole card
set.** Random's unpredictability is not a strategy, but it denies the opponent
a stable pattern to farm, and its willingness to use every card means it
occasionally does the right thing. The bot's three-action policy is legible,
exploitable, and never does the right thing at all.

---

# Cross-cutting findings

Four things showed up in every agent's logs, and all four are new. None of them
was predicted in the blog.

### 1. No policy learned which Nopes matter, and the reason is mechanical, not mysterious

The negative result is robust. Across five Phase-1 specialists, two Phase-2
league branches and 3.3 million logged games, no policy learned to prefer
noping an Attack over noping a harmless Favor. Conditioning properly on
actually being offered the choice, PPO nopes 82.1% of Attacks and 84.2% of
everything (selectivity -2.1 points, not significant); the other four are the
same to within 3 points.

My first explanation was that a Nope's value is counterfactual and therefore
unlearnable. That is probably still true in part, but the logs reveal a much
more concrete cause, and it is a **structural interaction between the engine
and the agents' own spending policy**.

The engine polls the nope window in **seat order**, always starting at player
0, so the learning agent gets first refusal on every opponent action. Combine
that with the reflexive spending every agent learned (PPO nopes 83.8% of
offered windows, GRPO 98.5%) and the consequence is forced:

| Who played the Attack | Attacks played | Noped by PPO | Noped by GRPO |
|---|---|---|---|
| P1, hits P2, harmless to the learner | 841 | **13.8%** | 11.9% |
| P2, hits P3, harmless to the learner | 908 | 4.7% | 4.0% |
| **P3, hits the learner, the dangerous one** | 875 | **2.3%** | **1.9%** |

The three opponents play almost exactly the same number of Attacks, and the
learner nopes the harmless one **six times more often than the one aimed at
itself**. Its Nopes are not allocated by threat; they are allocated by
**arrival order**. Play passes P1, P2, P3 and then back to the learner, so P1's
action is the first opportunity after the learner's own turn and P3's attack is
the last. An agent that spends on sight spends on P1 and is empty by the time
the dangerous attack lands.

That reframes the whole finding. The agents did not fail to learn a subtle
conditional. They learned a *rate* ("Nope cards are worth playing"), and the
rate policy mechanically determines the allocation, pushing it toward exactly
the wrong target. Learning "when" would have required unlearning "always," and
nothing in a sparse terminal reward distinguishes the two.

A useful corollary for the paper: this is not evidence that per-move credit
cannot price a Nope. It is evidence that **reflexive spending forecloses the
decision before credit assignment ever sees it**. Testing the counterfactual
story properly would need an agent whose spending rate is held near 50% so the
allocation question actually arises.

### 2. The slot-0 boomerang: a correct heuristic applied without its precondition

Every agent that learned "put the kitten on top for the next player" learned it
unconditionally, and every agent therefore kills itself with it when it owes a
second draw:

| | Share of defuses at slot 0 | Self-hit rate | Cost |
|---|---|---|---|
| PPO (late) | 50.2% | 7.7% | -5.1 win-rate points |
| GRPO (late) | 75.4% | 11.4% | **10.7% of all its losses** |
| DPO (late) | 92.8% | not measured | - |
| GRPO teacher in tournament | 75.7% | **36.9%** | drives 84.3% vs 65.8% survival gap |
| Rule-based bot | 34.7% | 22.2% | - |

For GRPO, learning the heuristic made it **kill itself more often than before it
learned anything**: 51 self-inflicted deaths per 1,000 games early, 87 at
mid-training, 69 late. The one agent that reduced its self-hit rate over
training is PPO, from 6.5% to 3.5%.

This is a clean, quantitative instance of the coarse-versus-fine credit
distinction, and it is more convincing than the Nope example the blog chose,
because here the agents *did* learn the coarse rule and the difference between
them is entirely in whether they learned its one-bit exception.

**One caveat, added after a stricter statistical pass.** The *self-hit rates*
above are clean behavioral measurements. The *win-rate costs* are only
partially so: a self-hit happens when the agent owes a second draw, which means
it was just attacked, and being attacked is itself bad for your chances. So the
"-5.1 points" figure mixes the cost of the mistake with the cost of the
situation that enabled it. The rate falling from 6.5% to 3.5% over training is
the part I would defend; the exact price tag is softer.

The related claim that shallow placement is simply *better* does not survive
stratification in the four-player games at all: insert depth correlates -0.90
with how far into the game you are, so "placed shallow" is largely a proxy for
"survived to the endgame." Crude numbers say +48 points for PPO; phase-adjusted
they say +1.8 and not significant. That version of the claim holds only in the
2-player tournament, where slot 0 unambiguously means "the opponent draws next"
and the control is within-agent (see the super-agent section).

### 3. Global entropy is a useless training monitor; context-conditional entropy is the real signal

| Agent | Global action entropy, early to late | Opening entropy, early to late |
|---|---|---|
| PPO | 1.775 to 1.802 (**+1.5%**) | 1.566 to 0.292 (**-81%**) |
| GRPO | 1.945 to 1.730 (-11%) | nope-decision entropy 0.625 to **0.077** (-88%) |
| DPO | 1.713 to 1.909 (**+11%**) | distinct 3-move openings 272 to 132 (-51%) |
| SAC | 1.974 to 1.904 (-3.6%) | opening 1.61 down to 0.64, then **rebounds** to 0.88 |

If you watched only the left column across a quarter of a million episodes, you
would conclude almost nothing happened to any agent. The right column shows PPO
collapsing from eight openings to one, GRPO's nope decision going from a genuine
choice to a reflex, and DPO's opening support shrinking by 60%.

The practical recommendation: log entropy **conditioned on recurring decision
contexts**, not marginal entropy over all actions. GRPO's famous 0.65-to-0.075
entropy collapse turned out to be almost entirely one decision, and no global
metric could have told us that.

### 4. Opening determinism predicts strength; action variety predicts weakness

Ranking the five agents and correlating with win rate:

| Ranking by... | Correlation with win rate |
|---|---|
| **Opening determinism** (how committed the first move is) | **+0.90** |
| Nope discrimination ratio | +0.50 (and non-informative, see finding 1) |
| **Action-mix entropy** | **-0.40** |
| See-The-Future-then-draw rate | -0.50 |

The two negative correlations are the interesting ones. DREAM has the highest
action entropy **of the five learners** (2.005 nats over all twelve action
types) and finished last; PPO is mid-pack on that measure and finished first.
In this environment, variety is not exploration; it is indecision. And the
strongest agent converts the *fewest* peeks into immediate draws, because it is
the only one using the peek to choose something else.

A note on which entropy, because two different bases appear in this document
and they point opposite ways. Over all twelve action types, including the
reactive Pass and Give, DREAM is the **most** varied of the five learners
(2.005 nats). Over the eight voluntary turn-actions, compared against the
scripted opponents sitting at the same table, DREAM is the **least** varied
player in the game (1.432 against their 1.551). Both are true and neither is a
typo: DREAM spreads its mass widely across *categories* while being less
willing than a random agent to actually play a card.


---

# A real engine bug, found by reading the logs

Mining the games turned up something I did not expect: all **77 draws across
1,250,000 Phase-1 games were the same bug**, and it is a genuine rule defect,
not a policy quirk. Every one of them ends with ~9,950 identical lines from a
single player.

The trigger is exact, 77 times out of 77:

1. A player plays **Favor** on a target.
2. The nope window resolves with an **even** number of Nopes, so the Favor
   goes through.
3. The **target** was one of the players who noped, and that Nope was its
   **last card**.

Now the engine asks an empty-handed player to hand over a card. What follows is
a chain of individually reasonable behaviors that compose into a deadlock:

```
FAVOR_GIVE phase, empty hand  ->  get_legal_actions returns []
                              ->  action mask is all zeros
                              ->  policy falls back to action 0 (= DRAW)
                              ->  phase guard rejects DRAW as out-of-phase
                              ->  state returned UNCHANGED
                              ->  turn_number never increments
                              ->  the max_turns truncation can never fire
```

That last step is the nasty part. The safety net designed to catch exactly this
situation is defeated, because it triggers on `turn_number >= max_turns` and
`turn_number` is frozen. The game only stops at the external 10,000-step
harness cap, which is why every one of the 77 has precisely 10,000 moves.

Here is the moment, from
`phase_1-dpo-games_0023000-0023999-20260922_025259.log`, GAME 23430:

```
[P3 player_3] Play Favor -> Player 2     <- P3 asks P2 for a card
[P1 player_1] Pass (no nope)
[P2 player_2] Play NOPE!                 <- target nopes with its LAST card
[P1 player_1] Play NOPE!                 <- nope-the-nope: the Favor RESOLVES
[P2 player_2] Draw from top              <- must give a card, has none
[P2 player_2] Draw from top              <- ... and again, 9,981 times
--- GAME 23430 OVER in 10000 steps | DRAW (no winner) ---
```

**Fixed** in `src/environment/game_engine.py`: if the target's hand is empty
when the Favor resolves, the Favor fizzles and play returns to the source
player. Two regression tests now reproduce the exact sequence and assert both
that the engine never enters `FAVOR_GIVE` with an empty-handed target and that
`turn_number` still advances; both fail on the old code and pass on the new.

Rate and scope, for honesty: 1 in roughly 16,200 four-player games (0.006%),
spread evenly across all five agents (dream 17, grpo 16, dpo 15, ppo 15, sac
14) and evenly across training. **Zero occurrences in the 2,000,000 Phase-2
games or the 31,500 tournament games**, because in heads-up play the target
rarely empties its hand during a nope war. So it did not affect any result in
this project, but it was a real way for a game to never end.

### Everything else in the logs audits clean

The same forensic pass checked the things that would invalidate results if they
were wrong, and found nothing:

- **Vocabulary**: exactly 12 distinct move strings across 5.66 million sampled
  lines in all three corpora. Zero expansion cards (no Garbage Collection, no
  Imploding Kitten, no Draw From Bottom, no Five-Different), which is positive
  evidence the base-game mask works, since the renderer supports all of them.
  Zero unrecognized action ids.
- **Defuse placement**: `Insert EK at slot N` is immediately preceded by a draw
  **by the same player** in 310,156 out of 310,156 cases across all corpora.
- **Turn order and nope semantics**: 1,200 complete games, 76,575 move lines
  audited. Zero violations. Every nope response came from a player other than
  the actor; even Nope counts always resolved, odd counts always cancelled; no
  player acted after elimination; every game had exactly one winner.
- One methodological note worth recording: a naive checker flags about 1% of
  Skips as "player drew after skipping," and all of them are false positives
  from legal attack-stacking (a player holding four stacked turns can burn turn
  three with a Skip and still draw on turn four). Verified by hand on three
  cases.

---

# The PPO branch's self-overfitting, and the one statistic that proves it

Earlier I reported that the PPO league branch peaked in external strength at
~400k games (tournament Elo 1284) and declined to 1246 by 1M, while its own
league Elo rose from 1364 to 1433. The explanation offered was that the
opponent-blind value head increasingly rewarded beating its own snapshot
family. The move logs were asked to test that, and the answer is more
interesting than a clean yes.

### Confirmed at the outcome level, with a result that cannot be explained any other way

In the final quarter of training, here is the learner's win rate against its
own frozen past selves, broken out by **how old each snapshot is**:

| Snapshot saved at game | Learner's win rate against it |
|---|---|
| 0 to 100k (its weakest, most distant selves) | **70.8%** |
| 200k to 300k | 74.0% |
| 400k to 500k | 75.8% |
| 600k to 700k | 79.6% |
| 800k to 900k | 82.4% |
| 900k to 1M (near-copies of itself) | **84.2%** |

Read that column from top to bottom. The agent beats a **near-copy of itself**
84.2% of the time and its **far weaker self from 900,000 games earlier** only
70.8% of the time. The ordering is backwards under every strength-based
account, and the gap is enormous (z = +21.9).

Crucially, **the sign flipped during training**. Early on, the ordering was
normal: the learner beat old snapshots 65.2% and recent ones 59.6%, exactly as
you would expect when recent snapshots are stronger. By the end it is inverted.
Nothing time-constant explains this: not pool composition, not the first-move
seat advantage, not snapshot staleness. The only account that fits is that the
policy acquired a counter-strategy tuned to **its own current style**, which
its recent selves share and its distant selves do not.

The accompanying outcome numbers, measured on composition-matched quarters over
the full million games rather than thin windows:

| Comparison, peak (350-500k) versus end (850k-1M) | Change |
|---|---|
| Win rate vs all fixed external opponents | **-0.9 points** (not significant) |
| Win rate vs the PPO teacher, the one external opponent with real headroom | **-4.4 points** (z = -3.4) |
| Win rate vs near-peer snapshots (under 25k old) | **+12.2 points** (z = +14.0) |

External progress stops. The one external opponent it could still have improved
against, it gets worse against. Self-family performance surges. That is the
shape of self-overfitting, and it maps exactly onto the divergence between the
two Elo measurements.

### Refuted: the predicted stylistic signature is simply not there

I expected the overfitting to be visible as narrowing, as a distinct "mode" for
playing its own family, or as a repeated exploit sequence. All three
predictions fail:

| Prediction | Measurement |
|---|---|
| Action entropy narrows late | **Flat** (2.67 to 2.65 bits on the snapshot-only basis, non-monotone) |
| Distinct action mix vs own family | TV distance 0.019, **below** the 0.020 within-condition noise floor, and *shrinking* |
| A stereotyped exploit sequence vs snapshots | Top 3-grams enriched by at most 1.23x; nothing meaningful |

Whatever the policy learned in order to beat its own lineage, it is
**fine-grained and state-conditional**, not a coarse change in which moves it
plays. The one visible opponent-conditional difference is Nope husbandry:
against its own family the learner goes from holding a Nope at 36% of opponent
Attacks to 62%, crossing over the fixed-opponent rate, while the
fixed-opponent rate barely moves. Even that is dyadic rather than clearly
unilateral, since in a snapshot game both players share a lineage and both
hoard.

### Why this matters for the paper

The honest version of the claim is now sharper than the one I started with.
"PPO's branch overfits its own league" is confirmed by outcomes with a
statistic that has no competing explanation, the recency inversion. But the
mechanism is invisible at the level of move frequencies, which means **any
monitoring based on action statistics would have missed it entirely**. The only
instrument that caught it was holding out a fixed external opponent set and
measuring against that. That is a methodological finding in its own right, and
it is the strongest available argument for the pre-committed external
evaluation grid.

One honest caveat the miner insisted on and I am keeping: the move logs show
external win rate **flat**, not collapsing. The 38-point Elo decline the offline
tournament reports is larger than what the league logs corroborate. Possible
reasons include the league using a sampling policy while the tournament uses
greedy play, and different opponent pools. So "stopped improving" is firmly
established; "got actively worse" rests on the tournament and on the PPO-teacher
matchup alone.


---

# What the league actually taught the champion, and the finding I did not see coming

Distillation hands the student a committee: every teacher's habit, no conviction
about any of them. Its action mix was the highest-entropy of any agent in the
tournament (1.99 bits), and it beat one of its own teachers only 57% of the
time. A million league games turned that into a champion. Here is exactly what
changed, measured on each agent's own 1,200 tournament games against an
identical fixed opponent set.

### 1. A hedge became a rule, and the rule is worth 8 to 23 points

| Where the defused kitten goes | distilled | sg_final (GRPO league) | sp_final (PPO league) |
|---|---|---|---|
| Mean insert slot | 3.44 | **0.022** | 5.79 |
| Share placed at slot 0 (top) | 74.4% | **99.9%** | 57.4% |
| Share buried at slot 3+ (out of play) | 25.6% | **0.1%** | 36.4% |

Slot 0 means the opponent draws the kitten on their very next turn. Slot 20
means it leaves the game. The distilled student split 74/26, which is a
committee hedging. The GRPO league turned that into **1,360 of 1,362 inserts at
slot 0** in the matched-opponent subset used for this table (and 3,581 of 3,585
across all of its tournament games), an essentially deterministic rule.

Is the rule correct? The pooled numbers are confounded (weak agents bury deep),
so the load-bearing evidence is a **within-agent control**: same agent, same
tournament, slot-0 defuses versus deep ones.

| Agent | Win rate when it placed at slot 0 | When it buried at 3+ | Difference |
|---|---|---|---|
| sp_final | 64.6% (n=1,453) | 41.5% (n=1,773) | **+23.1 points** (z=13.5) |
| PPO teacher | 58.6% (n=1,215) | 50.8% (n=2,479) | **+7.8 points** (z=4.5) |
| sg_final | 61.5% (n=3,581) | n=4 | never deviates |

Among agents strong enough for the margin to register, arming the top of the
deck is worth between 8 and 23 points of win rate. **sp_final is strong enough
to measure this effect in its own games and still buries the kitten on roughly
half of them** (57.4% at slot 0 on the matched-opponent basis above, 45% across
all its tournament games; either way, about half). That single habit is the clearest reason the GRPO branch is the
champion.

### 2. The habit came from a minority expert, which is the MoE doing its job

Which teacher already preferred top-of-deck burial? Not GRPO (75.5%), not PPO
(50.2%). **DPO, at 92.8% with a mean slot of 0.35**, the agent that finished
third in Phase 1 and whose defuse policy I flagged earlier as "degenerate."

It was not degenerate. It was right, and it was the only teacher that was right.
The champion's single most distinctive and most valuable habit traces to a
*minority voice in the mixture*, promoted by league RL to an absolute rule.

That is the best evidence in this project for the MoE thesis itself. The value of keeping five teachers was never that the best one would
dominate; it was that a mediocre teacher can be right about one thing, and the
league can find it.

### 3. Both branches independently deleted GRPO's signature move

| Attack as a share of turns | distilled | sg_final | sp_final |
|---|---|---|---|
| | 7.86% | **2.78%** (z = -27.5) | **2.55%** (z = -29.5) |

Attack is the GRPO teacher's defining habit (8.3% of its turns). Two leagues
running different algorithms from the same starting checkpoint both decided it
was bad, with overwhelming significance. Both also shed entropy the same way (1.99 bits down to 1.71 and 1.72) and both
drew more (59.4% of turns to 67.3% and 67.7%).

### 4. The two branches split on the one defect they inherited, and chose opposite fixes

The distilled student could not read See The Future. Drawing immediately after
its own peek hit a kitten **32.4% of the time against a 13.8% baseline**: the
peek made its next draw more than twice as *dangerous*, which means the policy
was not conditioning on the observation at all.

| | See The Future usage | P(kitten on the draw right after a peek) | Baseline |
|---|---|---|---|
| distilled | 1.09/game | 32.4% | 12.9% |
| **sg_final (GRPO)** | **0.39/game** | **31.3%** | 10.8% |
| **sp_final (PPO)** | **2.04/game** | **6.4%** | 10.8% |

**PPO's league taught the student to read the card.** Usage nearly doubled, and
its post-peek draws became *safer* than its blind draws, which is the correct
signature.

**GRPO's league taught it to throw the card away.** Usage fell 60%, and when
forced to give a card to a Favor, sg_final hands over See The Future 58% of the
time (against 22% for the GRPO teacher). It has explicitly learned the card is
worthless to it.

So the champion won the league with the **less sophisticated resolution**: give
up the information rather than risk being misled by it. That remains its one
clear unrepaired weakness, and it is a live liability, not a curiosity.

### The champion losing to it, in four lines

`evals/super_grpo_vs_super_ppo.moves.log`, GAME 151:

```
[P1 super_agent] Play SEE_THE_FUTURE   <- sg_final looks at the top three cards
[P0 super_agent#2] Pass (no nope)
[P1 super_agent] Draw from top         <- and draws anyway. No defuse left.
--- GAME 151 OVER in 13 steps | winner=P0 super_agent#2 ---
```

### 5. How the student actually beats its own teacher

sg_final beats the GRPO teacher **266 to 34 (88.7%)**. The mechanism is one
number:

| Per game, in the same 300 games | GRPO teacher | sg_final |
|---|---|---|
| **Defuses burned** | **1.50** | **1.12** |
| Insert at slot 0 | 62.9% | **99.4%** |
| Attack as share of turns | 8.29% | 2.40% |
| Shuffle as share of turns | **0.08%** | **4.48%** |
| Share of its Nopes spent on Attacks | 4.3% | **12.7%** |

A 34% asymmetry in the only resource that matters. The student forces the
teacher to spend defuses while conserving its own, by weaponizing every kitten
it survives, refusing to feed the teacher turns with Attacks, and noping the
teacher's Attacks three times as often.

Note the Shuffle row. The GRPO teacher plays Shuffle on 0.08% of its turns:
that card is effectively absent from its repertoire. The student plays it 4.48%
of the time, so it can reset a deck the teacher has stacked against it. **That
capability came from other experts in the mixture, not from GRPO.** It is a
second, independent instance of the MoE supplying something no single teacher
had.

### 6. The result I did not expect: the GRPO league drove the student away from the GRPO teacher

Total variation distance between action mixes, measured on matched games:

| | Distance to the GRPO teacher | Distance to the PPO teacher |
|---|---|---|
| **After distillation** | **0.054** (closest) | 0.128 |
| **After 1M GRPO league games** | 0.153 | **0.057** (closest) |

Distillation left the student looking most like the GRPO teacher, which makes
sense: it is the teacher whose style the committee averaged toward. A million
games of *GRPO-algorithm* league training moved it to look most like the **PPO
teacher** instead, 2.7 times further from GRPO than from PPO.

The league did not reinforce the distillation prior. It **overrode** it. The
student ended up resembling the teacher it was not trained with, because that
teacher's style happened to be closer to what actually wins.

This is strong evidence that Phase 2 performs real optimization rather than sharpening whatever Phase 1 handed it, and it is a
direct answer to the sharpest critique of the whole pipeline ("your gains are
just distillation plus scale").

### 7. From boom-or-bust to attrition

| Mean game length | When it wins | When it loses | Difference |
|---|---|---|---|
| distilled | 57.0 | 60.3 | **-3.3** (t = -5.49) |
| GRPO teacher | 57.0 | 60.1 | **-3.2** (t = -5.93) |
| **sg_final** | **57.2** | 54.9 | **+2.3** (t = +3.38) |

Both of its ancestors die in long games and win short ones. The champion
inverted the sign. It stopped trying to end games quickly and started trying to
make the opponent run out of defuses first, which is exactly what the resource
asymmetry in section 5 describes.

### One game that contains the whole thesis

`evals/distilled_vs_super_grpo.moves.log`, GAME 11, the student against its own
pre-league self:

```
[P1 distilled]  Draw from top
[P1 distilled]  Insert EK at slot 22     <- the committee's coin flip: bury it
[P0 sg_final]   Play SHUFFLE             <- reshuffles the buried kitten back into reach
[P0 sg_final]   Draw from top
[P0 sg_final]   Draw from top
[P0 sg_final]   Insert EK at slot 0      <- the league's rule: arm the top
[P1 distilled]  Draw from top            <- and dies to it
--- GAME 11 OVER in 15 steps | winner=P0 super_agent#2 ---
```

Same network, 1,000,000 games apart, making opposite choices on the identical
decision. The distilled student's slot-22 burial is not a blunder it always
makes; it is a coin flip it loses 26% of the time. **The league's contribution
was not a new idea. It was removing the variance.**


---

# The decisive test, and three that turned out to be confounded

A dedicated statistical pass tried to measure credit assignment directly across
all five agents. It produced one clean result and three cautionary ones, and
the cautionary ones matter because two of them would have supported the blog's
thesis *for the wrong reason* if taken at face value.

### The clean one: bomb avoidance, with ground truth

The logs contain an unexpected gift. Every `Insert EK at slot N` immediately
follows that same player's own draw: 5,170 of 5,170 cases in the Phase-1
sample used for this test, and 310,156 of 310,156 across all three corpora. So
we can see
**which draws actually hit a kitten**, rather than inferring what an agent
"should" have done. That turns the information question into a directly
observable one: after you peek, is your next draw safer?

Adjusted for game phase (Mantel-Haenszel, since late-game draws are inherently
riskier):

| Agent | Kitten rate, drawing after its own peek | Drawing blind | Adjusted difference |
|---|---|---|---|
| **PPO** | **4.2%** | 20.4% | **-20.9 points** (z = -32.3) |
| SAC | 12.8% | 18.6% | -6.6 points |
| DPO | 15.2% | 18.1% | -2.6 points |
| DREAM | 15.2% | 19.3% | -2.4 points |
| GRPO | 26.1% (n = 23) | 19.3% | +6.0, not significant |

PPO's advantage is **three times larger than any other agent's**. GRPO shows no
avoidance at all (its point estimate is the wrong sign and not significant on
n = 23) because it deleted the card rather than learning its timing. This
is the single best-supported claim in the document and the metric I would put
in the paper. The ordering and the roughly threefold gap hold when the window
is widened to 20,000 games per agent; the exact percentages above are the
3,000-game window.

One game shows it with verification built in
(`phase_1-ppo-games_0249000-0249999...`, GAME 249003):

```
[P1 player_1] Play ATTACK          <- PPO now owes two draws
[P0 ppo] Play SEE_THE_FUTURE       <- peeks BEFORE committing
[P0 ppo] Play ATTACK               <- sees the kitten, does NOT draw; bounces the
                                      double-turn onto P1 instead
[P1 player_1] Draw from top
[P1 player_1] Insert EK at slot 0  <- proof the kitten really was on top
--- GAME 249003 OVER in 71 steps | winner=P0 ppo ---
```

The second-to-last line is the verification: PPO's evasion was a correct read
of a real threat, not a stylistic preference.

### Three measurements that mislead

**The "peek then draw" rate inverts the truth.** The natural metric, how often
a peek is followed by a draw, makes PPO look *worse* than everyone (51.9%
against a 62.2% base rate, a negative lift). That is backwards. Drawing after a
peek is only correct when the peek showed safety; the right response to seeing a
kitten is to escape. PPO's negative lift *is* its skill. Any paper that reports
peek-then-draw as a tactical-quality metric is measuring the opposite of what
it thinks.

**The defuse-depth consequence is a timing artifact.** The correlation between
insert slot and how far into the game you are is **-0.90**: shallow inserts
happen at 84% through a game, deep ones at 13%. So "placed shallow" is mostly a
proxy for "survived to the endgame," which is nearly the same event as winning.
The crude shallow-versus-deep win gap for PPO is +48 points; after stratifying
by game phase it collapses to **+1.8 points, not significant**. I had this in an
earlier draft as evidence of fine tactics in Phase 1; it is not.

What *does* survive is the 2-player tournament version, where slot 0 has an
unambiguous meaning (the opponent draws next) and the control is within-agent:
there the effect is +23.1 points for the PPO-branch super-agent and +7.8 for
the PPO teacher. So the slot-0 finding stands for the super-agents and should
be dropped for the Phase-1 four-player agents.

**"Games containing the good tactic" selects easy games.** P(win | the game
contained a peek-then-draw) is *negative* for PPO, -7.1 points. Deconfounded
within games that contained at least one peek, drawing afterward wins 49.0% and
escaping afterward wins 60.7%. The indicator picks out which branch the agent
took, not how well it played.

### What this does to the coarse-versus-fine thesis

| | Coarse score (Skip + Attack + See The Future per game) | Fine score (phase-adjusted bomb avoidance) |
|---|---|---|
| Best | DREAM (2.37) | **PPO (-20.9)** |
| | GRPO (2.17) | SAC (-6.6) |
| | DPO (1.86) | DPO (-2.6) |
| | SAC (1.79) | DREAM (-2.4) |
| Worst | PPO (1.79, tied with SAC) | **GRPO (no effect, n=23)** |

The whole-game-credit agents **match or beat** the per-move agents on coarse
card usage, exactly as the theory predicts. On the fine metric the extremes
behave as predicted too: PPO first, GRPO last at exactly zero. But the middle
three do not separate per-move credit from trajectory credit at all, and the
coarse ranking is *anti*-correlated with winning. DREAM leads on coarse and
finishes last overall; PPO is last on coarse and wins.

So the honest statement is narrower than the blog's: **coarse strategy is
learnable by every method here and does not predict strength; fine conditional
tactics separate the best agent from the worst, but not the middle of the
field.**


---

---

# New hypotheses

These are not in the blog. They came out of the measurements, they are
consistent with the algorithms' theory, and each one is stated so it can be
tested rather than admired.

### H1. Coarse credit does not slow learning down. It makes certain skills permanently unlearnable.

The blog's position (P1-GRPO-07, part 1 line 596) was *"GRPO just needs more
games than PPO to get there."* The data says otherwise. GRPO finished
essentially all of its learning in the first **5,000 of 250,000 episodes** and
spent the remaining 245,000 converting variety into determinism at a flat
return of +4.3 points. In that time it did not improve its See The Future
conditioning; it **deleted the card**.

The sharper claim: with whole-game credit, a skill is learnable only if it
shows up in the *marginal* correlation between an action and winning. Skills
whose value is conditional on state are not slow to learn; they are invisible.
More games cannot fix an estimator that is not estimating the right quantity.

*Test*: train GRPO for 1M episodes in this environment. H1 predicts the
STF-conditioning metrics stay at their 50k values while win rate moves less
than 3 points.

### H2. You can predict which actions an algorithm will abandon, from the structure of its credit signal

GRPO extinguished exactly three actions: See The Future (0.05%), Shuffle
(0.09%) and Pass (0.12%). It amplified exactly one: Attack (3.7% to 7.2%).
That split is not random. **The three it dropped are the three whose value is
entirely conditional**; See The Future pays only through the move after it,
Shuffle pays only when you dislike the current deck, Pass pays only when the
thing being noped is harmless. **The one it amplified is the only action with a
positive marginal correlation with winning regardless of context.**

Stated as a rule: under whole-game credit, an action's learned frequency
converges to its marginal win correlation, so conditionally-valuable actions
decay toward extinction and unconditionally-useful ones get amplified past
their correct rate.

*Test*: compute each action's marginal win correlation in a held-out corpus,
then predict the GRPO policy's late-training action frequencies from it. H2
predicts high rank correlation for GRPO and a much weaker one for PPO.

### H3. Entropy regularization is a tax applied evenly to decisions that need it and decisions that do not

SAC kept the highest sustained entropy of the five agents and finished fourth
on win rate against random (0.663), second on four-player self-play. Its
entropy did not sit where mixing is valuable (bluff timing, Nope decisions). It
sat everywhere, including on decisions with a known correct answer: its
post-peek draw rate never moved off 65% in 250,000 games, and its See The
Future then Shuffle self-sabotage got **more** common with training (5.78% to
6.98%), costing 18.6 points in the games where it occurs.

The design implication is specific. SAC's target entropy scales with the
*number of legal actions*, which is the wrong quantity. It should scale with
the **value gap** among those actions: near-tied options deserve mixing, and a
decision with one dominant answer deserves none.

*Test*: replace the `0.5 * log(n_legal)` target with one proportional to the
normalized spread of Q-values in that state. H3 predicts the self-sabotage rate
falls and the plateau rises, with total entropy roughly unchanged.

### H4. Counterfactual-value actions may be unlearnable by every method here, and that is a credit-assignment frontier rather than a tuning problem

Not one of the seven policies measured in this project, across 3.3 million
games, learned to prefer noping an Attack over noping a harmless Favor. PPO's
per-move credit did not do it. GRPO learned a selection rule and learned the
*wrong* one (zero Nopes on Attacks in 88 opportunities). DPO ended up inverted.
SAC was indistinguishable from random. The super-agent's valuable-nope share
moved 0.458 to 0.498 across a million league games.

The reason is structural: a Nope's value is the damage of the action it
cancelled, which **never happens** and is therefore never observed. GAE can
distribute credit across the moves that did occur; it cannot price a
counterfactual.

*Test*: train with an auxiliary head that predicts the opponent's next action
and the damage it would have caused, and shape the Nope decision on that
prediction. H4 predicts this is the only intervention that moves the
valuable-nope share, and that no amount of discount-factor or lambda tuning
does.

### H5. Self-overfitting is invisible in action statistics and requires a fixed external probe to detect

The PPO branch's recency inversion is overwhelming (beats near-copies 84.2%,
beats its 900k-games-weaker selves 70.8%, z = +21.9, with the sign flipped from
early training). And yet: its action entropy is flat, its action mix against
its own family is **within the noise floor** of its mix against external
opponents, and no 3-move sequence is meaningfully enriched against snapshots.

Whatever it learned is fine-grained and state-conditional. Any monitor built
on move frequencies, entropy, or n-gram statistics would have reported a
perfectly healthy run.

*Test*: this is already a recommendation rather than a hypothesis. Hold out a
small fixed external opponent set, never train against it, and evaluate on it
periodically. In this project that single instrument is the only thing that
caught the problem, and the league's own Elo pointed the wrong way.

### H6. The value of a mixture is arbitration among minority opinions, not averaging of majority ones

The champion's most valuable habit, slot-0 kitten placement worth 8 to 23
points, came from **DPO**, which finished third of five and whose defuse policy
looked degenerate in isolation. Its ability to Shuffle came from experts other
than GRPO, since the GRPO teacher plays that card on 0.08% of its turns.

So the mixture's payoff was not "average the teachers and get something near
the best one." It was "keep a minority opinion alive long enough for the league
to discover it is correct."

*Test*: ablate each expert head at inference and measure the Elo drop. H6
predicts the drop for the DPO head is much larger than its standalone Phase-1
strength would suggest, and that expert-ablation importance correlates poorly
with teacher strength.

### H7. Opening determinism is a better training monitor than entropy, and the right entropy to log is conditional

Across the five specialists, how committed an agent is to its first move
correlates **+0.90** with win rate. Global action-mix entropy correlates
**-0.40**, in the wrong direction. And global entropy was flat to within 1.5%
for PPO while its opening entropy fell 81%.

GRPO's famous entropy collapse, 0.734 to 0.075, lands almost exactly where the
entropy of a **single decision** lands: whether to nope, which went 0.625 to
0.077. No marginal statistic could have localized that.

*Test*: instrument a small set of recurring decision contexts and log entropy
per context. H7 predicts these curves separate healthy sharpening (one context
collapsing while others stay open) from pathological collapse (all contexts
collapsing together) in a way the global curve cannot.

### H8. In this environment, variety is indecision rather than exploration

DREAM has the highest action entropy of the five learners on the twelve-action
basis (2.005 nats), the most varied opening by a wide margin (454 distinct
3-move openings against PPO's 58), and finished last. Its mutual information between context and action is **under 1%
of its action entropy, from the very first chunk of training**: it is roughly
99% an unconditional marginal distribution.

The lesson is that entropy measures how spread out a policy is, not whether the
spread is purposeful. A policy that mixes *because the situation is genuinely
ambiguous* and one that mixes *because it is not looking at the situation* have
identical entropy and opposite value.

*Test*: report mutual information between state features and action alongside
entropy for every agent. H8 predicts MI correlates positively with win rate
while entropy correlates negatively, and that the two together separate the
five agents better than either alone.

---

# What this exercise changed about how I think about the series

Three things, in order of how much they surprised me.

**The wrong guesses were more informative than the right ones.** The blog's
core PPO claim held up, with a clean causal chain from peek to decision to 2.7x
lower risk to a 73% head-to-head win. Fine. But the interesting results are all
places where the prediction failed in a *specific* direction: GRPO did not
converge slowly to the same place, it converged quickly to a worse place and
deleted its own tools getting there. SAC's unpredictability was real and was
worthless, because it was spread evenly over decisions that deserved it and
decisions that did not. DREAM was supposed to be the most mixed agent and is
the least mixed at the table, failing for a reason, context-blindness, that
neither the blog nor the paper's theory predicted.

**Several of the blog's explanations were stories fitted to a broken
environment.** The audit of parts 2 through 4 flagged roughly half of their
causal claims as resting on buggy-environment data, including the entire
draw-farming narrative and the Phase-1 ranking that part 3 then rationalized as
"what you'd expect from the theory." The fixed-environment rerun reversed that
ranking. Any explanation whose evidence was the old ordering now needs rewriting
rather than reusing, and the document above is the honest version of what the
clean data supports.

**The most load-bearing claim in the project survived contact with the logs,
and got sharper.** "A baseline you measure beats a baseline you predict" was
the lesson of part 4. The dual-branch run confirms it at the outcome level and
adds something part 4 could not know: the failure mode is not that PPO cannot
learn in a league, because with proper guards it learns fine for 400,000 games.
The failure is that it keeps learning in the wrong direction afterward, and the
only reason we can see that is the held-out external grid. The honest version
of the claim is narrower, better supported, and more useful than the original.


---

---

# Appendix: method, and what I could not control

### How the numbers were produced

Every statistic comes from parsing the plain-text move logs directly. A game is
the block between `=== GAME n |` and `--- GAME n OVER`, each move line is
`[P<seat> <name>] <action>`, and the twelve action strings are the complete
vocabulary (verified across 5.66 million sampled lines in all three corpora).

Three derived quantities do most of the work:

- **"Kitten hit on a draw"**: a `Draw from top` immediately followed by the
  *same player's* `Insert EK at slot N`. This holds in 310,156 of 310,156
  cases, so it is a reliable ground-truth marker. It is the basis of the
  bomb-avoidance test, the best-supported result in the document.
- **"What a Nope was cast on"**: the most recent preceding move by a player
  other than the noper. Unambiguous in 2-player games; noisier in 4-player,
  where three opponents interleave.
- **Training windows**: EARLY is the first 3 chunks (games 0 to 2,999), MID is
  3 chunks around the midpoint, LATE is the last 3 chunks. Each is 3,000 games.
  Several results were replicated at 20,000 games per window.

### Two different win rates, which are easy to confuse

Phase-1 training logs are **4-player** games where the learner is P0 and the
three opponents are a 50/50 mix of random fillers and frozen snapshots of the
learner's own past. Chance is 25%, and the final self-play rates are PPO 56.2%,
SAC 51.4%, DPO 41.2%, GRPO 35.8%, DREAM 35.2%.

The `eval/win_rate_vs_random` metric is a separate **2-player** match against
the random baseline. Chance is 50%, and the final rates are PPO 0.848, GRPO
0.728, DPO 0.674, SAC 0.663, DREAM 0.624.

These measure different things and are not interchangeable. Worse, the
self-play number has a built-in confound: an agent that keeps improving faces
*weaker* historical copies of itself, while an agent that plateaus early faces
copies as strong as itself. Part of GRPO's low 35.8% is that its own snapshots
were nearly its equals. Where the two metrics disagree, the 2-player eval is
the fairer instrument, and the offline tournament is fairer still.

### Confounds I could not remove

1. **Single run per algorithm, no seeds.** Every between-algorithm difference
   is confounded with run-to-run variance. The large effects (GRPO's action
   extinction, PPO's 20.9-point bomb-avoidance edge) are far too big to be
   seed noise; the middle-of-the-field orderings may not be.
2. **Hand contents are invisible.** The logs record actions, not cards held. An
   agent that rarely plays See The Future may partly be an agent that rarely
   holds one, though holding rates should be symmetric across agents.
3. **Explosions without a defuse leave no trace.** A fatal draw produces no
   `Insert EK` line, so all kitten-rate estimates are biased low by an unknown
   amount. This affects all agents in the same direction.
4. **Survival-to-endgame contaminates anything measured late in a game.** Insert
   depth correlates -0.90 with game progress, which is why the four-player
   defuse-depth result does not survive stratification.
5. **Phase-1 opponents are not the other learners.** They are random fillers and
   self-snapshots, so Phase-1 win rates are not head-to-head skill comparisons.
   The tournament is.
6. **Some policies had not converged.** PPO's nope propensity is still swinging
   between 18% and 95% across its final twelve chunks while its win rate sits
   flat, so any "final policy" nope statistic for PPO is a snapshot of an
   unsettled parameter.
7. **Phase-1 teacher fingerprints for DPO, SAC and DREAM** come from 4-player
   self-play while the tournament comparisons are 2-player. The basis shift
   alone is worth 0.024 to 0.064 in total variation, comparable to the distances
   being compared, so those three are not separable at that precision.
8. **Five agents is not a sample.** Every cross-agent correlation reported here
   (opening determinism +0.90, action entropy -0.40) is descriptive, computed on
   n = 5, and is offered as a pattern worth testing rather than a result.

### Where a metric in this document should not be reused

Two of the measurements I started with turned out to be actively misleading,
and they are the obvious ones to reach for:

- **"How often does a peek get followed by a draw"** rewards the agent for
  ignoring what it saw. The best agent scores worst on it.
- **"Win rate in games containing tactic X"** selects for the branch the agent
  chose, not for skill. It reported PPO's best tactic as costing it 7 points.

The metric that worked is the one with ground truth behind it: whether the draw
after a peek actually hit a kitten, stratified by game phase.

### Definitions, because several of them change between sections

A verification pass flagged that this document silently switches measurement
bases. Each choice is defensible locally, but a reader comparing rows across
sections will get burned. The differences, stated once:

**"A draw hit a kitten"** has two forms. In the Phase-1 sections it means a
`Draw from top` immediately followed by that player's `Insert EK at slot N`,
which **misses the agent's own fatal draws** (dying leaves no insert line), so
those rates understate the truth for every agent equally. In the tournament
sections it includes the loser's final fatal draw, because there the outcome
line identifies it. The PPO-versus-GRPO comparison is valid within each
section; the absolute numbers are not comparable across them.

**Entropy** is reported on three bases. For the five Phase-1 specialists it is
Shannon entropy in nats over all **twelve** action types including the reactive
Pass and Give. For the DREAM analysis it is over the **eight voluntary
turn-actions**, which is what allows a like-for-like comparison with the
scripted opponents at the same table and is why DREAM appears "most varied" on
one basis and "least varied" on the other. For the super-agents it is reported
in **bits** over turn-actions. Nats and bits differ by a factor of ln 2.

**Training windows** are 3 chunks (3,000 games) for PPO, GRPO, DPO and DREAM,
but the SAC section deliberately uses single chunks early on, because the whole
point there is resolving the first 11,000 games finely.

**"After distillation"** in the Phase-2 league section means the first 3,000
league games, by which point a few updates have already landed. The same phrase
in the super-agent section means the saved distilled checkpoint measured in
tournament games. Those give different values for the same quantities; both are
labeled where they appear.

**The slot-0 self-hit rate** was originally tabled with two different
definitions side by side (immediate next line for PPO, next draw anywhere for
GRPO), which inflated the gap. The table now uses next-draw-anywhere for both:
PPO 7.7%, GRPO 11.4%. On the stricter immediate definition the pair is 3.5%
and 7.7%. The gap is real on either, and roughly half the size the mixed
version implied.

**Statistical adjustments.** Where a Mantel-Haenszel adjusted figure is quoted,
the stratification is by game-phase quintile. The raw unadjusted differences
for the bomb-avoidance test are PPO -16.2, SAC -5.8, DREAM -4.1, DPO -2.9,
GRPO +6.8; the adjustment changes the magnitudes but not the ordering or the
threefold gap.

### Numbers in this document I would not reuse without recomputing

The verification pass could not reproduce these from the raw logs, so treat
them as indicative: DREAM's mutual-information figures (the context feature set
is not pinned down anywhere), the total-variation opponent-adaptation distances,
the n-gram enrichment ratio, and the within-agent slot-0 win-rate control for
sp_final and the PPO teacher (the direction and order of magnitude reproduce,
the exact n's do not). All z-statistics and t-statistics are as reported by the
analyses that produced them and were not independently recomputed.
