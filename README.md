# Alpha-Kitten: League Self-Play for Exploding Kittens

This repo trains reinforcement-learning agents to play the two-player base game
of **Exploding Kittens**: hidden hands, a shuffled deck, 186 discrete actions,
and a reward of ±1 only at the end of the game. It has two phases:

1. **Phase 1:** train five specialist agents separately (PPO, GRPO, DPO, SAC, DREAM).
2. **Phase 2:** build a mixture-of-experts "super-agent", copy the specialists
   into it (distillation), then train it by league self-play with GRPO or PPO.

The full write-up is in [`paper/alpha_kitten.pdf`](paper/alpha_kitten.pdf).
[`paper/alpha_kitten.md`](paper/alpha_kitten.md) is a Markdown copy of the
same paper.

The trained checkpoints are on Hugging Face:
[huggingface.co/KarthikRagunathAnandaKumar/alpha-kitten](https://huggingface.co/KarthikRagunathAnandaKumar/alpha-kitten).

---

## Results

All numbers come from the paper. The evaluation played 1,326,300 games in
total.

### Trained agents vs. LLMs

Both LLMs get exactly the same information as the agents (the observation
written out as text, plus the list of legal moves). Each LLM played 4,400 games.

| | Qwen3-30B-A3B (MoE, 3B active) | Gemma-4-31B (dense, FP8) |
|---|---:|---:|
| LLM's score vs. the 20 best trained agents | 10.5% | 13.3% |
| Trained agents win by | **8.5 : 1** | **6.5 : 1** |
| LLM vs. `rule_based` | 74.0% | 84.0% |
| LLM vs. `random` | 50.0% | 66.0% |
| Replies that could not be read as a move | 0.0% | 0.0% |

The trained agents also use **Attack stacking** (playing Attack while already
owing turns, which passes the whole debt on) in 31.9% of their attacks.
Qwen3-30B does it in 0.6%, less often than random play (6.8%), and
Gemma-4-31B in 3.7%.

### Phase-1 specialists (win rate vs. `random`)

| PPO | GRPO | SAC | DREAM | DPO |
|---:|---:|---:|---:|---:|
| **84.1%** | 82.4% | 77.8% | 73.6% | 63.0% |

### Phase-2 recipes

Five recipes, each trained twice (once with GRPO, once with PPO), for ten runs
of 1.25M games each:

| Recipe | Teachers (distillation) | League pool | What is different |
|---|---|---|---|
| `A` | 5 specialists + rule-based bot | 30 fixed opponents | baseline |
| `A-plus` | same as `A` | 30 fixed opponents | at least 40% of games vs. fixed opponents (`--min-fixed-fraction 0.40`) |
| `B-grpo` | 6 GRPO checkpoints | 26 fixed, GRPO only | single algorithm |
| `B-ppo` | 6 PPO checkpoints | 26 fixed, PPO only | single algorithm |
| `D` | none (random weights) | 1 fixed (`random`) | no distillation |

### Who you practise against decides who you beat

The table below groups the 20 playoff agents by recipe. "vs. LLMs" is the
LLMs' score against that recipe's agents (lower is better). "Playoff M#" is
the average rank of the recipe's agents when the 20 trained agents play each
other and are ranked by matches won (1 = best, lower is better).

| Recipe | n | vs. LLMs ↓ | vs. `random` | vs. `rule_based` | Playoff M# ↓ |
|---|---:|---:|---:|---:|---:|
| A-plus | 3 | **7.3%** | **93.9%** | **97.3%** | 17.7 |
| B-grpo | 9 | 11.6% | 89.6% | 93.2% | **5.4** |
| D | 2 | 12.4% | 90.2% | 94.8% | 10.0 |
| B-ppo | 1 | 13.0% | 85.9% | 91.0% | 18.0 |
| A | 5 | 14.8% | 89.7% | 95.4% | 14.0 |

`A-plus` keeps playing fixed outside opponents. It is the best recipe against
every outside opponent but near the bottom against the other trained agents.
`B-grpo` mostly plays copies of itself. It wins the playoff but is weaker
against outsiders.

### Other findings

- **More teachers did not make a better student.** Distilling six different
  teachers gave a student weaker than its best teacher (measured right after
  distillation, before self-play). After self-play, agents distilled from six
  checkpoints of one algorithm beat agents distilled from the varied teachers.
- **The two rankings disagree.** In the 50-agent round robin, `A_grpo_final`
  is first by games won (Bradley–Terry) but only eighth by matches won
  (38–11). In the playoff it has a losing record (8–11). In 15% of the trios
  from the top 20, the three agents beat each other in a circle.
- **Champion:** `B-grpo_grpo_g870000` is the only agent unbeaten in the
  playoff (19–0).
- **Mixture of experts:** the gate picks different experts in different game
  phases, but using only the top expert instead of the top two changes the
  move in just 1.3–2.7% of positions.

See the paper's Limitations section for the caveats: one seed per recipe, the
learner always trained from the first seat, and Nope decisions made without
seeing the pending card.

---

## Plots and training curves

All plots are from the paper and are regenerated from the full TensorBoard
logs by `paper/make_figures.py`.

### Phase 1: the specialists

Win rate against the random player while each specialist trains. PPO and GRPO
end highest; DPO lowest.

![Phase-1 win rate vs. random](assets/phase1_all5algos_winrate_vs_random.png)

Training losses, one panel per algorithm, because each algorithm optimises a
different loss on a different scale.

![Phase-1 training losses](assets/phase1_all5algos_training_losses.png)

Left: how spread out each policy's move choice is (entropy). Right: the
settings that change during training: PPO's learning rate follows a fixed
cosine schedule, GRPO's KL coefficient is adjusted by a rule and falls to its
floor, and SAC's temperature is learned.

![Phase-1 entropy and changing settings](assets/phase1_all5algos_entropy_and_coefficients.png)

### Phase 2: distillation

How closely each expert matches its teacher during distillation (lower is
closer). Part 1 uses positions from teacher-vs-teacher games; part 2, after
the dotted line, uses positions from the student's own games. The GRPO expert
matches its teacher almost exactly; DREAM and DPO are the hardest to copy.

![Distillation loss per teacher](assets/phase2_Aplus_distillation_kl_per_teacher.png)

### Phase 2: league training

Training curves for the five GRPO-league runs (top) and the five PPO-league
runs (bottom), smoothed.

![GRPO-league training curves](assets/phase2_grpoleague_5recipes_training_losses.png)

![PPO-league training curves](assets/phase2_ppoleague_5recipes_training_losses.png)

Policy entropy, GRPO league (left) and PPO league (right). The league
algorithm matters more than the recipe: PPO-league runs end around 0.57–0.63
nats, GRPO-league runs around 0.17–0.28.

| GRPO league | PPO league |
|---|---|
| ![GRPO-league entropy](assets/phase2_grpoleague_5recipes_policy_entropy.png) | ![PPO-league entropy](assets/phase2_ppoleague_5recipes_policy_entropy.png) |

Share of games played against fixed opponents instead of snapshots of itself.
`A-plus` never drops below one half; `B-grpo` crosses it at 40% of training
and `D` at about 3%. Recipe `A` was trained before this was logged.

![Fixed-opponent share over training](assets/phase2_allruns_fixed_opponent_fraction.png)

The league's own online Elo inside each run. It is not used for any result,
because it does not agree with the offline tournaments and is not comparable
across runs.

| GRPO league | PPO league |
|---|---|
| ![GRPO-league online Elo](assets/phase2_grpoleague_5recipes_online_elo.png) | ![PPO-league online Elo](assets/phase2_ppoleague_5recipes_online_elo.png) |

---

## Repository layout

```
src/
  environment/   game engine, 186-action space, 512-dim observation, PettingZoo env
  agents/        PPO, GRPO, DPO, SAC, DREAM, random, rule-based, LLM agent
  phase2/        super-agent (MoE), distillation, league + PFSP, Elo
  training/      rollout and replay buffers, self-play
scripts/
  train_phase1.py        train one Phase-1 specialist
  train_phase2.py        distillation + league training of the super-agent
  inference.py           watch or benchmark any two agents
  play_human.py          play against an agent in the terminal
  elo_tournament.py      round-robin tournament + Bradley-Terry ratings
  mint_random_init.py    random-weight super-agent (recipe D)
  rerun/                 one-command pipelines used for the paper
configs/                 Phase-1 agent configs
paper/                   paper source, PDF, figures, tables
assets/                  plots used in this README (copies of paper/figures)
docs/                    notes on each algorithm and the pipeline
tests/                   rules-conformance and unit tests
```

---

## Setup

Python 3.12 or newer and a CUDA GPU (training used one GPU; CPU works for
inference).

```bash
pip install -e ".[dev]"          # or: pip install -r requirements.txt
pytest tests/test_environment    # rules-conformance tests
```

Logging goes to TensorBoard. Private settings go in a `.env` file at the repo
root (it is gitignored):

```bash
WANDB_API_KEY=...                       # optional: also log to Weights & Biases (pass --wandb-project)
S3_CHECKPOINTS=s3://your-bucket/phase1/ # optional: used by setup_new_machine.sh to fetch Phase-1 checkpoints
```

`setup_new_machine.sh` clones this repo, creates the Python environment,
syncs the Phase-1 checkpoints from `S3_CHECKPOINTS` into `checkpoints/` (it
skips the sync if the variable is not set), and starts the recipe-`A` GRPO run.

All commands are run from the repo root with `PYTHONPATH=.`.

---

## Inference

### Watch or benchmark two agents: `scripts/inference.py`

```bash
# Watch 5 narrated games: champion vs. the rule-based bot
PYTHONPATH=. python scripts/inference.py \
    --agent1 super_agent --ckpt1 hf/agents/B-grpo_grpo_g870000.pt \
    --agent2 rule_based --games 5 --base-game-only

# Quick benchmark, summary only
PYTHONPATH=. python scripts/inference.py \
    --agent1 super_agent --ckpt1 hf/agents/B-grpo_grpo_g870000.pt \
    --agent2 random --games 1000 --quiet --base-game-only

# Phase-1 specialist vs. specialist
PYTHONPATH=. python scripts/inference.py \
    --agent1 ppo --ckpt1 hf/teachers/ppo_ep250000.pt \
    --agent2 grpo --ckpt2 hf/teachers/grpo_ep250000.pt --games 100 --quiet --base-game-only
```

| Argument | Meaning |
|---|---|
| `--agent1`, `--agent2` | `super_agent`, `ppo`, `grpo`, `dpo`, `sac`, `dream`, `random`, `rule_based` |
| `--ckpt1`, `--ckpt2` | checkpoint file. A super-agent's number of experts and width are read from the file |
| `--games` | number of games (default 5) |
| `--quiet` | print only the summary |
| `--show-state` | also print the full game state each turn |
| `--move-log FILE` | write every move to a file |
| `--base-game-only` | **always pass this**: the official 2022 base game, the ruleset everything was trained and evaluated on |

### Play against an agent yourself: `scripts/play_human.py`

```bash
PYTHONPATH=. python scripts/play_human.py \
    --opponent super_agent --checkpoint hf/agents/B-grpo_grpo_g870000.pt --base-game-only
```

`--opponent` takes the same agent names as above. `--seed` fixes the deal.

### Download the trained checkpoints

All checkpoints are in the Hugging Face repo
[huggingface.co/KarthikRagunathAnandaKumar/alpha-kitten](https://huggingface.co/KarthikRagunathAnandaKumar/alpha-kitten). Its model card lists every agent with
its recipe and tournament ranks.

| Folder | Files | What they are |
|---|---:|---|
| `agents/` | 21 | the 20 playoff agents, plus `B-ppo`'s best qualifier checkpoint. The champion is `agents/B-grpo_grpo_g870000.pt` |
| `teachers/` | 130 | every Phase-1 checkpoint: `<algo>_ep<episodes>.pt` every 10,000 episodes up to 250,000, plus `<algo>_final.pt` |
| `init/` | 5 | the Phase-2 starting points: `<recipe>_distilled.pt` for `A`, `A-plus`, `B-grpo`, `B-ppo`, and `D_random_init.pt` |

```bash
pip install huggingface_hub
# just the champion
huggingface-cli download KarthikRagunathAnandaKumar/alpha-kitten \
    agents/B-grpo_grpo_g870000.pt --local-dir hf
# everything (about 4.3 GB)
huggingface-cli download KarthikRagunathAnandaKumar/alpha-kitten --local-dir hf
```

The commands in this README assume the files are in `hf/`. Super-agent files
keep their optimizer state, so they can also be used with `--resume-ckpt`.

---

## Training

### Phase 1: the five specialists

Each specialist trains for 250,000 episodes against the uniform-random
opponent (`src/training/trainer.py`). The five can run in parallel.

```bash
# Generate the configs we used (writes <campaign>/configs/train-run-<algo>.yaml)
python3 scripts/rerun/generate_configs.py --campaign runs/my-campaign --kind train-run

# Train one specialist
PYTHONPATH=. python scripts/train_phase1.py --agent ppo \
    --config runs/my-campaign/configs/train-run-ppo.yaml

# Or all five at once
for a in ppo grpo dpo sac dream; do
  PYTHONPATH=. python scripts/train_phase1.py --agent $a \
      --config runs/my-campaign/configs/train-run-$a.yaml &
done; wait
```

Use `--kind smoke` for a 1,000-episode test run. `--episodes N` overrides the
episode count.

**Settings we used** (all: 250k episodes, base game, 2 players, backbone width
256, seed 42, checkpoint every 10k episodes, 100 evaluation games every 1k
episodes):

| Agent | Settings |
|---|---|
| PPO | lr 3e-4, γ 0.99, GAE λ 0.95, clip 0.2, entropy 0.01, value weight 0.5, 4 epochs, batch 64, grad-norm 0.5. Learning rate on a cosine schedule (3e-4 → 1e-5 over 12,500 updates, repeating) |
| GRPO | lr 3e-4, γ 0.99, clip 0.2, group of 16 games, KL coefficient starts at 0.01 with KL target 0.01 (doubled/halved by a rule), reference refreshed every 10 updates, entropy 0.01 |
| DPO | lr 1e-4, β 0.1, reference refreshed every 500 updates, 5 behaviour-cloning epochs first |
| SAC | lr 3e-4, γ 0.99, τ 0.005, replay 100k, batch 64, starts after 256 samples. Temperature α learned (target entropy = half the maximum) |
| DREAM | lr 1e-3, buffer 100k, batch 64, starts after 128 samples |

### Phase 2: the super-agent

`scripts/train_phase2.py` does everything in one run:

1. **Build** the super-agent: a shared transformer backbone, one expert head
   per teacher, a top-2 gate and a value head.
2. **Distil** (optional). Each expert copies its own teacher. Part 1 uses
   positions from teacher-vs-teacher games; part 2 (DAgger) uses positions
   from the student's own games.
3. **League training.** The agent plays the league pool, chosen by blocked
   PFSP (one opponent for 64 games at a time), and adds a frozen snapshot of
   itself to the pool every N games.

#### Modes

| Choice | Arguments |
|---|---|
| **Update rule** | `--algo grpo` (one update per block of 64 games, advantage from the block average, no critic) or `--algo ppo` (critic with per-move advantages, update after all concurrent blocks, 4 passes) |
| **Starting point: distil** | `--distill-v2 --distill-stage1-steps 2500 --distill-stage2-steps 1250 --distill-games 500`, plus the teacher checkpoints |
| **Starting point: load** | `--skip-distillation --init-ckpt FILE` (an earlier `super_agent_distilled.pt`, or a random init from `scripts/mint_random_init.py`) |
| **Resume** | `--resume-ckpt FILE` continues a league run (skips distillation) |
| **Teachers: 5 specialists** | `--ppo-ckpt --grpo-ckpt --dpo-ckpt --sac-ckpt --dream-ckpt`, add `--rule-based-expert` for a 6th expert copying the rule-based bot |
| **Teachers: custom set** | `--teacher-set ALGO:NAME:CKPT` (repeatable), e.g. six GRPO checkpoints |
| **League pool** | `--league-algos grpo,ppo,...` and `--league-grid 10000,20000,...` pick which Phase-1 checkpoints join the pool; `--no-rule-based-opponent` drops the bot (`random` is always in) |
| **Fixed-opponent floor** | `--min-fixed-fraction 0.40` plays at least 40% of blocks against fixed opponents instead of snapshots |
| **Safety check** | `--expect-pool-size N` stops at startup if the pool does not have exactly N opponents |

#### Settings we used for all ten runs

```
--games 1250000 --block-size 64 --vectorized --concurrent-blocks 8
--snapshot-interval 10000 --checkpoint-interval 10000
--kl-target 0.05 --drift-ceiling 2.0 --ewc-lambda 0
--d-model 512 --base-game-only --log-moves --device cuda
--group-size 64          # GRPO runs only
```

Left at their defaults: lr 3e-4, batch 64, 4 PPO epochs, γ 0.99, GAE λ 0.95,
clip 0.2, entropy bonus 0.01, gate load-balance weight 0.01, PFSP window 50,
seed 42.

The entropy floor (the entropy bonus ×4 while entropy is below 0.15) and the
safety guards are always on: non-finite updates are skipped; GRPO updates that
drift too far are undone; PPO stops its passes early when the KL passes 0.15
and undoes the update above 0.5.

#### Example: recipe `A`, GRPO run (distils and saves `super_agent_distilled.pt`)

```bash
P1=hf/teachers   # or your own Phase-1 checkpoints
PYTHONPATH=. python scripts/train_phase2.py --algo grpo --group-size 64 \
    --games 1250000 --block-size 64 --vectorized --concurrent-blocks 8 \
    --snapshot-interval 10000 --checkpoint-interval 10000 \
    --kl-target 0.05 --drift-ceiling 2.0 --ewc-lambda 0 --d-model 512 \
    --distill-v2 --distill-stage1-steps 2500 --distill-stage2-steps 1250 --distill-games 500 \
    --ppo-ckpt $P1/ppo_ep250000.pt --grpo-ckpt $P1/grpo_ep250000.pt \
    --dpo-ckpt $P1/dpo_ep250000.pt --sac-ckpt $P1/sac_ep250000.pt \
    --dream-ckpt $P1/dream_ep250000.pt --rule-based-expert \
    --base-game-only --log-moves --device cuda --output-base runs/A/phase2-grpo
```

#### Example: recipe `A`, PPO run (starts from the same distilled weights)

```bash
PYTHONPATH=. python scripts/train_phase2.py --algo ppo \
    --games 1250000 --block-size 64 --vectorized --concurrent-blocks 8 \
    --snapshot-interval 10000 --checkpoint-interval 10000 \
    --kl-target 0.05 --drift-ceiling 2.0 --ewc-lambda 0 --d-model 512 \
    --skip-distillation --init-ckpt runs/A/phase2-grpo/training-*/checkpoints/super_agent_distilled.pt \
    --ppo-ckpt $P1/ppo_ep250000.pt --grpo-ckpt $P1/grpo_ep250000.pt \
    --dpo-ckpt $P1/dpo_ep250000.pt --sac-ckpt $P1/sac_ep250000.pt \
    --dream-ckpt $P1/dream_ep250000.pt --rule-based-expert \
    --base-game-only --log-moves --device cuda --output-base runs/A/phase2-ppo
```

The teacher checkpoints are still passed in the PPO run because the league
pool is built from them.

#### What changes for the other recipes

| Recipe | Add to the shared settings |
|---|---|
| `A-plus` | same as `A`, plus `--min-fixed-fraction 0.40 --expect-pool-size 30` |
| `B-grpo` | `--teacher-set grpo:grpo_s020:$P1/grpo_ep20000.pt` … one per checkpoint at 20k, 50k, 100k, 150k, 200k, 250k episodes; `--grpo-ckpt $P1/grpo_ep250000.pt --league-algos grpo --league-grid 10000,20000,…,250000 --no-rule-based-opponent --expect-pool-size 26` |
| `B-ppo` | the same with `ppo` in place of `grpo` |
| `D` | `python scripts/mint_random_init.py --out D/super_agent_random_init.pt --num-experts 6 --d-model 512`, then both runs use `--skip-distillation --init-ckpt D/super_agent_random_init.pt --league-algos __none__ --no-rule-based-opponent --expect-pool-size 1` |

In every recipe the GRPO run distils, and the PPO run loads that run's
`super_agent_distilled.pt`, so both start from identical weights.

### One-command pipelines (as used for the paper)

| Script | What it runs |
|---|---|
| `scripts/rerun/run_full_pipeline.sh` | preflight checks → Phase 1 → recipe `A` (both runs) → quick evaluations. `SMOKE=1` runs a ~26-minute rehearsal with tiny budgets |
| `scripts/rerun/run_phase1_all.sh` | Phase 1 only |
| `scripts/rerun/run_phase2_both.sh` | recipe `A`, GRPO then PPO |
| `scripts/rerun/run_ablation.sh` | recipes `A-plus`, `B-grpo`, `B-ppo`, `D` (both runs each), then the qualifiers and the super Elo. `CONCURRENCY=6 bash scripts/rerun/run_ablation.sh`; `STAGES=score` for scoring only |
| `scripts/rerun/run_playoff.sh` | the 20-agent playoff |
| `scripts/rerun/run_llm_benchmark.sh` | starts an SGLang server and plays an LLM against the field |

The scripts find the repo from their own location. Run outputs go to `runs/`
inside the repo by default; set `RERUN=/path/to/outputs` to put them elsewhere.

---

## Evaluation

The paper's evaluation has five stages. Each narrows the field and plays more
games per pair.

| Stage | Who plays | Games per pair | Total |
|---|---|---:|---:|
| Qualifiers (one per recipe) | the recipe's 20 checkpoints (10 per run) | 300 | 285,000 |
| Super Elo | top 10 of each recipe (50 agents) | 500 | 612,500 |
| Playoff | top 20 of the super Elo | 2,000 | 380,000 |
| Baseline anchor | the 20 playoff agents vs. `random` and `rule_based` | 1,000 | 40,000 |
| LLMs | each LLM vs. the 20 playoff agents + `random` + `rule_based` | 200 | 8,800 |

Seats are swapped every game. Ratings are Bradley–Terry fits with 95%
intervals from 500 bootstrap samples. Draws count as half a win.

### Round-robin tournament: `scripts/elo_tournament.py`

Used for the qualifiers, the super Elo and the playoff.

```bash
PYTHONPATH=. python scripts/elo_tournament.py --base-game-only \
    --entrant champ:super_agent:hf/agents/B-grpo_grpo_g870000.pt \
    --entrant a_final:super_agent:hf/agents/A_grpo_final.pt \
    --entrant ppo:ppo:hf/teachers/ppo_ep250000.pt \
    --entrant rule_based:rule_based \
    --games 500 --batch-games 50 --device cuda --out results/my-tournament
```

| Argument | Meaning |
|---|---|
| `--entrant LABEL:TYPE[:CKPT]` | repeatable; every entrant plays every other |
| `--games` | games per pair (300 qualifiers, 500 super Elo, 2,000 playoff) |
| `--batch-games 50` | plays 50 games at once per pair on the GPU (about 3× faster) |
| `--shard I/N` | run part of the pairs; merge with `scripts/rerun/merge_shards.py` |
| `--resume` | skip pairs already in `results.jsonl` |
| `--bootstrap` | bootstrap samples for the intervals (default 500) |
| `--log-moves` | save every move |

Output: `elo_table.md` (Bradley–Terry ratings), `win_matrix.md`,
`results.jsonl`. `scripts/rerun/match_record.py` ranks the same results by
matches won instead.

### Baseline anchor: `scripts/rerun/score_vs_random.py`

```bash
PYTHONPATH=. python scripts/rerun/score_vs_random.py \
    --table results/super-elo/elo_table.md --entrants super-entrants.tsv \
    --top 20 --games 1000 --baseline random --device cuda --batch-games 50 \
    --out results/vs-random
```

Run it again with `--baseline rule_based`. It reports win rates with Wilson
intervals.

### LLM benchmark: `scripts/rerun/run_llm_benchmark.sh`

```bash
bash scripts/rerun/run_llm_benchmark.sh                          # Qwen3-30B-A3B
MODEL=google/gemma-4-31B-it NAME=gemma4-31b bash scripts/rerun/run_llm_benchmark.sh
```

We used 200 games per pair at temperature 0.0. The LLM sees the same
observation and legal-move list as the agents. A reply that cannot be read, or
that names an illegal move, is replaced by a random legal move and counted.

---

## Logs and figures

- TensorBoard: `<run>/runs/` (Phase 2) and `<campaign>/phase1/tensorboard/`.
- Move logs of every training and evaluation game: `game-moves/`.
- Paper figures: `python paper/make_figures.py --campaign <run folder>`
  regenerates every training-curve figure from the TensorBoard logs.

## More documentation

- [`docs/`](docs/): how each algorithm works, the architecture, the Phase-2
  pipeline and training loops.
- [`paper/alpha_kitten.pdf`](paper/alpha_kitten.pdf): methods, results and
  limitations in full.
