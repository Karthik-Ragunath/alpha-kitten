# Phase 2 Pipeline — Training & Inference (Implementation Reference)

This document is the engineer-level companion to the paper
([`paper/alpha_kitten.pdf`](../paper/alpha_kitten.pdf)). It walks the actual code, file by file, and shows what happens at every step
of training and inference, including the differences between the two
continual-learning setups (per-opponent buffers vs. experience replay).

The blog explains *why*; this file explains *what the code does, line by line,
and what each switch toggles*.

---

## Component map

```
src/phase2/
  super_agent.py          # MoE architecture + PPO update loop
  league.py               # PFSP matchmaking + frozen snapshots + Elo
  elo_rating.py           # K=32 Elo bookkeeping
  continual_learner.py    # EWC + ExperienceReplay
  policy_distillation.py  # Stage-1/Stage-2 KL distillation

scripts/
  train_phase2.py         # End-to-end training entry point
  inference.py            # Head-to-head play between any two agents

.vscode/launch.json       # 9 launch configs (replay on/off, smoke, inference)
```

The `SuperAgent` is built on top of the same `TransformerBackbone` (`src/agents/networks.py`)
that every Phase-1 specialist uses — that's what makes warm-starting from
`MaskedPolicyHead.fc` weights well-defined: every expert head is the same
shape (`Linear(256, 186)`).

---

## 1. The `SuperAgent` (MoE architecture)

`SuperAgent` is the single learnable agent in Phase 2. It owns three modules
and one optimizer:

```python
# src/phase2/super_agent.py
self.backbone     = TransformerBackbone(obs_dim=obs_dim, d_model=d_model)
self.moe_policy   = MoEPolicyHead(d_model, num_actions, num_experts, top_k)
self.value_head   = ValueHead(d_model)
self.policy_module = PolicyModule(self.backbone, self.moe_policy)  # for EWC
self.optimizer    = torch.optim.Adam(self._all_params(), lr=lr)
self.rollout_buffer = RolloutBuffer(max_size=rollout_capacity)
```

`PolicyModule` is a small `nn.Module` wrapper that feeds `(obs, mask)` through
`backbone → moe_policy` and returns log-probabilities. EWC tracks parameters
through this module, so its Fisher matrix only covers policy params — the
value head is excluded since Fisher is `E[(∇ log π)²]`.

### 1.1 The MoE head

```python
class MoEPolicyHead(nn.Module):
    def __init__(self, feature_dim=256, num_actions=186, num_experts=5, top_k=2):
        self.experts = nn.ModuleList([
            nn.Linear(feature_dim, num_actions) for _ in range(num_experts)
        ])
        self.gating = GatingNetwork(feature_dim, num_experts, top_k)

    def forward(self, features, action_mask):
        gate_weights, lb_loss = self.gating(features)         # (B, 5), scalar
        expert_outputs = torch.stack(
            [expert(features) for expert in self.experts], dim=1
        )                                                     # (B, 5, 186)
        combined = (gate_weights.unsqueeze(-1) * expert_outputs).sum(dim=1)
        combined = combined.masked_fill(~action_mask.bool(), float("-inf"))
        log_probs = F.log_softmax(combined, dim=-1)
        return log_probs, lb_loss
```

All five experts run on every forward pass; the gating weights are sparse
(top-2), so three of them are zeroed in the weighted sum. That kills their
gradient on a per-sample basis but lets the gate accumulate signal across
samples for load balancing.

The illegal-action handling (`masked_fill` with `-inf`) happens *before*
softmax so the surviving probabilities renormalize over the legal set.

### 1.2 Top-2 gating + load balance

```python
class GatingNetwork(nn.Module):
    def __init__(self, input_dim=256, num_experts=5, top_k=2):
        self.gate = nn.Linear(input_dim, num_experts)

    def forward(self, features):
        logits = self.gate(features)                          # (B, 5)
        top_k_logits, top_k_indices = torch.topk(logits, self.top_k, dim=-1)
        top_k_weights = F.softmax(top_k_logits, dim=-1)       # (B, 2), sums to 1
        weights = torch.zeros_like(logits)
        weights.scatter_(1, top_k_indices, top_k_weights)     # sparse (B, 5)

        avg_weights = weights.mean(dim=0)                     # (5,)
        load_balance_loss = self.num_experts * (avg_weights * avg_weights).sum()
        return weights, load_balance_loss
```

Load-balance loss `L = N · Σ w̄ᵢ²` ranges from 1 (uniform) to N (collapse).
Multiplied by `lb_coeff=0.01` in the total loss — strong enough to nudge
toward balance, weak enough not to override the policy gradient.

### 1.3 Warm-starting experts from Phase-1 specialists

```python
def initialize_from_experts(self, expert_agents):
    for i, agent in enumerate(expert_agents[: len(self.moe_policy.experts)]):
        ph_fc = self._extract_policy_head_fc(agent)
        if ph_fc is None:
            continue
        self.moe_policy.experts[i].weight.data.copy_(ph_fc.weight.data)
        self.moe_policy.experts[i].bias.data.copy_(ph_fc.bias.data)

@staticmethod
def _extract_policy_head_fc(agent):
    if hasattr(agent, "policy_head") and hasattr(agent.policy_head, "fc"):
        return agent.policy_head.fc                  # GRPO, DPO
    if hasattr(agent, "actor_head") and hasattr(agent.actor_head, "fc"):
        return agent.actor_head.fc                   # SAC
    if hasattr(agent, "network") and hasattr(agent.network, "policy_head"):
        return agent.network.policy_head.fc          # PPO
    if hasattr(agent, "strategy_net") and hasattr(agent.strategy_net, "head"):
        return agent.strategy_net.head               # DREAM
    return None
```

This is the only place where Phase-1 weights enter the super-agent. The
backbone is *not* copied — it stays randomly initialized and learns a shared
representation during distillation + Phase-2 RL.

### 1.4 PPO update with EWC injection

```python
def update(self, **kwargs):
    episode_data = kwargs.get("episode_data")
    extra_loss_fn = kwargs.get("extra_loss_fn")     # e.g. ewc.penalty
    if episode_data:
        self._store_episode(episode_data)
    if self.rollout_buffer.size < self.batch_size:
        return {}

    for _ in range(self.ppo_epochs):
        for batch in self.rollout_buffer.get_batches(...):
            self._update_step(batch, extra_loss_fn=extra_loss_fn)

    self.rollout_buffer.clear()
```

`_store_episode` recomputes `V(s)` and `log π(a|s)` with the current network
*before* adding the trajectory to the rollout buffer. This is the fix
Part-1.5 walks through — never trust the trajectory dict to carry value or
log-prob.

The single PPO update step:

```python
def _update_step(self, batch, extra_loss_fn=None):
    features = self.backbone(obs)
    log_probs, lb_loss = self.moe_policy(features, masks)
    values = self.value_head(features)
    action_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)

    # PPO clipped surrogate
    ratio = (action_log_probs - old_log_probs).exp()
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages
    policy_loss = -torch.min(surr1, surr2).mean()

    value_loss = F.mse_loss(values, returns)
    entropy = -(probs * safe_log_probs).sum(dim=-1).mean()

    loss = (policy_loss
            + value_coeff * value_loss        # 0.5
            - entropy_coeff * entropy         # -0.01
            + lb_coeff * lb_loss)             # +0.01

    if extra_loss_fn is not None:
        extra = extra_loss_fn()               # ewc.penalty()
        if extra is not None and torch.is_tensor(extra):
            loss = loss + extra

    self.optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(self._all_params(), max_grad_norm)
    self.optimizer.step()
```

The EWC penalty rides along *inside* the same backward pass as PPO — there's
only ever one optimizer step per minibatch.

---

## 2. Policy distillation (Stages 1 & 2)

`PolicyDistiller` warm-starts the backbone before RL takes over.

```python
# src/phase2/policy_distillation.py
def distill_step(self, obs, action_masks, teacher_idx=None):
    with torch.no_grad():
        if teacher_idx is not None:
            teacher_probs = self._get_teacher_probs(
                self.teachers[teacher_idx], obs, action_masks)
        else:
            all_probs = [self._get_teacher_probs(t, obs, action_masks)
                         for t in self.teachers]
            teacher_probs = torch.stack(all_probs).mean(dim=0)

    features = self.student_backbone(obs)
    result = self.student_policy(features, action_masks)
    student_log_probs = result[0] if isinstance(result, tuple) else result

    kl_loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
    self.optimizer.zero_grad()
    kl_loss.backward()
    self.optimizer.step()
    return {"distill/kl_loss": kl_loss.item()}
```

**Teacher target estimation** is Monte-Carlo because Phase-1 agents don't all
expose logits the same way. We sample `select_action` 20 times per state and
build a histogram:

```python
def _get_teacher_probs(self, teacher, obs, action_masks):
    for i in range(batch_size):
        action_counts = np.zeros(action_masks.shape[1])
        for _ in range(20):
            a = teacher.select_action(obs_np, mask_np)
            action_counts[a] += 1
        probs[i] = action_counts / 20
    return probs
```

**Student output** is direct (no MC needed): a single forward pass through
the MoE returns the full log-prob distribution.

The training script wires the two stages together with `teacher_idx`:

```python
# scripts/train_phase2.py
if stage1_steps > 0:
    for t_idx, teacher in enumerate(teachers):
        for step in range(stage1_steps):
            obs_t, mask_t = _sample_batch()
            distiller.distill_step(obs_t, mask_t, teacher_idx=t_idx)

if stage2_steps > 0:
    for step in range(stage2_steps):
        obs_t, mask_t = _sample_batch()
        distiller.distill_step(obs_t, mask_t, teacher_idx=None)  # mix
```

Distillation observations are gathered by playing teacher-vs-teacher games
(`_collect_distill_observations`); when no teachers have checkpoints, we
fall back to randomly generated observations with random legal-action masks
so the loop still runs. Distillation can be skipped entirely with
`--skip-distillation`.

The same parameters that the distiller updates (`super_agent.backbone` and
`super_agent.moe_policy`) are picked up by `super_agent.optimizer` afterwards
— PyTorch is fine with multiple optimizers referencing the same parameters,
so the warm-start is preserved when Stage 3 starts.

---

## 3. League (PFSP + Elo + frozen snapshots)

```python
# src/phase2/league.py
def select_opponent(self, learner_id):
    opponents = [aid for aid in self.agents if aid != learner_id]
    if self._rng.random() < self.pfsp_p and self.matchup_results.get(learner_id):
        weights = []
        for opp_id in opponents:
            results = self.matchup_results[learner_id].get(opp_id, [])
            loss_rate = 1.0 - np.mean(results) if results else 0.5
            weights.append(max(loss_rate, 0.01))
        probs = [w / sum(weights) for w in weights]
        return self._rng.choices(opponents, weights=probs, k=1)[0]
    return self._rng.choice(opponents)         # 30%: pure random
```

Frozen snapshots are real deep copies — this is the trap Part-3 calls out:

```python
def add_snapshot(self, agent, base_id):
    snapshot_id = f"{base_id}_snapshot_{self._step_count}"
    snapshot = copy.deepcopy(agent)
    for sub in ("backbone", "moe_policy", "value_head", "network"):
        if hasattr(snapshot, sub):
            for p in getattr(snapshot, sub).parameters():
                p.requires_grad = False
    self.add_agent(snapshot, snapshot_id, frozen=True)
    return snapshot_id
```

`play_match` runs a full 2-player game, updates both Elos (or `update_draw`),
and accumulates a per-matchup win/loss history that PFSP reads back next
round. With `collect_trajectory=True` it also returns a per-step list of
`(player_idx, obs, action_mask, action, reward)` tuples — that's what
`SuperAgent.update` and the EWC buffers consume.

Elo is K=32 standard:

```python
# src/phase2/elo_rating.py
def update(self, winner_id, loser_id):
    r_w, r_l = self.get_rating(winner_id), self.get_rating(loser_id)
    e_w = self.expected_score(r_w, r_l)
    self.ratings[winner_id] = r_w + self.k_factor * (1.0 - e_w)
    self.ratings[loser_id]  = r_l + self.k_factor * (0.0 - (1 - e_w))
```

---

## 4. Continual learning (EWC + optional Replay)

### 4.1 EWC

```python
# src/phase2/continual_learner.py
class EWC:
    def __init__(self, model, ewc_lambda=1000.0):
        self.model = model
        self.ewc_lambda = ewc_lambda
        self._fisher = {}
        self._optimal_params = {}
        self._task_count = 0
```

`compute_fisher` does **per-sample** backward passes (this is the subtle
correctness point — backwarding the batch *mean* underestimates Fisher by
`batch_size²`):

```python
def compute_fisher(self, data_loader, device):
    fisher = {n: torch.zeros_like(p) for n, p in self.model.named_parameters()
              if p.requires_grad}
    total_samples = 0
    for batch in data_loader:
        output = self.model(obs, masks)               # log_probs from PolicyModule
        log_probs = F.log_softmax(output, dim=-1)     # no-op when already log_probs
        action_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)

        for idx in range(obs.shape[0]):
            self.model.zero_grad()
            action_log_probs[idx].backward(retain_graph=(idx < B-1))
            for n, p in self.model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    fisher[n] += p.grad.data.pow(2)
        total_samples += obs.shape[0]

    for n in fisher:
        fisher[n] /= max(total_samples, 1)

    if self._task_count == 0:
        self._fisher = fisher
    else:
        for n in fisher:
            self._fisher[n] = (self._fisher[n] * self._task_count + fisher[n]) \
                              / (self._task_count + 1)

    self._optimal_params = {n: p.data.clone()
                            for n, p in self.model.named_parameters() if p.requires_grad}
    self._task_count += 1
```

Two things to call out:

1. The accumulated Fisher is a running mean over all past `compute_fisher`
   calls — every call carries equal weight. Whichever opponent triggers
   `compute_fisher` more frequently dominates (PFSP-frequency-weighted).
2. `_optimal_params` is overwritten on every call, so the EWC anchor *moves*
   to the current weights every Fisher update. The penalty pulls back toward
   the most recent θ\* that already balanced past tasks — not toward the
   original θ\*ₐ.

The penalty itself is a cheap dict lookup:

```python
def penalty(self):
    if not self._fisher or not self._optimal_params:
        return torch.tensor(0.0)
    loss = torch.tensor(0.0, device=next(self.model.parameters()).device)
    for n, p in self.model.named_parameters():
        if n in self._fisher and p.requires_grad:
            loss += (self._fisher[n].to(p.device) *
                     (p - self._optimal_params[n].to(p.device)).pow(2)).sum()
    return self.ewc_lambda * loss
```

### 4.2 ExperienceReplay (only used with `--use-replay`)

```python
class ExperienceReplay:
    def __init__(self, capacity=10000, replay_ratio=0.3):
        self._current = []      # 70% — recent
        self._historical = []   # 30% — uniform sample of all archived
        self._hist_count = 0
```

`add_current` appends recent samples (capped). `archive_current` flushes
`_current` into `_historical` using **reservoir sampling** so the historical
buffer is a uniform sample of *all* archived samples ever seen, regardless
of how many archives have happened:

```python
def archive_current(self):
    max_hist = int(self.capacity * self.replay_ratio)
    for sample in self._current:
        self._hist_count += 1
        if len(self._historical) < max_hist:
            self._historical.append(sample)
        else:
            idx = np.random.randint(0, self._hist_count)
            if idx < max_hist:
                self._historical[idx] = sample
    self._current = []

def sample(self, batch_size):
    n_hist = min(int(batch_size * self.replay_ratio), len(self._historical))
    n_current = min(batch_size - n_hist, len(self._current))
    # mix the two compartments and return
```

---

## 5. End-to-end training loop

The whole pipeline is driven by `scripts/train_phase2.py`:

```python
# scripts/train_phase2.py (abridged)

# (1) Load Phase-1 teachers, instantiate but only load weights if ckpt exists.
teachers = [_load_teacher(name, cls, ckpts.get(name), device)
            for name, cls in TEACHER_SPEC]   # ppo, grpo, dpo, sac, dream

# (2) Build SuperAgent, warm-start expert heads from teachers.
super_agent = SuperAgent(NUM_ACTIONS, OBS_DIM, num_experts=len(teachers), ...)
super_agent.initialize_from_experts(teachers)

# (3) Distillation (Stage 1 + Stage 2). Skipped if --skip-distillation.
if not args.skip_distillation:
    run_distillation(super_agent, teachers, stage1_steps, stage2_steps, ...)

# (4) League: random + rule_based + every teacher-with-ckpt + super_agent.
league = League(num_players=2, max_turns=300, snapshot_interval=200, seed=42)
league.add_agent(RandomAgent(...), "random", frozen=True)
league.add_agent(RuleBasedAgent(...), "rule_based", frozen=True)
for name, _ in TEACHER_SPEC:
    if ckpts.get(name) and Path(ckpts[name]).exists():
        league.add_agent(teacher_for(name), name, frozen=True)
league.add_agent(super_agent, "super_agent", frozen=False)

# (5) Continual-learning machinery, switching on --use-replay.
ewc = EWC(super_agent.policy_module, ewc_lambda=1000.0)
if args.use_replay:
    replay = ExperienceReplay(capacity=10000, replay_ratio=0.3)
else:
    opponent_buffers = defaultdict(list)

# (6) Stage-3 league loop.
for game in range(args.games):
    opponent_id = league.select_opponent("super_agent")           # PFSP
    rewards, trajectory = league.play_match(
        "super_agent", opponent_id, seed=args.seed + game,
        collect_trajectory=True,
    )

    # PPO update with EWC penalty.
    super_agent.update(
        episode_data={"trajectory": trajectory},
        extra_loss_fn=ewc.penalty if args.ewc_lambda > 0 else None,
    )

    # Feed Fisher in whichever mode is active.
    learner_steps = [s for s in trajectory if s["player_idx"] == 0]
    if args.use_replay:
        replay.add_current(learner_steps)
        if len(replay._current) >= args.fisher_batch:
            ewc.compute_fisher(_to_fisher_batch(replay.sample(args.fisher_batch)),
                               device=super_agent.device)
            replay.archive_current()       # roll current → historical
    else:
        opponent_buffers[opponent_id].extend(learner_steps)
        if len(opponent_buffers[opponent_id]) >= args.fisher_batch:
            ewc.compute_fisher(_to_fisher_batch(opponent_buffers[opponent_id]),
                               device=super_agent.device)
            opponent_buffers[opponent_id] = []

    if league.should_snapshot():
        league.add_snapshot(super_agent, "super_agent")
```

### 5.1 The two setups, side by side

| Aspect | `--use-replay` OFF (default) | `--use-replay` ON |
|---|---|---|
| Storage | `dict[opp_id, list[step]]` | `ExperienceReplay(10k, 70/30)` |
| Fisher trigger | One opponent's buffer hits `--fisher-batch` | Current compartment hits `--fisher-batch` |
| Fisher data | 100% from one opponent | 70% recent / 30% reservoir-sampled history |
| First Fisher | Slow (waits for one opponent to fill) | Fast (any 1024 samples trigger) |
| Per-opponent peaks | Preserved | Diluted by mix |
| Long-run weighting | ≈ PFSP frequency | ≈ PFSP frequency |

Same EWC accumulation formula, same penalty term — only the *data fed to
`compute_fisher`* differs.

### 5.2 What gets logged

`TrainingLogger` writes to TensorBoard at `runs/phase2/<experiment_name>/`:

```python
logger.log_text("config", str(vars(args)))         # full config snapshot
logger.log_scalars(train_metrics, game)            # PPO losses, lb_loss, extra_loss
logger.log_scalars({"ewc/task_count": ...}, game)  # bumps on each Fisher fire
logger.log_scalars({"league/elo_super": ...}, game)
logger.log_scalars({f"elo/{name}": rating}, game)  # per-agent Elo
logger.log_scalars({"league/num_agents": ...}, game)  # bumps on each snapshot
```

Console output every 100 games: full Elo ranking. Periodic checkpoints land
in `--checkpoint-dir`.

---

## 6. Inference

`scripts/inference.py` is unchanged structurally — it already supports
`super_agent` via the `AGENT_REGISTRY` lookup. The key wiring:

```python
# scripts/inference.py
AGENT_REGISTRY = {
    "random": RandomAgent, "rule_based": RuleBasedAgent,
    "ppo": PPOAgent, "grpo": GRPOAgent, "dpo": DPOAgent,
    "sac": SACAgent, "dream": DREAMAgent,
    "super_agent": SuperAgent,
}

def create_agent(name, checkpoint=None):
    if name == "super_agent":
        agent = SuperAgent(NUM_ACTIONS, OBS_DIM, agent_id=name, num_experts=5)
    elif name in ("random", "rule_based"):
        agent = AGENT_REGISTRY[name](NUM_ACTIONS, OBS_DIM, seed=42)
    else:
        agent = AGENT_REGISTRY[name](NUM_ACTIONS, OBS_DIM, agent_id=name)
    if checkpoint:
        agent.load(Path(checkpoint))
    return agent
```

`SuperAgent.select_action` is a single forward pass — no MC sampling, no
gradients:

```python
def select_action(self, obs, action_mask, **kwargs):
    if action_mask.sum() == 0:
        return 0
    with torch.no_grad():
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        mask_t = torch.FloatTensor(action_mask).unsqueeze(0).to(self.device)
        features = self.backbone(obs_t)
        log_probs, _ = self.moe_policy(features, mask_t)
        probs = log_probs.exp() * mask_t
        # NaN / zero guard
        if torch.isnan(probs).any() or probs.sum() < 1e-10:
            legal = np.where(action_mask > 0)[0]
            return int(np.random.choice(legal))
        probs = probs / probs.sum(dim=-1, keepdim=True)
        action = torch.distributions.Categorical(probs).sample()
    return action.item()
```

Notice that `select_action` doesn't even go near the value head or the gate's
load-balance loss — those are training-only. At inference, only
`backbone → moe_policy → sample` is on the hot path.

`get_gating_weights(obs)` returns the live gate distribution for analysis —
useful for "which expert was consulted in this state":

```python
def get_gating_weights(self, obs):
    with torch.no_grad():
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        features = self.backbone(obs_t)
        weights, _ = self.moe_policy.gating(features)
    return weights.cpu().numpy()[0]   # (5,) sparse, two non-zero
```

---

## 7. Save/load format

```python
def save(self, path):
    torch.save({
        "backbone":   self.backbone.state_dict(),
        "moe_policy": self.moe_policy.state_dict(),
        "value_head": self.value_head.state_dict(),
        "optimizer":  self.optimizer.state_dict(),
    }, str(path))
```

The optimizer state is included, so a saved checkpoint can resume training
mid-run if a script wants to. Loading is permissive — if optimizer state
fails to deserialize (e.g. param-group structure changed), the load
silently skips it and you continue with a fresh optimizer:

```python
def load(self, path):
    ckpt = torch.load(str(path), map_location=self.device, weights_only=True)
    self.backbone.load_state_dict(ckpt["backbone"])
    self.moe_policy.load_state_dict(ckpt["moe_policy"])
    self.value_head.load_state_dict(ckpt["value_head"])
    if "optimizer" in ckpt:
        try:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        except (ValueError, KeyError):
            pass
```

---

## 8. Commands

All commands assume the `exploding-kittens-rl` pyenv virtualenv is active.

### Training: per-opponent buffers (default)

```bash
python scripts/train_phase2.py \
    --games 2000 \
    --ewc-lambda 1000 \
    --fisher-batch 1024 \
    --snapshot-interval 200 \
    --distill-stage1-steps 200 \
    --distill-stage2-steps 200 \
    --distill-games 20 \
    --ppo-ckpt checkpoints/ppo_ep100000.pt \
    --grpo-ckpt checkpoints/grpo_ep100000.pt \
    --dpo-ckpt checkpoints/dpo_ep100000.pt \
    --sac-ckpt checkpoints/sac_ep100000.pt \
    --dream-ckpt checkpoints/dream_ep100000.pt \
    --checkpoint-dir checkpoints/phase2_per_opp \
    --experiment-name phase2_per_opp
```

### Training: experience replay

```bash
python scripts/train_phase2.py \
    --games 2000 \
    --use-replay \
    --replay-capacity 10000 \
    --replay-ratio 0.3 \
    --ewc-lambda 1000 \
    --fisher-batch 1024 \
    --snapshot-interval 200 \
    --distill-stage1-steps 200 \
    --distill-stage2-steps 200 \
    --distill-games 20 \
    --ppo-ckpt checkpoints/ppo_ep100000.pt \
    --grpo-ckpt checkpoints/grpo_ep100000.pt \
    --dpo-ckpt checkpoints/dpo_ep100000.pt \
    --sac-ckpt checkpoints/sac_ep100000.pt \
    --dream-ckpt checkpoints/dream_ep100000.pt \
    --checkpoint-dir checkpoints/phase2_replay \
    --experiment-name phase2_replay
```

### Training: smoke test (no teachers, no distillation, ~50 games)

```bash
python scripts/train_phase2.py \
    --games 50 \
    --snapshot-interval 20 \
    --fisher-batch 256 \
    --skip-distillation \
    --checkpoint-dir checkpoints/phase2_smoke \
    --experiment-name phase2_smoke
```

### Training: skip distillation but keep teachers as opponents

```bash
python scripts/train_phase2.py \
    --games 1000 \
    --skip-distillation \
    --ppo-ckpt checkpoints/ppo_ep100000.pt \
    --grpo-ckpt checkpoints/grpo_ep100000.pt \
    --dpo-ckpt checkpoints/dpo_ep100000.pt \
    --sac-ckpt checkpoints/sac_ep100000.pt \
    --dream-ckpt checkpoints/dream_ep100000.pt \
    --checkpoint-dir checkpoints/phase2_no_distill
```

### Inference: super-agent vs random (50 games, summary only)

```bash
python scripts/inference.py \
    --agent1 super_agent --ckpt1 checkpoints/phase2_per_opp/super_agent_final.pt \
    --agent2 random \
    --games 50 --quiet
```

### Inference: super-agent vs rule-based (50 games, narrated)

```bash
python scripts/inference.py \
    --agent1 super_agent --ckpt1 checkpoints/phase2_per_opp/super_agent_final.pt \
    --agent2 rule_based \
    --games 50
```

### Inference: super-agent (replay-trained) vs every Phase-1 specialist

```bash
for opp in ppo grpo dpo sac dream; do
    python scripts/inference.py \
        --agent1 super_agent --ckpt1 checkpoints/phase2_replay/super_agent_final.pt \
        --agent2 $opp        --ckpt2 checkpoints/${opp}_ep100000.pt \
        --games 50 --quiet
done
```

### Inference: head-to-head between the two super-agents

```bash
python scripts/inference.py \
    --agent1 super_agent --ckpt1 checkpoints/phase2_per_opp/super_agent_final.pt \
    --agent2 super_agent --ckpt2 checkpoints/phase2_replay/super_agent_final.pt \
    --games 100 --quiet
```

### TensorBoard

```bash
tensorboard --logdir runs/phase2
```

### Tests

```bash
# Phase-2 only
python -m pytest tests/test_phase2/ -v

# Full suite
python -m pytest tests/ -v
```

### VS Code launch configs

`.vscode/launch.json` already includes:

- `Phase 2 — Train (per-opponent buffers, replay OFF)`
- `Phase 2 — Train (Experience Replay ON)`
- `Phase 2 — Smoke test (50 games, no distillation)`
- `Phase 2 — Inference: super_agent vs random`
- `Phase 2 — Inference: super_agent vs rule_based`
- `Phase 2 — Inference: super_agent (replay) vs grpo`
- `Phase 2 — Inference: super_agent (per-opp) vs all (verbose)`
- `Phase 1 — Train PPO`
- `Pytest — All Phase 2 tests`

Pick one in the Run-and-Debug panel and hit F5.
