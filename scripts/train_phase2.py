"""Phase 2 training: League + MoE Super-Agent (PPO + EWC + PFSP + optional Replay).

This implements the Part-3 pipeline end-to-end:

  Step 0: Build the MoE SuperAgent (backbone + 5 expert heads + gate + value head)
  Step 1: (Optional) Load Phase-1 teachers, warm-start expert heads
  Step 2: (Optional) Distillation. v1: Stage 1 (per teacher, sequential) then
          Stage 2 (uniform teacher mix). --distill-v2: Stage 1 (expert-aligned,
          exact logits, all teachers at once, gate untouched) then Stage 2
          (DAgger: same loss on student-play states). Gate trains in Step 3.
  Step 3: League training (PFSP) with PPO + EWC; periodic snapshots; Elo

EWC's Fisher can be fed in two configurations (toggle via --use-replay):

  Per-opponent (default, --use-replay false):
      One buffer per opponent. Fisher fires when an opponent's buffer reaches
      --fisher-batch samples; cleared after.

  Experience-replay (--use-replay true):
      Single replay buffer split 70/30 (current/historical), historical filled
      via reservoir sampling. Fisher fires from a 70/30 mixture batch when the
      current compartment reaches --fisher-batch samples.

Examples:
  # Bare-bones run (no distillation, no teachers, replay off)
  python scripts/train_phase2.py --games 200

  # Full pipeline with replay enabled
  python scripts/train_phase2.py --games 2000 --use-replay \
      --ppo-ckpt checkpoints/ppo_ep100000.pt \
      --grpo-ckpt checkpoints/grpo_ep100000.pt \
      --dpo-ckpt checkpoints/dpo_ep100000.pt \
      --sac-ckpt checkpoints/sac_ep100000.pt \
      --dream-ckpt checkpoints/dream_ep100000.pt \
      --distill-stage1-steps 200 --distill-stage2-steps 200
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import torch

# When stdout is piped (e.g. `python ... | tee log`), Python switches to block
# buffering (~4-8KB) and progress lines can lag many minutes behind. Force
# line buffering so logs stream live regardless of how the script is launched.
sys.stdout.reconfigure(line_buffering=True)

from src.agents.base_agent import BaseAgent
from src.agents.dpo_agent import DPOAgent
from src.agents.dream_agent import DREAMAgent
from src.agents.grpo_agent import GRPOAgent
from src.agents.ppo_agent import PPOAgent
from src.agents.random_agent import RandomAgent
from src.agents.rule_based_agent import RuleBasedAgent
from src.agents.sac_agent import SACAgent
from src.environment.action_space import NUM_ACTIONS
from src.environment.exploding_kittens_env import ExplodingKittensEnv
from src.environment.observation import OBS_DIM
from src.phase2.continual_learner import EWC, ExperienceReplay
from src.phase2.league import League
from src.phase2.policy_distillation import PolicyDistiller, PolicyDistillerV2
from src.phase2.super_agent import SuperAgent
from src.utils.logger import TrainingLogger


# Phase-1 specialist order matches the MoE expert slots (0=PPO, 1=GRPO, 2=DPO,
# 3=SAC, 4=DREAM). Keep this consistent with initialize_from_experts.
TEACHER_SPEC = [
    ("ppo", PPOAgent),
    ("grpo", GRPOAgent),
    ("dpo", DPOAgent),
    ("sac", SACAgent),
    ("dream", DREAMAgent),
]

# Extra LEAGUE OPPONENTS (not distillation teachers): a pre-committed, evenly
# spaced grid of Phase-1 checkpoints, plus each specialist's best checkpoint.
# Picked as a grid rather than cherry-picked so the choice is defensible; the
# "best" entry is smoothed before argmax because a raw 100-game eval argmax is
# mostly luck. See _best_checkpoint_episode.
#
# These go into the league pool ONLY. TEACHER_SPEC and the `teachers` list are
# deliberately untouched, so the 6 MoE expert slots keep their 1:1 teacher
# mapping (0=PPO ... 4=DREAM, 5=rule_based) and distillation is unaffected.
LEAGUE_EXTRA_GRID = (50000, 100000, 150000, 200000)


def _trajectory_to_fisher_batch(steps: list[dict]) -> list[dict[str, torch.Tensor]]:
    """Pack a list of learner step dicts into the single-batch list that
    ``EWC.compute_fisher`` expects."""
    if not steps:
        return []
    obs = torch.from_numpy(np.stack([s["obs"] for s in steps])).float()
    actions = torch.from_numpy(np.array([s["action"] for s in steps])).long()
    masks = torch.from_numpy(np.stack([s["action_mask"] for s in steps])).float()
    return [{"obs": obs, "actions": actions, "action_masks": masks}]


def _infer_super_agent_shape(ckpt_path: str) -> tuple[int, int]:
    """Read (num_experts, d_model) from a SuperAgent checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    num_experts = sum(
        1 for k in ckpt["moe_policy"]
        if k.startswith("experts.") and k.endswith(".weight")
    )
    d_model = ckpt["backbone"]["segment_proj.weight"].shape[0]
    return num_experts, d_model


def _infer_game_offset(resume_ckpt: Path, prev_run_dir: Path) -> int:
    """How many games the resumed checkpoint has already been trained for.

    Mid-run checkpoints encode it in the filename (super_agent_g30000.pt);
    final checkpoints inherit the previous run's games (+ its own offset, so
    chained resumes keep accumulating).
    """
    m = re.match(r"super_agent(?:_[a-z]+)?_g(\d+)\.pt$", resume_ckpt.name)
    if m:
        return int(m.group(1))
    prev_config_path = prev_run_dir / "config.json"
    if prev_config_path.exists():
        prev = json.loads(prev_config_path.read_text())
        return int(prev.get("game_offset", 0)) + int(prev.get("games", 0))
    return 0


def _carry_over_previous_run(
    prev_run_dir: Path, run_dir: Path, tb_dir: Path
) -> None:
    """Copy the previous run's artifacts into the new run dir so logs and
    TensorBoard curves are continuous across resumes (paper figures!).

    - train.log -> train_prev.log, config.json -> config_prev.json
    - evals/ -> evals_prev/
    - TensorBoard event files -> the NEW run's TB folder, so pointing
      TensorBoard at the new run shows one continuous curve (the resumed
      run logs with offset steps, see game_offset).
    Checkpoints are NOT copied (large); the lineage is recorded in
    config.json under "resumed_from".
    """
    if not prev_run_dir.exists():
        return
    if (prev_run_dir / "train.log").exists():
        shutil.copy2(prev_run_dir / "train.log", run_dir / "train_prev.log")
    if (prev_run_dir / "config.json").exists():
        shutil.copy2(prev_run_dir / "config.json", run_dir / "config_prev.json")
    if (prev_run_dir / "evals").exists():
        shutil.copytree(
            prev_run_dir / "evals", run_dir / "evals_prev", dirs_exist_ok=True,
        )
    prev_runs = prev_run_dir / "runs"
    if prev_runs.exists():
        tb_dir.mkdir(parents=True, exist_ok=True)
        copied = 0
        for events_file in prev_runs.rglob("events.out.tfevents.*"):
            shutil.copy2(events_file, tb_dir / events_file.name)
            copied += 1
        print(f"  Carried over {copied} TensorBoard event file(s) from "
              f"{prev_run_dir.name} into {tb_dir}")


def _load_teacher(
    name: str, agent_cls: type[BaseAgent], ckpt: Optional[str], device: str
) -> Optional[BaseAgent]:
    """Instantiate a Phase-1 teacher and load weights if a ckpt path is given."""
    agent = agent_cls(NUM_ACTIONS, OBS_DIM, agent_id=name, device=device)
    if ckpt:
        path = Path(ckpt)
        if not path.exists():
            print(f"  [warn] {name} ckpt missing at {path}; using untrained weights")
        else:
            agent.load(path)
            print(f"  Loaded {name} from {path}")
    return agent


# Populated from the --*-ckpt flags so that a custom --teacher-set (whose
# ckpt dict is keyed by NAME, not algorithm) can still locate each
# algorithm's Phase-1 checkpoint directory for the league pool.
_PHASE1_CKPTS: dict[str, str] = {}

_TEACHER_CLASSES = {
    "ppo": PPOAgent, "grpo": GRPOAgent, "dpo": DPOAgent,
    "sac": SACAgent, "dream": DREAMAgent,
}


def _parse_teacher_set(specs: list[str]) -> list[tuple[str, type, str]]:
    """Parse --teacher-set CLASS:NAME:PATH triples into (name, cls, path).

    NAME becomes the agent's `agent_id`, so it must be unique: six teachers
    all called "grpo" would make `next(t for t in teachers if t.agent_id ==
    name)` return the same object six times, make League.add_agent overwrite
    one dict entry, and collapse the six per-teacher distillation KL curves
    into one.
    """
    out: list[tuple[str, type, str]] = []
    seen: set[str] = set()
    for spec in specs:
        parts = spec.split(":")
        if len(parts) != 3:
            raise ValueError(
                f"--teacher-set must be CLASS:NAME:PATH, got {spec!r}")
        cls_name, name, path = (x.strip() for x in parts)
        if cls_name not in _TEACHER_CLASSES:
            raise ValueError(
                f"--teacher-set unknown class {cls_name!r}; "
                f"expected one of {sorted(_TEACHER_CLASSES)}")
        if name in seen:
            raise ValueError(
                f"--teacher-set duplicate NAME {name!r}; names must be unique")
        if not Path(path).exists():
            raise FileNotFoundError(f"--teacher-set checkpoint missing: {path}")
        seen.add(name)
        out.append((name, _TEACHER_CLASSES[cls_name], path))
    return out


def _checkpoint_episodes(ckpt_dir: Path, name: str) -> set[int]:
    """Episode numbers of every <name>_ep<N>.pt in ckpt_dir."""
    out: set[int] = set()
    for p in ckpt_dir.glob(f"{name}_ep*.pt"):
        m = re.fullmatch(rf"{re.escape(name)}_ep(\d+)\.pt", p.name)
        if m:
            out.add(int(m.group(1)))
    return out


def _best_checkpoint_episode(log_path: Path, available: set[int]) -> Optional[int]:
    """Episode of the best-scoring CHECKPOINTED network in a Phase-1 log.

    eval_interval (1000) and checkpoint_interval (10000) are both applied to
    episode+1, so an eval printed as "Episode 120000" measures exactly the
    network saved as <agent>_ep120000.pt. Restricting the argmax to episodes
    that actually have a checkpoint keeps the measurement and the weights in
    sync.

    The raw argmax of a 100-game eval curve is mostly sampling luck: in the
    current run PPO's best single eval is 0.960 against a 0.838 final. Smooth
    with a +/-2 rolling mean first so the pick reflects a real level rather
    than one lucky sample.

    Returns None if the log is missing or too short to smooth.
    """
    if not log_path.exists() or not available:
        return None
    try:
        text = log_path.read_text(errors="ignore")
    except OSError:
        return None
    pts = sorted(
        (int(e), float(w))
        for e, w in re.findall(r"Episode (\d+): win_rate=([\d.]+)", text)
    )
    if len(pts) < 5:
        return None
    eps = [e for e, _ in pts]
    ws = [w for _, w in pts]
    best_ep, best_score = None, float("-inf")
    for i, ep in enumerate(eps):
        if ep not in available:
            continue
        lo, hi = max(0, i - 2), min(len(ws), i + 3)
        score = sum(ws[lo:hi]) / (hi - lo)
        if score > best_score:
            best_ep, best_score = ep, score
    return best_ep


def _collect_distill_observations(
    teachers: list[BaseAgent],
    num_games: int,
    seed: int = 0,
    max_turns: int = 300,
) -> tuple[np.ndarray, np.ndarray]:
    """Play `num_games` games between random pairs of teachers and collect the
    (observation, action_mask) stream the student will be trained on.

    Returns (obs_array, mask_array) of shape (N, OBS_DIM) and (N, NUM_ACTIONS).
    """
    if not teachers:
        rng = np.random.default_rng(seed)
        n = max(64, num_games * 30)
        obs = rng.standard_normal((n, OBS_DIM)).astype(np.float32)
        masks = np.zeros((n, NUM_ACTIONS), dtype=np.float32)
        # Mark a small random subset of actions as legal so distill_step has
        # something masked-but-non-empty to train on.
        for i in range(n):
            k = rng.integers(2, 8)
            idx = rng.choice(NUM_ACTIONS, size=int(k), replace=False)
            masks[i, idx] = 1.0
        return obs, masks

    rng = np.random.default_rng(seed)
    obs_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    for g in range(num_games):
        i, j = rng.choice(len(teachers), size=2, replace=True)
        agent_a = teachers[i]
        agent_b = teachers[j]
        env = ExplodingKittensEnv(num_players=2, max_turns=max_turns, seed=int(seed + g))
        env.reset(seed=int(seed + g))
        agents = {
            env.possible_agents[0]: agent_a,
            env.possible_agents[1]: agent_b,
        }
        steps = 0
        while steps < 5000:
            agent_name = env.agent_selection
            if env.terminations.get(agent_name, False) or env.truncations.get(agent_name, False):
                if all(
                    env.terminations.get(a, False) or env.truncations.get(a, False)
                    for a in env.agents
                ):
                    break
                env.step(0)
                steps += 1
                continue
            obs_dict = env.observe(agent_name)
            if obs_dict is None:
                break
            obs = obs_dict["observation"].astype(np.float32)
            mask = obs_dict["action_mask"].astype(np.float32)
            obs_list.append(obs)
            mask_list.append(mask)
            action = agents[agent_name].select_action(obs, mask)
            env.step(action)
            steps += 1

    if not obs_list:
        return _collect_distill_observations([], 0, seed, max_turns)
    return np.stack(obs_list), np.stack(mask_list)


def _collect_student_observations(
    student: SuperAgent,
    teachers: list[BaseAgent],
    num_games: int,
    seed: int = 0,
    max_turns: int = 300,
) -> tuple[np.ndarray, np.ndarray]:
    """DAgger-style data: play the *student* vs random teachers and record the
    states it actually visits, so distillation supervises the student where
    its own play takes it (not just where teachers go)."""
    rng = np.random.default_rng(seed)
    obs_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    for g in range(num_games):
        opponent = teachers[int(rng.integers(len(teachers)))]
        env = ExplodingKittensEnv(num_players=2, max_turns=max_turns, seed=int(seed + g))
        env.reset(seed=int(seed + g))
        agents = {
            env.possible_agents[0]: student,
            env.possible_agents[1]: opponent,
        }
        steps = 0
        while steps < 5000:
            agent_name = env.agent_selection
            if env.terminations.get(agent_name, False) or env.truncations.get(agent_name, False):
                if all(
                    env.terminations.get(a, False) or env.truncations.get(a, False)
                    for a in env.agents
                ):
                    break
                env.step(0)
                steps += 1
                continue
            obs_dict = env.observe(agent_name)
            if obs_dict is None:
                break
            obs = obs_dict["observation"].astype(np.float32)
            mask = obs_dict["action_mask"].astype(np.float32)
            obs_list.append(obs)
            mask_list.append(mask)
            env.step(agents[agent_name].select_action(obs, mask))
            steps += 1
    if not obs_list:
        return _collect_distill_observations([], 0, seed, max_turns)
    return np.stack(obs_list), np.stack(mask_list)


def run_distillation_v2(
    super_agent: SuperAgent,
    teachers: list[BaseAgent],
    stage1_steps: int,
    stage2_steps: int,
    batch_size: int,
    distill_lr: float,
    distill_games: int,
    seed: int,
    logger: Optional[TrainingLogger] = None,
) -> None:
    """Expert-aligned exact-logit distillation (Phase C2).

    Stage 1: all five teachers per batch, expert i vs teacher i, on states
             from teacher-vs-teacher games.
    Stage 2: same loss on states from the *student's own play* (DAgger).
    The gate is bypassed throughout; it learns whom-to-trust in league RL.
    """
    if not teachers:
        print("  No teachers loaded; skipping distillation.")
        return

    distiller = PolicyDistillerV2(
        student_backbone=super_agent.backbone,
        student_policy=super_agent.moe_policy,
        teachers=teachers,
        lr=distill_lr,
        device=str(super_agent.device),
    )

    def _run_stage(name: str, obs_np: np.ndarray, mask_np: np.ndarray, steps: int, offset: int):
        n = len(obs_np)
        rng = np.random.default_rng(seed + offset)
        metrics = {}
        for step in range(steps):
            idx = rng.choice(n, size=min(batch_size, n), replace=False)
            obs_t = torch.from_numpy(obs_np[idx]).float()
            mask_t = torch.from_numpy(mask_np[idx]).float()
            metrics = distiller.distill_step(obs_t, mask_t)
            if logger and step % 10 == 0:
                logger.log_scalars(metrics, offset + step)
        print(f"  [{name}] final: kl_total={metrics['distill_v2/kl_total']:.4f}, "
              f"feat_mse={metrics['distill_v2/feat_mse']:.4f}")

    print(f"\n[Distill v2 Stage 1] expert-aligned, {stage1_steps} steps "
          f"on teacher-vs-teacher states")
    obs_np, mask_np = _collect_distill_observations(teachers, distill_games, seed=seed)
    print(f"  Collected {len(obs_np)} (obs, mask) pairs.")
    _run_stage("stage 1", obs_np, mask_np, stage1_steps, offset=0)

    if stage2_steps > 0:
        print(f"\n[Distill v2 Stage 2] DAgger: {stage2_steps} steps on "
              f"student-play states")
        obs2, mask2 = _collect_student_observations(
            super_agent, teachers, distill_games, seed=seed + 1,
        )
        print(f"  Collected {len(obs2)} (obs, mask) pairs from student play.")
        _run_stage("stage 2", obs2, mask2, stage2_steps, offset=stage1_steps)


def run_distillation(
    super_agent: SuperAgent,
    teachers: list[BaseAgent],
    stage1_steps: int,
    stage2_steps: int,
    batch_size: int,
    distill_lr: float,
    distill_games: int,
    seed: int,
    logger: Optional[TrainingLogger] = None,
) -> None:
    """Run Stage-1 (per teacher) and Stage-2 (mixed teachers) distillation.

    Parameters of super_agent.backbone and super_agent.moe_policy are updated
    in-place; the same parameters are then optimized by super_agent.optimizer
    during Stage 3 (RL).
    """
    if not teachers:
        print("  No teachers loaded; skipping distillation.")
        return

    print(f"\nCollecting distillation data ({distill_games} teacher-vs-teacher games)...")
    obs_np, mask_np = _collect_distill_observations(teachers, distill_games, seed=seed)
    print(f"  Collected {len(obs_np)} (obs, mask) pairs.")

    distiller = PolicyDistiller(
        student_backbone=super_agent.backbone,
        student_policy=super_agent.moe_policy,
        teachers=teachers,
        lr=distill_lr,
        device=str(super_agent.device),
    )

    n = len(obs_np)
    rng = np.random.default_rng(seed)

    def _sample_batch() -> tuple[torch.Tensor, torch.Tensor]:
        idx = rng.choice(n, size=min(batch_size, n), replace=False)
        return (
            torch.from_numpy(obs_np[idx]).float(),
            torch.from_numpy(mask_np[idx]).float(),
        )

    if stage1_steps > 0:
        print(f"\n[Distill Stage 1] {stage1_steps} steps per teacher")
        for t_idx, teacher in enumerate(teachers):
            for step in range(stage1_steps):
                obs_t, mask_t = _sample_batch()
                metrics = distiller.distill_step(obs_t, mask_t, teacher_idx=t_idx)
                if logger:
                    logger.log_scalars(
                        {
                            f"distill/stage1_{teacher.agent_id}_kl": metrics["distill/kl_loss"],
                            "distill/stage1_kl": metrics["distill/kl_loss"],
                        },
                        step + t_idx * stage1_steps,
                    )
            print(f"  teacher {t_idx} ({teacher.agent_id}): final KL = "
                  f"{metrics['distill/kl_loss']:.4f}")

    if stage2_steps > 0:
        print(f"\n[Distill Stage 2] {stage2_steps} steps over the teacher mix")
        for step in range(stage2_steps):
            obs_t, mask_t = _sample_batch()
            metrics = distiller.distill_step(obs_t, mask_t, teacher_idx=None)
            if logger:
                logger.log_scalars({"distill/stage2_kl": metrics["distill/kl_loss"]}, step)
        print(f"  final mixed-teacher KL = {metrics['distill/kl_loss']:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Phase 2: League Training (MoE Super-Agent)")
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument(
        "--snapshot-interval", type=int, default=200,
        help="Add a frozen snapshot of the super-agent every N games.",
    )
    parser.add_argument(
        "--ewc-lambda", type=float, default=1000.0,
        help="EWC penalty strength. 0 disables EWC.",
    )
    parser.add_argument(
        "--fisher-batch", type=int, default=1024,
        help="Trigger compute_fisher when the current opponent / current "
             "compartment reaches this many samples.",
    )
    parser.add_argument(
        "--use-replay", action="store_true",
        help="Feed Fisher from an ExperienceReplay (70%% recent / 30%% historical, "
             "reservoir-sampled). Default: per-opponent buffers.",
    )
    parser.add_argument(
        "--replay-capacity", type=int, default=10000,
        help="ExperienceReplay total capacity (only used with --use-replay).",
    )
    parser.add_argument(
        "--replay-ratio", type=float, default=0.3,
        help="Fraction of replay capacity reserved for the historical buffer.",
    )

    # Distillation knobs.
    parser.add_argument("--skip-distillation", action="store_true")
    parser.add_argument(
        "--init-ckpt", default=None,
        help="Initialize the super-agent's weights from this checkpoint "
             "(e.g. another run's super_agent_distilled.pt) and start the "
             "league from game 0 with a fresh optimizer. Combine with "
             "--skip-distillation to reuse a sibling run's distillation, so "
             "e.g. a PPO league and a GRPO league start from the identical "
             "distilled copy. Unlike --resume-ckpt, nothing else carries over.",
    )
    parser.add_argument("--distill-stage1-steps", type=int, default=100)
    parser.add_argument("--distill-stage2-steps", type=int, default=100)
    parser.add_argument("--distill-batch-size", type=int, default=64)
    parser.add_argument("--distill-lr", type=float, default=1e-4)
    parser.add_argument(
        "--distill-games", type=int, default=10,
        help="How many teacher-vs-teacher games to play to gather observations.",
    )

    # Phase-1 teacher checkpoints (passing none is OK; experts stay at random init).
    parser.add_argument("--ppo-ckpt", default=None)
    parser.add_argument("--grpo-ckpt", default=None)
    parser.add_argument("--dpo-ckpt", default=None)
    parser.add_argument("--sac-ckpt", default=None)
    parser.add_argument("--dream-ckpt", default=None)

    # ------------------------------------------------------------------
    # Ablation knobs. EVERY default below reproduces production exactly.
    # ------------------------------------------------------------------
    parser.add_argument(
        "--teacher-set", action="append", default=None, metavar="CLASS:NAME:PATH",
        help="Repeatable. Replace the default one-class-per-slot TEACHER_SPEC "
             "with an explicit list, e.g. six GRPO stages: "
             "--teacher-set grpo:g25k:.../grpo_ep25000.pt (x6). CLASS is one "
             "of ppo|grpo|dpo|sac|dream|rule_based. NAME must be unique "
             "across the set: it becomes the agent_id, and duplicates would "
             "collapse the per-teacher distillation metrics and silently "
             "overwrite league entries. Omit to keep production behaviour.",
    )
    parser.add_argument(
        "--league-algos", default=None,
        help="Comma-separated algorithms that contribute checkpoints to the "
             "league pool, e.g. 'grpo' or 'ppo,grpo,dream'. Empty string = no "
             "specialist opponents at all (recipe D). Omit to keep production "
             "behaviour (all five).",
    )
    parser.add_argument(
        "--league-grid", default=None,
        help="Comma-separated episode numbers used as league checkpoints per "
             "algorithm, e.g. '10000,40000,...'. Omit to keep the production "
             f"grid {LEAGUE_EXTRA_GRID} plus each specialist's best.",
    )
    parser.add_argument(
        "--no-rule-based-opponent", action="store_true",
        help="Drop the rule_based bot from the league pool. `random` is always "
             "kept: an empty candidate list makes select_opponent return the "
             "learner and self-match.",
    )
    parser.add_argument(
        "--min-fixed-fraction", type=float, default=0.0,
        help="Recipe A+. With this probability a block is matched against a "
             "NON-snapshot opponent, holding opponent diversity constant "
             "instead of letting it decay as snapshots accumulate. 0 = "
             "production behaviour (and leaves the RNG stream untouched).",
    )
    parser.add_argument(
        "--expect-pool-size", type=int, default=None,
        help="Hard-fail at startup unless the resolved league pool has "
             "exactly this many fixed (non-learner) opponents. A silent pool "
             "mismatch is invisible in the results.",
    )

    # SuperAgent hyperparameters.
    parser.add_argument(
        "--algo", choices=["ppo", "grpo"], default="ppo",
        help="Update rule. 'grpo' uses group-relative advantages (one group "
             "= one PFSP block) with a KL leash to a frozen reference policy; "
             "no value head involved. 'ppo' is the original behavior.",
    )
    parser.add_argument(
        "--group-size", type=int, default=32,
        help="GRPO group size (games per update). Should equal --block-size "
             "so one block = one group = one update.",
    )
    parser.add_argument(
        "--block-size", type=int, default=1,
        help="Blocked PFSP: games per matchmaking decision (1 = classic "
             "per-game re-roll).",
    )
    parser.add_argument(
        "--concurrent-blocks", type=int, default=8,
        help="Widened collection (vectorized mode): how many PFSP blocks run "
             "concurrently per burst. Learner forwards batch ACROSS blocks; "
             "GRPO still updates once per block, PPO once per burst.",
    )
    parser.add_argument(
        "--drift-ceiling", type=float, default=2.0,
        help="GRPO hard guard: reject an update whose measured per-update "
             "drift (vs the policy that collected the block) exceeds this, "
             "or is non-finite. Calibrate at full scale (observe run).",
    )
    parser.add_argument(
        "--kl-target", type=float, default=0.01,
        help="Target for the soft KL penalty to the frozen reference (GRPO) "
             "and for PPO's early-stop (3x) / snap-back (10x) thresholds. "
             "Calibrate at full scale alongside --drift-ceiling.",
    )
    parser.add_argument(
        "--rollout-capacity", type=int, default=32768,
        help="PPO rollout buffer capacity; must hold a full burst "
             "(concurrent-blocks x block-size x ~35 learner steps).",
    )
    parser.add_argument(
        "--pfsp-window", type=int, default=50,
        help="PFSP win-rate window (recent results per opponent) for the "
             "x(1-x) weighting.",
    )
    parser.add_argument(
        "--vectorized", action="store_true",
        help="Phase C1: play each PFSP block as concurrent games with one "
             "batched learner forward per tick (needs --block-size > 1).",
    )
    parser.add_argument(
        "--d-model", type=int, default=256,
        help="Backbone width. At 512 the Phase-1 warm-start is shape-"
             "incompatible (skipped with a warning); use --distill-v2 for "
             "knowledge transfer instead.",
    )
    parser.add_argument(
        "--distill-v2", action="store_true",
        help="Phase C2: expert-aligned exact-logit distillation (1 expert "
             "per teacher, feature projections, DAgger stage 2) instead of "
             "the staged blended-KL v1.",
    )
    parser.add_argument(
        "--rule-based-expert", action="store_true",
        help="Add the rule-based heuristic bot as a 6th teacher/expert. Its "
             "expert head is trained from sampled action targets (no "
             "warm-start or feature projection: the bot has no network).",
    )
    parser.add_argument(
        "--resume-ckpt", default=None,
        help="Resume league training from a SuperAgent checkpoint: loads "
             "weights + optimizer, infers num_experts/d_model from the file, "
             "and skips warm-start and distillation. League state (Elo, "
             "matchups, snapshots) starts fresh; --games counts the NEW games "
             "to play in this run. The previous run's train.log / config / "
             "evals / TensorBoard events are copied into the new run dir and "
             "logging steps continue from the previous game count, so curves "
             "stay continuous.",
    )
    parser.add_argument(
        "--game-offset", type=int, default=None,
        help="Global game number this run starts at (for continuous "
             "TensorBoard curves / checkpoint numbering). Default: inferred "
             "from --resume-ckpt (filename or previous config), else 0.",
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--entropy-coeff", type=float, default=0.01)
    parser.add_argument("--lb-coeff", type=float, default=0.01)
    parser.add_argument("--max-turns", type=int, default=300)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--base-game-only", action="store_true",
        help="Official 2022 base-game ruleset (no expansion cards, no five-different combo)",
    )
    parser.add_argument(
        "--log-moves", action="store_true",
        help="Write every move of every league game to <run-dir>/game-moves/ "
             "(chunked text files, ~1000 games per file)",
    )
    parser.add_argument("--wandb-project", default=None,
                        help="W&B project to mirror scalars to (e.g. RL-Game); omit to disable")
    parser.add_argument("--wandb-run-name", default=None,
                        help="W&B run name (e.g. smoke-phase2 / train-run-phase2)")
    parser.add_argument("--wandb-dir", default=None,
                        help="Directory for W&B files (default: alongside the run output)")

    parser.add_argument(
        "--output-base", type=Path,
        default=Path("runs/phase2"),
        help="Base directory for run outputs. Each run creates "
             "<output-base>/training-<YYYYmmdd_HHMMSS>/ containing checkpoints/, "
             "runs/ (TensorBoard), train.log and config.json.",
    )
    parser.add_argument(
        "--checkpoint-dir", type=Path, default=None,
        help="Override the checkpoint directory (default: <run-dir>/checkpoints).",
    )
    parser.add_argument(
        "--checkpoint-interval", type=int, default=500,
        help="Save the super-agent every N games (0 disables periodic saves).",
    )
    parser.add_argument(
        "--experiment-name", default=None,
        help="TensorBoard run name. Defaults to phase2_replay or phase2_per_opp.",
    )
    parser.add_argument(
        "--log-dir", default=None,
        help="Override the TensorBoard directory (default: <run-dir>/runs).",
    )

    args = parser.parse_args()

    from src.environment.exploding_kittens_env import set_default_base_game_only
    set_default_base_game_only(args.base_game_only)

    experiment_name = args.experiment_name or (
        "phase2_replay" if args.use_replay else "phase2_per_opp"
    )

    # ---- Run directory: <output-base>/training-<timestamp>/ (never overwrites) ----
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_base / f"training-{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.checkpoint_dir is None:
        args.checkpoint_dir = run_dir / "checkpoints"
    if args.log_dir is None:
        args.log_dir = str(run_dir / "runs")

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Mirror stdout/stderr into <run-dir>/train.log so the run is fully
    # self-contained even when launched without `| tee`.
    log_file = open(run_dir / "train.log", "a", buffering=1)

    class _Tee:
        def __init__(self, *streams):
            self._streams = streams

        def write(self, data):
            for s in self._streams:
                s.write(data)

        def flush(self):
            for s in self._streams:
                s.flush()

    sys.stdout = _Tee(sys.stdout, log_file)
    sys.stderr = _Tee(sys.stderr, log_file)

    # ---- Resume continuity: game offset + carry-over of prior artifacts ----
    game_offset = args.game_offset or 0
    prev_run_dir: Optional[Path] = None
    if args.resume_ckpt:
        resume_path = Path(args.resume_ckpt)
        prev_run_dir = resume_path.parent.parent  # <prev-run>/checkpoints/x.pt
        if args.game_offset is None:
            game_offset = _infer_game_offset(resume_path, prev_run_dir)
        _carry_over_previous_run(
            prev_run_dir, run_dir, Path(args.log_dir) / experiment_name,
        )
        print(f"Resume continuity: game numbering starts at {game_offset} "
              f"(prev run: {prev_run_dir})")

    logger = TrainingLogger(
        args.log_dir,
        experiment_name,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        wandb_dir=args.wandb_dir,
        wandb_config={k: str(v) for k, v in sorted(vars(args).items())},
        wandb_tags=[experiment_name, "phase2",
                    "base-game" if args.base_game_only else "expansions"],
    )
    logger.log_text("config", str(vars(args)))

    # Make every run self-describing: dump the full config into the run dir
    # and print it into the text log.
    config = {k: str(v) for k, v in sorted(vars(args).items())}
    config["experiment_name_resolved"] = experiment_name
    config["run_dir"] = str(run_dir)
    config["game_offset"] = str(game_offset)
    if prev_run_dir is not None:
        config["resumed_from"] = str(args.resume_ckpt)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    print("=" * 70)
    print(f"Phase 2 training | algo={args.algo} | "
          f"mode={'replay' if args.use_replay else 'per-opponent'}")
    print(f"  games={args.games}, ewc_lambda={args.ewc_lambda}, "
          f"snapshot_interval={args.snapshot_interval}, "
          f"block_size={args.block_size}, group_size={args.group_size}")
    print(f"  fisher_batch={args.fisher_batch}, distillation="
          f"{'OFF' if args.skip_distillation else 'ON'}")
    print(f"  experiment={experiment_name}")
    print(f"  run_dir={run_dir}")
    print(f"  checkpoint_dir={args.checkpoint_dir}")
    print(f"  tensorboard={Path(args.log_dir) / experiment_name}")
    print(f"  train_log={run_dir / 'train.log'}")
    print("-" * 70)
    print("Full config:")
    for k, v in config.items():
        print(f"  {k} = {v}")
    print("=" * 70)

    # ---- Step 1: load Phase-1 teachers ----
    print("\nLoading Phase-1 teachers...")
    # --skip-distillation does NOT skip the expert warm-start:
    # initialize_from_experts sits in the `else` of the resume/init chain, so
    # with no --init-ckpt the experts are warm-started from teacher policy
    # heads whenever the shapes happen to match (they do at --d-model 256).
    # Requiring --init-ckpt makes the intent explicit instead of depending on
    # a shape coincidence.
    if args.skip_distillation and not (args.init_ckpt or args.resume_ckpt):
        raise SystemExit(
            "--skip-distillation requires --init-ckpt (or --resume-ckpt).\n"
            "Without it the experts are still warm-started from the Phase-1 "
            "teachers at train_phase2.py:initialize_from_experts, so the run "
            "would NOT be a random-init control. Mint a random-init "
            "checkpoint and pass it with --init-ckpt."
        )

    teacher_ckpts = {
        "ppo": args.ppo_ckpt,
        "grpo": args.grpo_ckpt,
        "dpo": args.dpo_ckpt,
        "sac": args.sac_ckpt,
        "dream": args.dream_ckpt,
    }
    _PHASE1_CKPTS.update({k: v for k, v in teacher_ckpts.items() if v})

    # An explicit --teacher-set replaces the one-class-per-slot default.
    custom_teachers = _parse_teacher_set(args.teacher_set) if args.teacher_set else None
    teacher_spec = ([(n, c) for n, c, _ in custom_teachers]
                    if custom_teachers else TEACHER_SPEC)
    if custom_teachers:
        teacher_ckpts = {n: pth for n, _, pth in custom_teachers}
        print(f"  --teacher-set: {len(custom_teachers)} teachers -> "
              + ", ".join(n for n, _, _ in custom_teachers))

    teachers: list[BaseAgent] = []
    for name, agent_cls in teacher_spec:
        teacher = _load_teacher(name, agent_cls, teacher_ckpts.get(name), args.device)
        teachers.append(teacher)

    if args.rule_based_expert:
        # 6th teacher/expert: the scripted heuristic bot (strongest agent in
        # the Phase-A diagnostics). No network -> no warm-start (shape guard
        # skips it) and no feature-projection term in distillation v2; its
        # expert head learns purely from sampled action targets + league RL.
        teachers.append(RuleBasedAgent(
            NUM_ACTIONS, OBS_DIM, agent_id="rule_based_teacher", seed=7,
        ))
        print(f"  Added rule_based heuristic as teacher #{len(teachers)} "
              f"(expert slot {len(teachers) - 1})")

    # ---- Step 2: build the SuperAgent ----
    num_experts = len(teachers)
    d_model = args.d_model
    if args.resume_ckpt:
        if not Path(args.resume_ckpt).exists():
            raise FileNotFoundError(f"--resume-ckpt not found: {args.resume_ckpt}")
        num_experts, d_model = _infer_super_agent_shape(args.resume_ckpt)
        print(f"\nResuming from {args.resume_ckpt}: "
              f"{num_experts} experts, d_model={d_model}")
    elif args.init_ckpt:
        if not Path(args.init_ckpt).exists():
            raise FileNotFoundError(f"--init-ckpt not found: {args.init_ckpt}")
        num_experts, d_model = _infer_super_agent_shape(args.init_ckpt)
        print(f"\nInitializing weights from {args.init_ckpt}: "
              f"{num_experts} experts, d_model={d_model}")

    super_agent = SuperAgent(
        num_actions=NUM_ACTIONS,
        obs_dim=OBS_DIM,
        agent_id="super_agent",
        num_experts=num_experts,
        lr=args.lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps,
        entropy_coeff=args.entropy_coeff,
        lb_coeff=args.lb_coeff,
        ppo_epochs=args.ppo_epochs,
        batch_size=args.batch_size,
        device=args.device,
        algo=args.algo,
        group_size=args.group_size,
        d_model=d_model,
        kl_target=args.kl_target,
        drift_ceiling=args.drift_ceiling,
        rollout_capacity=args.rollout_capacity,
        ppo_burst_mode=(args.algo == "ppo" and args.vectorized),
    )

    if args.resume_ckpt:
        # Resume: trained weights + optimizer replace warm-start AND
        # distillation (both already baked into the checkpoint).
        super_agent.load(args.resume_ckpt)
        print(f"SuperAgent restored: "
              f"{sum(p.numel() for p in super_agent._all_params()):,} params. "
              f"Skipping warm-start and distillation.")
    elif args.init_ckpt:
        # Weights only: fresh optimizer, fresh game counter, fresh league.
        # This is how a sibling run (e.g. PPO league) starts from the same
        # distilled copy a GRPO run produced, for a controlled comparison.
        super_agent.load(args.init_ckpt)
        super_agent.optimizer = torch.optim.Adam(
            super_agent._all_params(), lr=args.lr,
        )
        print(f"SuperAgent initialized from checkpoint "
              f"({sum(p.numel() for p in super_agent._all_params()):,} params); "
              f"optimizer reset, league starts at game 0.")
    else:
        super_agent.initialize_from_experts(teachers)
        print(f"\nSuperAgent built: {sum(p.numel() for p in super_agent._all_params()):,} params, "
              f"{len(teachers)} experts, warm-started where ckpts existed and shapes matched.")

    # ---- Step 3: distillation ----
    if args.resume_ckpt:
        pass  # already distilled + RL-trained; message printed above
    elif args.skip_distillation:
        print("\nSkipping distillation (--skip-distillation).")
    elif args.distill_v2:
        run_distillation_v2(
            super_agent,
            teachers=teachers,
            stage1_steps=args.distill_stage1_steps,
            stage2_steps=args.distill_stage2_steps,
            batch_size=args.distill_batch_size,
            distill_lr=args.distill_lr,
            distill_games=args.distill_games,
            seed=args.seed,
            logger=logger,
        )
    else:
        run_distillation(
            super_agent,
            teachers=teachers,
            stage1_steps=args.distill_stage1_steps,
            stage2_steps=args.distill_stage2_steps,
            batch_size=args.distill_batch_size,
            distill_lr=args.distill_lr,
            distill_games=args.distill_games,
            seed=args.seed,
            logger=logger,
        )

    # Save the pure post-distillation copy (before any league RL touches it):
    # it is the "how good is imitation alone" baseline for evals/tournaments,
    # and a restart point if the league stage ever needs to be re-run.
    if not args.resume_ckpt and not args.skip_distillation:
        distilled_path = args.checkpoint_dir / "super_agent_distilled.pt"
        super_agent.save(distilled_path)
        print(f"Saved post-distillation checkpoint to {distilled_path}")

    # ---- Step 4: league setup ----
    league = League(
        num_players=2,
        max_turns=args.max_turns,
        snapshot_interval=args.snapshot_interval,
        seed=args.seed,
        block_size=args.block_size,
        pfsp_window=args.pfsp_window,
        min_fixed_fraction=args.min_fixed_fraction,
    )

    # Which algorithms contribute league opponents. Default = all five, i.e.
    # production. An explicit empty string means none (recipe D).
    if args.league_algos is None:
        pool_algos = [n for n, _ in TEACHER_SPEC]
    else:
        pool_algos = [a.strip() for a in args.league_algos.split(",") if a.strip()]
    pool_grid = (LEAGUE_EXTRA_GRID if args.league_grid is None
                 else tuple(int(x) for x in args.league_grid.split(",") if x.strip()))

    # `random` is ALWAYS present: with an empty candidate list select_opponent
    # returns the learner itself and self-matches, double-counting Elo and
    # games_played. It is also what keeps recipe D from cold-starting, since
    # the reward is a sparse terminal +/-1 and snapshots of a random network
    # give no gradient.
    league.add_agent(RandomAgent(NUM_ACTIONS, OBS_DIM, seed=0), "random", frozen=True)
    if not args.no_rule_based_opponent:
        league.add_agent(RuleBasedAgent(NUM_ACTIONS, OBS_DIM, seed=1), "rule_based",
                         frozen=True)

    # The teacher finals themselves, for algorithms that are in the pool.
    for name, _ in teacher_spec:
        if name not in pool_algos and args.league_algos is not None:
            continue
        # Skip teachers that didn't get a real checkpoint (otherwise the league
        # is full of identical untrained networks and PFSP is meaningless).
        if teacher_ckpts.get(name) and Path(teacher_ckpts[name]).exists():
            league.add_agent(
                next(t for t in teachers if t.agent_id == name),
                name,
                frozen=True,
            )

    # Extra league opponents: the checkpoint grid + each specialist's best.
    # LEAGUE POOL ONLY - `teachers` is not touched, so the MoE expert mapping
    # and the whole distillation stage are unaffected. Every lookup is
    # guarded; a missing file or log just means that opponent is skipped.
    extra_added: list[str] = []
    for name in pool_algos:
        agent_cls = _TEACHER_CLASSES.get(name)
        if agent_cls is None:
            continue
        # Find this algorithm's Phase-1 checkpoint directory. With a custom
        # --teacher-set the ckpt paths are keyed by NAME, not by algorithm, so
        # fall back to any supplied Phase-1 path that matches the algorithm.
        ck = teacher_ckpts.get(name) or _PHASE1_CKPTS.get(name)
        if not (ck and Path(ck).exists()):
            continue
        ckpt_dir = Path(ck).parent
        available = _checkpoint_episodes(ckpt_dir, name)
        wanted = {ep for ep in pool_grid if ep in available}
        if args.league_grid is None:
            best_ep = _best_checkpoint_episode(
                ckpt_dir.parent / "logs" / f"{name}_training.log", available)
            if best_ep is not None:
                wanted.add(best_ep)
        else:
            best_ep = None
        # Never duplicate the final teacher if it is already in the pool.
        m = re.fullmatch(rf"{re.escape(name)}_ep(\d+)\.pt", Path(ck).name)
        if m and name in {n for n, _ in teacher_spec}:
            wanted.discard(int(m.group(1)))
        for ep in sorted(wanted):
            aid = f"{name}_ep{ep}"
            if aid in league.agents:
                continue
            extra = _load_teacher(
                aid, agent_cls, str(ckpt_dir / f"{name}_ep{ep}.pt"), args.device
            )
            if extra is None:
                continue
            league.add_agent(extra, aid, frozen=True)
            extra_added.append(aid + (" [best]" if ep == best_ep else ""))
    if extra_added:
        print(f"  Added {len(extra_added)} extra league opponents "
              f"(grid {pool_grid}"
              f"{' + best' if args.league_grid is None else ''}): "
              f"{', '.join(extra_added)}")

    league.add_agent(super_agent, "super_agent", frozen=False)
    # Continue snapshot NAMES from the global game count so resumed runs
    # produce super_agent_snapshot_55000 etc. instead of restarting at 0.
    league._step_count = game_offset

    # ---- Pool integrity -------------------------------------------------
    # Print the resolved pool and, if asked, hard-fail on a mismatch. A silent
    # pool difference between ablation arms is invisible in the results.
    fixed_ids = [a for a in league.agents if a != "super_agent"]
    print(f"\nLeague initialized with {len(league.agents)} agents "
          f"({len(fixed_ids)} fixed + learner):")
    print(f"  pool algos : {pool_algos or '(none)'}")
    print(f"  pool grid  : {list(pool_grid)}")
    print(f"  rule_based : {'no' if args.no_rule_based_opponent else 'yes'}")
    print(f"  min_fixed_fraction: {args.min_fixed_fraction}")
    print(f"  members    : {fixed_ids}")
    if args.expect_pool_size is not None and len(fixed_ids) != args.expect_pool_size:
        raise SystemExit(
            f"POOL MISMATCH: resolved {len(fixed_ids)} fixed opponents, "
            f"--expect-pool-size said {args.expect_pool_size}. Refusing to "
            f"start: an unintended pool makes this arm incomparable.\n"
            f"  members: {fixed_ids}"
        )

    # ---- Step 5: continual learning machinery ----
    ewc = EWC(super_agent.policy_module, ewc_lambda=args.ewc_lambda)

    replay: Optional[ExperienceReplay] = None
    opponent_buffers: Optional[dict[str, list[dict]]] = None
    if args.use_replay:
        replay = ExperienceReplay(
            capacity=args.replay_capacity, replay_ratio=args.replay_ratio,
        )
    else:
        opponent_buffers = defaultdict(list)

    # ---- Step 6: training loop ----

    total_games_abs = game_offset + args.games

    move_logger = None
    if args.log_moves:
        from src.utils.move_logger import MoveLogger
        move_logger = MoveLogger(
            run_dir / "game-moves", prefix=f"phase_2-super_agent-{args.algo}",
        )
        print(f"Move logging: {run_dir / 'game-moves'} (chunked, 1000 games/file)")
    outcome_counts = {"wins": 0, "losses": 0, "draws": 0}

    def process_game(game: int, opponent_id: str, trajectory: list[dict],
                     rewards: dict | None = None) -> None:
        """Per-game bookkeeping shared by the sequential and vectorized paths:
        agent update, Fisher feeding, snapshots, logging, checkpoints.
        `game` is 0-based within this run; `abs_game` is the global game
        number (offset by any resumed training) so TensorBoard curves and
        checkpoint numbering stay continuous across resumes."""
        abs_game = game + game_offset
        logger.set_step(abs_game)

        # Outcome bookkeeping + optional move-level logging. Draws should be
        # ~impossible in the fixed base game; the counter makes that visible.
        winner_idx = None
        if rewards is not None:
            r0 = rewards.get("player_0", 0.0)
            r1 = rewards.get("player_1", 0.0)
            if r0 > r1:
                winner_idx = 0
                outcome_counts["wins"] += 1
            elif r1 > r0:
                winner_idx = 1
                outcome_counts["losses"] += 1
            else:
                outcome_counts["draws"] += 1
            # Log immediately on any draw (the alarm case), otherwise only
            # every 1000 games - per-game logging would be 1M wandb rows per
            # branch for a metric that should stay at 0.
            if winner_idx is None or (abs_game + 1) % 1000 == 0:
                logger.log_scalars({
                    "league/draws_total": float(outcome_counts["draws"]),
                }, abs_game)
        if move_logger is not None:
            move_logger.log_game(
                abs_game,
                {0: "super_agent", 1: opponent_id},
                trajectory,
                winner_idx,
                seed=args.seed + game,
            )

        train_metrics = super_agent.update(
            episode_data={"trajectory": trajectory},
            extra_loss_fn=ewc.penalty if args.ewc_lambda > 0 else None,
        )
        if train_metrics:
            logger.log_scalars(train_metrics, abs_game)

        # Feed Fisher (single-opponent or replay-mixture).
        learner_steps = [s for s in trajectory if s["player_idx"] == 0]

        fisher_triggered = False
        if args.ewc_lambda > 0 and learner_steps:
            if args.use_replay:
                replay.add_current(learner_steps)
                if len(replay._current) >= args.fisher_batch:
                    sampled = replay.sample(args.fisher_batch)
                    ewc.compute_fisher(
                        _trajectory_to_fisher_batch(sampled),
                        device=super_agent.device,
                    )
                    replay.archive_current()
                    fisher_triggered = True
                    print(f"  game {abs_game + 1}: Fisher computed from replay "
                          f"({len(sampled)} samples; hist={len(replay._historical)})")
            else:
                opponent_buffers[opponent_id].extend(learner_steps)
                if len(opponent_buffers[opponent_id]) >= args.fisher_batch:
                    ewc.compute_fisher(
                        _trajectory_to_fisher_batch(opponent_buffers[opponent_id]),
                        device=super_agent.device,
                    )
                    opponent_buffers[opponent_id] = []
                    fisher_triggered = True
                    print(f"  game {abs_game + 1}: Fisher computed from per-opponent "
                          f"buffer vs {opponent_id}")

        if fisher_triggered:
            logger.log_scalars({"ewc/task_count": float(ewc._task_count)}, abs_game)

        # Snapshots (interval measured in games; robust to block strides).
        if (abs_game + 1) % args.snapshot_interval == 0:
            snap_id = league.add_snapshot(super_agent, "super_agent")
            print(f"  game {abs_game + 1}: snapshot {snap_id} added to league pool")
            logger.log_scalars({"league/num_agents": float(len(league.agents))}, abs_game)

        # Zombie detector: a NaN'd network silently plays random (its
        # select_action falls back to uniform legal moves). Never burn days
        # training a corpse - fail loudly so the wrapper reports it.
        if (abs_game + 1) % 1000 == 0:
            if not all(torch.isfinite(p).all() for p in super_agent._all_params()):
                print(f"\nFATAL: non-finite weights detected at game "
                      f"{abs_game + 1}. Guards should have prevented this; "
                      f"aborting instead of training a zombie.", flush=True)
                sys.exit(1)

        # Periodic logging
        if (abs_game + 1) % 100 == 0:
            elo_super = league.elo.get_rating("super_agent")
            print(f"\n[game {abs_game + 1}/{total_games_abs}] super_agent Elo: {elo_super:.0f}")
            for name, rating in league.get_rankings():
                print(f"    {name:<32s} {rating:.0f}")
            logger.log_scalars({"league/elo_super": elo_super}, abs_game)
            # Realised share of block decisions made against a NON-snapshot.
            # Verifies --min-fixed-fraction rather than assuming the knob was
            # obeyed, and records the decay for runs that do not set it.
            logger.log_scalars({
                "league/fixed_opponent_fraction": league.fixed_opponent_fraction,
            }, abs_game)
            elapsed_h = (time.time() - _train_t0) / 3600.0
            if elapsed_h > 0:
                logger.log_scalars({
                    "league/games_per_hour":
                        (abs_game + 1 - game_offset) / elapsed_h,
                }, abs_game)
            for name, rating in league.elo.ratings.items():
                logger.log_scalars({f"elo/{name}": rating}, abs_game)

        # Periodic checkpoint (numbered by GLOBAL game count for continuity).
        if (
            args.checkpoint_interval > 0
            and (abs_game + 1) % args.checkpoint_interval == 0
        ):
            mid_path = args.checkpoint_dir / f"super_agent_{args.algo}_g{abs_game + 1}.pt"
            super_agent.save(mid_path)
            print(f"  game {abs_game + 1}: saved {mid_path}")

    mode = (
        f"widened: {args.concurrent_blocks} concurrent blocks x "
        f"{args.block_size} games" if args.vectorized else "sequential"
    )
    print(f"\nStarting Phase-2 league training: {args.games} games ({mode})\n")
    _train_t0 = time.time()

    if args.vectorized:
        # Widened collection: M concurrent blocks per burst, one PFSP opponent
        # each; learner forwards batch ACROSS blocks with play-time
        # old_log_prob/value stamps. GRPO consumes the burst block-by-block
        # (one group = one block = one update; the stamped ratios correct the
        # <= M-1 updates of cross-block staleness). PPO stores the whole burst
        # and does ONE classical rollout update after it.
        games_done = 0
        while games_done < args.games:
            remaining = args.games - games_done
            if remaining < args.block_size:
                m, n = 1, remaining
            else:
                n = args.block_size
                m = max(1, min(args.concurrent_blocks, remaining // n))
            opponent_ids = league.select_block_opponents("super_agent", m)
            blocks = league.play_blocks(
                "super_agent", opponent_ids, n_games=n,
                seed=args.seed + games_done,
            )
            for opponent_id, results in zip(opponent_ids, blocks):
                for rewards, trajectory in results:
                    process_game(games_done, opponent_id, trajectory, rewards)
                    games_done += 1
            if super_agent.ppo_burst_mode:
                burst_metrics = super_agent.ppo_update_burst(
                    extra_loss_fn=ewc.penalty if args.ewc_lambda > 0 else None,
                )
                if burst_metrics:
                    logger.log_scalars(
                        burst_metrics, games_done + game_offset - 1)
    else:
        for game in range(args.games):
            opponent_id = league.select_opponent("super_agent")
            rewards, trajectory = league.play_match(
                "super_agent",
                opponent_id,
                seed=args.seed + game,
                collect_trajectory=True,
            )
            process_game(game, opponent_id, trajectory, rewards)

    # ---- Final wrap-up ----
    if move_logger is not None:
        move_logger.close()
    print(f"Outcomes: {outcome_counts['wins']} wins, "
          f"{outcome_counts['losses']} losses, {outcome_counts['draws']} draws")
    print("\n" + "=" * 70)
    print("Phase 2 done. Final Elo rankings:")
    for name, rating in league.get_rankings():
        print(f"  {name:<32s} {rating:.0f}")
    print("=" * 70)

    final_path = args.checkpoint_dir / f"super_agent_{args.algo}_final.pt"
    super_agent.save(final_path)
    print(f"\nSaved super-agent weights to {final_path}")
    logger.close()


if __name__ == "__main__":
    main()
