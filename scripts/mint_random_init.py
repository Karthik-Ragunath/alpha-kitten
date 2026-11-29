#!/usr/bin/env python3
"""Mint a randomly-initialised SuperAgent checkpoint for ablation recipe D.

Why this exists
---------------
Recipe D is the "was any of Phase 1 worth it?" control: random experts, no
teacher opponents. It runs as two league branches (GRPO and PPO), and for the
comparison between those branches to mean anything they must start from the
*same* weights -- exactly as every other recipe does, where the PPO branch
picks up the GRPO branch's `super_agent_distilled.pt`.

If each branch instead initialised randomly on its own they would begin from
different networks, and D's GRPO-vs-PPO result would differ in two things at
once instead of one.

This also sidesteps a trap: `--skip-distillation` does NOT skip the expert
warm-start. `initialize_from_experts` lives in the `else` of the
resume/init-ckpt chain in train_phase2.py, so with `--skip-distillation` and
no `--init-ckpt` the experts are still warm-started from Phase-1 teachers
whenever the shapes match (they do at the argparse default --d-model 256).
Passing `--init-ckpt <this file>` takes the `elif` branch, so the warm-start
never runs and validity does not depend on a shape coincidence.

Usage
-----
    PYTHONPATH=. python scripts/mint_random_init.py \
        --out <dir>/super_agent_random_init.pt [--num-experts 6] [--d-model 512]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.environment.action_space import NUM_ACTIONS  # noqa: E402
from src.environment.observation import OBS_DIM  # noqa: E402
from src.phase2.super_agent import SuperAgent  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--num-experts", type=int, default=6)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()

    if args.out.exists():
        print(f"{args.out} already exists; leaving it alone "
              f"(both D branches must share ONE init).")
        return

    torch.manual_seed(args.seed)
    agent = SuperAgent(
        num_actions=NUM_ACTIONS,
        obs_dim=OBS_DIM,
        num_experts=args.num_experts,
        d_model=args.d_model,
        device="cpu",
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    agent.save(args.out)

    n = sum(p.numel() for p in agent._all_params())
    print(f"Wrote {args.out}")
    print(f"  {args.num_experts} experts, d_model={args.d_model}, "
          f"{n:,} params, seed={args.seed}")
    print(f"  {args.out.stat().st_size / 1e6:.1f} MB")
    print("  Both of recipe D's branches must start from THIS file:")
    print("    --skip-distillation --init-ckpt", args.out)


if __name__ == "__main__":
    main()
