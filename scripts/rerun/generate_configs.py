#!/usr/bin/env python3
"""Generate Phase 1 training configs for a training campaign.

A campaign is a timestamped parent directory (e.g. train-run-20260922_093000/)
holding EVERYTHING for one full pipeline run:

    <campaign>/
      configs/                    the generated YAMLs (this script's output)
      phase1/
        checkpoints/  logs/  tensorboard/  wandb/
      phase2-grpo/                GRPO league branch (distills, saves the
        training-<ts>/...          shared super_agent_distilled.pt)
        wandb/
      phase2-ppo/                 PPO league branch (--init-ckpt from the
        training-<ts>/...          GRPO branch's distilled copy)
        wandb/
      evals/  tournament/

Usage:
    python3 generate_configs.py --campaign <campaign_dir> --kind train-run
    python3 generate_configs.py --campaign <campaign_dir> --kind smoke

Nothing writes into the repo or any path outside the campaign directory.
Ruleset: official 2022 base game (base_game_only: true).
"""
import argparse
import copy
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
AGENTS = ["ppo", "grpo", "dpo", "sac", "dream"]

BUDGETS = {
    "smoke": {
        "total_episodes": 1000,
        "eval_interval": 250,
        "eval_games": 50,
        "checkpoint_interval": 500,
    },
    # Scaled-up run on the fixed environment: 2.5x the original budget.
    "train-run": {
        "total_episodes": 250000,
        "eval_interval": 1000,
        "eval_games": 100,
        "checkpoint_interval": 10000,
    },
}


def make(agent: str, kind: str, campaign: Path) -> Path:
    base = yaml.safe_load((REPO / "configs" / f"{agent}.yaml").read_text())
    cfg = copy.deepcopy(base)

    phase1 = campaign / "phase1"
    env = cfg.setdefault("environment", {})
    env["base_game_only"] = True
    # Pin the ruleset here rather than inheriting whatever configs/<agent>.yaml
    # happens to say. The first campaign trained Phase 1 at 4 players while
    # Phase 2, the evals and the tournament all ran heads-up, so the
    # specialists were graded on a game they had never played.
    env["num_players"] = 2
    # Official chains are unbounded; the Nope supply (5) is the real limit.
    # The old value of 3 silently truncated legal chains.
    env["nope_max_depth"] = 64

    t = cfg.setdefault("training", {})
    t.update(BUDGETS[kind])
    t["log_dir"] = str(phase1 / "tensorboard") + "/"
    t["log_file_dir"] = str(phase1 / "logs") + "/"
    t["checkpoint_dir"] = str(phase1 / "checkpoints") + "/"
    t["log_moves"] = True
    t["wandb_project"] = "RL-Game"
    t["wandb_run_name"] = f"{'smoke' if kind == 'smoke' else 'train-run'}-phase1-{agent}"
    t["wandb_dir"] = str(phase1 / "wandb")

    out = campaign / "configs" / f"{kind}-{agent}.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign", type=Path, required=True,
                        help="Campaign parent directory (timestamped)")
    parser.add_argument("--kind", choices=["smoke", "train-run"], default="train-run")
    args = parser.parse_args()

    campaign = args.campaign.resolve()
    for sub in ["configs", "phase1/checkpoints", "phase1/logs",
                "phase1/tensorboard", "phase1/wandb",
                "phase2-grpo/wandb", "phase2-ppo/wandb",
                "evals", "tournament"]:
        (campaign / sub).mkdir(parents=True, exist_ok=True)

    for agent in AGENTS:
        path = make(agent, args.kind, campaign)
        print(f"  {path}")
    print(f"Campaign ready: {campaign}")


if __name__ == "__main__":
    main()
