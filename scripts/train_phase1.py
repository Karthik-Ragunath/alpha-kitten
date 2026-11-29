"""Phase 1 training script for individual RL agents."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.agents.ppo_agent import PPOAgent
from src.agents.grpo_agent import GRPOAgent
from src.agents.dpo_agent import DPOAgent
from src.agents.sac_agent import SACAgent
from src.agents.dream_agent import DREAMAgent
from src.environment.action_space import NUM_ACTIONS
from src.environment.observation import OBS_DIM
from src.training.trainer import Trainer


AGENT_CLASSES = {
    "ppo": PPOAgent,
    "grpo": GRPOAgent,
    "dpo": DPOAgent,
    "sac": SACAgent,
    "dream": DREAMAgent,
}

# Keys in YAML configs that are metadata, not constructor parameters
_CONFIG_META_KEYS = {"type", "observation_dim", "num_actions"}

# Config key name  →  constructor parameter name  (where they differ)
_CONFIG_KEY_REMAP = {
    "learning_rate": "lr",
    "hidden_dim": "d_model",
}


def _build_agent_kwargs(agent_config: dict) -> dict:
    """Convert YAML agent config section into constructor kwargs.

    - Strips metadata keys (type, observation_dim, num_actions)
    - Remaps learning_rate → lr, hidden_dim → d_model
    - Passes everything else straight through (gamma, tau, beta, …)
    """
    kwargs = {}
    for key, value in agent_config.items():
        if key in _CONFIG_META_KEYS:
            continue
        param_name = _CONFIG_KEY_REMAP.get(key, key)
        kwargs[param_name] = value
    return kwargs


def main():
    parser = argparse.ArgumentParser(description="Train Phase 1 RL agents")
    parser.add_argument("--agent", default="ppo", choices=list(AGENT_CLASSES.keys()))
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=None)
    args = parser.parse_args()

    # Load config
    config_path = args.config or f"configs/{args.agent}.yaml"
    config = Trainer.load_config(config_path)

    if args.episodes:
        config["training"]["total_episodes"] = args.episodes

    # Ruleset: official 2022 base game (no expansion cards) when set in config.
    from src.environment.exploding_kittens_env import set_default_base_game_only
    set_default_base_game_only(bool(config.get("environment", {}).get("base_game_only", False)))

    # Create agent — common args + agent-specific kwargs from config
    agent_config = config.get("agent", {})
    AgentClass = AGENT_CLASSES[args.agent]
    agent_kwargs = _build_agent_kwargs(agent_config)

    agent = AgentClass(
        num_actions=NUM_ACTIONS,
        obs_dim=OBS_DIM,
        agent_id=args.agent,
        **agent_kwargs,
    )

    # Train
    trainer = Trainer(agent, config, experiment_name=args.agent)
    metrics = trainer.train()
    print(f"Training complete. Final metrics: {metrics}")


if __name__ == "__main__":
    main()
