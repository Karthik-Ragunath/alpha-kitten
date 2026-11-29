"""Inference script: run AI vs AI games with detailed visualization.

Usage:
    # Watch two agents play with full game narration
    python scripts/inference.py --agent1 ppo --agent2 rule_based --games 5

    # Load trained checkpoints
    python scripts/inference.py --agent1 ppo --ckpt1 checkpoints/ppo_ep5000.pt \
                                --agent2 grpo --ckpt2 checkpoints/grpo_ep5000.pt

    # Quick benchmark (no narration)
    python scripts/inference.py --agent1 sac --agent2 random --games 100 --quiet

    # Super-agent vs all
    python scripts/inference.py --agent1 super_agent --ckpt1 checkpoints/super.pt \
                                --agent2 dream --games 50
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from collections import Counter

import numpy as np

from src.agents.base_agent import BaseAgent
from src.agents.random_agent import RandomAgent
from src.agents.rule_based_agent import RuleBasedAgent
from src.agents.ppo_agent import PPOAgent
from src.agents.grpo_agent import GRPOAgent
from src.agents.dpo_agent import DPOAgent
from src.agents.sac_agent import SACAgent
from src.agents.dream_agent import DREAMAgent
from src.phase2.super_agent import SuperAgent
from src.environment.action_space import (
    ActionEncoder, NUM_ACTIONS, DRAW_IDX, DRAW_BOTTOM_IDX,
    SINGLE_ACTION_START, SINGLE_ACTION_CARDS, TARGETED_ATTACK_START,
    FAVOR_START, CAT_PAIR_START, NOPE_IDX, PASS_NOPE_IDX,
    DEFUSE_INSERT_START, FAVOR_GIVE_START,
)
from src.environment.observation import OBS_DIM
from src.environment.exploding_kittens_env import ExplodingKittensEnv
from src.environment.cards import CardType


AGENT_REGISTRY = {
    "random": RandomAgent,
    "rule_based": RuleBasedAgent,
    "ppo": PPOAgent,
    "grpo": GRPOAgent,
    "dpo": DPOAgent,
    "sac": SACAgent,
    "dream": DREAMAgent,
    "super_agent": SuperAgent,
}


def infer_super_agent_shape(checkpoint: str) -> tuple[int, int]:
    """Read (num_experts, d_model) from a SuperAgent checkpoint.

    Runs may differ in expert count (5 baseline, 6 with --rule-based-expert)
    and backbone width (--d-model); the checkpoint is the source of truth.
    """
    import torch

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    num_experts = sum(
        1 for k in ckpt["moe_policy"] if k.startswith("experts.") and k.endswith(".weight")
    )
    d_model = ckpt["backbone"]["segment_proj.weight"].shape[0]
    return num_experts, d_model


def create_agent(name: str, checkpoint: str | None = None) -> BaseAgent:
    """Instantiate an agent by name, optionally loading a checkpoint."""
    if name not in AGENT_REGISTRY:
        print(f"Unknown agent: {name}. Available: {list(AGENT_REGISTRY.keys())}")
        sys.exit(1)

    cls = AGENT_REGISTRY[name]
    if name in ("random", "rule_based"):
        agent = cls(NUM_ACTIONS, OBS_DIM, seed=42)
    elif name == "super_agent":
        num_experts, d_model = 5, 256
        if checkpoint and Path(checkpoint).exists():
            num_experts, d_model = infer_super_agent_shape(checkpoint)
            print(f"  super_agent checkpoint shape: {num_experts} experts, "
                  f"d_model={d_model}")
        agent = cls(NUM_ACTIONS, OBS_DIM, agent_id=name,
                    num_experts=num_experts, d_model=d_model)
    else:
        agent = cls(NUM_ACTIONS, OBS_DIM, agent_id=name)

    if checkpoint:
        path = Path(checkpoint)
        if not path.exists():
            print(f"Checkpoint not found: {checkpoint}")
            sys.exit(1)
        agent.load(path)
        print(f"  Loaded {name} from {checkpoint}")

    return agent


from src.utils.move_logger import action_to_readable  # single source of truth


def display_game_state(env: ExplodingKittensEnv, turn: int) -> None:
    """Display current game state."""
    state = env.state
    if state is None:
        return

    print(f"\n{'='*60}")
    print(f"  Turn {state.turn_number} | Phase: {state.phase.name}")
    print(f"  Deck: {state.deck.size} cards | Discard: {len(state.discard)} cards")
    print(f"{'='*60}")

    for i, agent_name in enumerate(env.possible_agents):
        p = state.players[i]
        if p.alive:
            hand_summary = Counter(c.name for c in p.hand)
            hand_str = ", ".join(f"{v}x{k}" for k, v in sorted(hand_summary.items()))
            marker = " <--" if i == state.current_player else ""
            print(f"  Player {i} ({agent_name}): {len(p.hand)} cards [{hand_str}]{marker}")
        else:
            print(f"  Player {i} ({agent_name}): ELIMINATED")


def run_game(
    env: ExplodingKittensEnv,
    agents: dict[str, BaseAgent],
    agent_names: dict[str, str],
    seed: int,
    verbose: bool = True,
) -> dict:
    """Run a single game with optional narration."""
    env.reset(seed=seed)

    if verbose:
        print(f"\n{'#'*60}")
        print(f"  GAME START (seed={seed})")
        print(f"  {' vs '.join(f'{agent_names[a]}' for a in env.possible_agents)}")
        print(f"{'#'*60}")

    steps = 0
    action_log = []

    while steps < 5000:
        agent_name = env.agent_selection

        if env.terminations.get(agent_name, False) or env.truncations.get(agent_name, False):
            all_done = all(
                env.terminations.get(a, False) or env.truncations.get(a, False)
                for a in env.agents
            )
            if all_done:
                break
            env.step(0)
            steps += 1
            continue

        obs_dict = env.observe(agent_name)
        if obs_dict is None:
            break

        obs = obs_dict["observation"]
        mask = obs_dict["action_mask"]

        agent = agents[agent_name]
        action = agent.select_action(obs, mask)

        if verbose:
            player_idx = env.agent_name_mapping[agent_name]
            readable = action_to_readable(action)
            label = agent_names[agent_name]
            print(f"  [{label}] {readable}")

        action_log.append({
            "agent": agent_name,
            "action": action,
            "action_name": action_to_readable(action),
        })

        env.step(action)
        steps += 1

        # Check for eliminations
        if verbose:
            for a in env.possible_agents:
                idx = env.agent_name_mapping[a]
                if env.terminations.get(a, False) and env.state and not env.state.players[idx].alive:
                    if any(log["agent"] == a and log.get("shown_elim") for log in action_log):
                        continue
                    print(f"  ** {agent_names[a]} has been ELIMINATED! **")

    # Determine winner
    winner_name = None
    winner_agent = None
    if env.state and env.state.winner is not None:
        winner_idx = env.state.winner
        winner_agent = env.possible_agents[winner_idx]
        winner_name = agent_names[winner_agent]

    if verbose:
        print(f"\n  GAME OVER in {steps} steps")
        if winner_name:
            print(f"  WINNER: {winner_name}")
        else:
            print(f"  DRAW (no winner)")
        print()

    return {
        "winner": winner_name,
        "winner_agent": winner_agent,
        "steps": steps,
        "action_log": action_log,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run AI vs AI Exploding Kittens games with visualization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/inference.py --agent1 ppo --agent2 random --games 10
  python scripts/inference.py --agent1 super_agent --ckpt1 ckpt.pt --agent2 rule_based
  python scripts/inference.py --agent1 dream --agent2 sac --games 50 --quiet
        """,
    )
    parser.add_argument("--agent1", default="ppo", choices=list(AGENT_REGISTRY.keys()),
                        help="First agent type")
    parser.add_argument("--agent2", default="random", choices=list(AGENT_REGISTRY.keys()),
                        help="Second agent type")
    parser.add_argument("--ckpt1", default=None, help="Checkpoint for agent1")
    parser.add_argument("--ckpt2", default=None, help="Checkpoint for agent2")
    parser.add_argument("--games", type=int, default=5, help="Number of games to play")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    parser.add_argument("--max-turns", type=int, default=300, help="Max turns per game")
    parser.add_argument("--quiet", action="store_true", help="Only show summary stats")
    parser.add_argument("--show-state", action="store_true",
                        help="Show full game state each turn (very verbose)")
    parser.add_argument("--base-game-only", action="store_true",
                        help="Official 2022 base-game ruleset")
    parser.add_argument("--move-log", default=None, metavar="FILE",
                        help="Also write every move of every game to this "
                             "text file (works with --quiet)")
    args = parser.parse_args()

    from src.environment.exploding_kittens_env import set_default_base_game_only
    set_default_base_game_only(args.base_game_only)

    print(f"\nLoading agents...")
    agent1 = create_agent(args.agent1, args.ckpt1)
    agent2 = create_agent(args.agent2, args.ckpt2)

    env = ExplodingKittensEnv(num_players=2, max_turns=args.max_turns)

    # Distinct labels even when both agents are the same type (e.g.
    # super_agent checkpoint A vs checkpoint B) so wins don't merge.
    name1 = args.agent1
    name2 = args.agent2 if args.agent2 != args.agent1 else f"{args.agent2}#2"

    wins = {name1: 0, name2: 0, "draw": 0}
    total_steps = []

    move_logger = None
    if args.move_log:
        from src.utils.move_logger import MoveLogger
        move_logger = MoveLogger(args.move_log, single_file=True)

    for game_idx in range(args.games):
        # Alternate positions each game
        if game_idx % 2 == 0:
            agents = {
                env.possible_agents[0]: agent1,
                env.possible_agents[1]: agent2,
            }
            agent_names = {
                env.possible_agents[0]: f"{name1} (P0)",
                env.possible_agents[1]: f"{name2} (P1)",
            }
            name_map = {env.possible_agents[0]: name1, env.possible_agents[1]: name2}
        else:
            agents = {
                env.possible_agents[0]: agent2,
                env.possible_agents[1]: agent1,
            }
            agent_names = {
                env.possible_agents[0]: f"{name2} (P0)",
                env.possible_agents[1]: f"{name1} (P1)",
            }
            name_map = {env.possible_agents[0]: name2, env.possible_agents[1]: name1}

        verbose = not args.quiet

        result = run_game(env, agents, agent_names, seed=args.seed + game_idx, verbose=verbose)
        total_steps.append(result["steps"])

        if move_logger is not None:
            moves = [
                {"player_idx": env.agent_name_mapping[e["agent"]],
                 "action": e["action"]}
                for e in result["action_log"]
            ]
            winner_idx = (env.agent_name_mapping[result["winner_agent"]]
                          if result["winner_agent"] else None)
            p0, p1 = env.possible_agents[0], env.possible_agents[1]
            move_logger.log_game(
                game_idx,
                {0: name_map[p0], 1: name_map[p1]},
                moves, winner_idx,
                seed=args.seed + game_idx, total_steps=result["steps"],
            )

        if result["winner_agent"]:
            winner_type = name_map[result["winner_agent"]]
            wins[winner_type] += 1
        else:
            wins["draw"] += 1

    if move_logger is not None:
        move_logger.close()

    # Summary
    print(f"\n{'='*60}")
    print(f"  RESULTS: {name1} vs {name2} ({args.games} games)")
    if args.ckpt1 or args.ckpt2:
        print(f"    {name1}: {args.ckpt1 or '(no ckpt)'}")
        print(f"    {name2}: {args.ckpt2 or '(no ckpt)'}")
    print(f"{'='*60}")
    print(f"  {name1}: {wins[name1]} wins ({wins[name1]/args.games*100:.1f}%)")
    print(f"  {name2}: {wins[name2]} wins ({wins[name2]/args.games*100:.1f}%)")
    print(f"  Draws: {wins['draw']}")
    print(f"  Avg game length: {np.mean(total_steps):.1f} steps")
    print()


if __name__ == "__main__":
    main()
