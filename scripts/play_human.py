"""Interactive human vs AI Exploding Kittens game.

Play against any trained agent in your terminal!

Usage:
    # Play against a random agent (easy mode)
    python scripts/play_human.py --opponent random

    # Play against the rule-based agent
    python scripts/play_human.py --opponent rule_based

    # Play against a trained PPO agent
    python scripts/play_human.py --opponent ppo --checkpoint checkpoints/ppo_ep5000.pt

    # Play against the super-agent
    python scripts/play_human.py --opponent super_agent --checkpoint checkpoints/super.pt
"""
from __future__ import annotations

import argparse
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
    FAVOR_START, CAT_PAIR_START, CAT_TRIPLE_START, FIVE_DIFF_START,
    REQUESTED_CARD_START, REQUESTED_CARD_END,
    NOPE_IDX, PASS_NOPE_IDX, DEFUSE_INSERT_START, FAVOR_GIVE_START,
    MAX_PLAYERS,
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

# Card emoji/symbol for display
CARD_SYMBOLS = {
    CardType.EXPLODING_KITTEN: "[BOOM! EXPLODING KITTEN]",
    CardType.DEFUSE: "[DEFUSE]",
    CardType.ATTACK: "[ATTACK]",
    CardType.SKIP: "[SKIP]",
    CardType.FAVOR: "[FAVOR]",
    CardType.SHUFFLE: "[SHUFFLE]",
    CardType.SEE_THE_FUTURE: "[SEE THE FUTURE]",
    CardType.NOPE: "[NOPE]",
    CardType.TACO_CAT: "[TACO CAT]",
    CardType.RAINBOW_RALPHING_CAT: "[RAINBOW CAT]",
    CardType.BEARD_CAT: "[BEARD CAT]",
    CardType.CATTERMELON: "[CATTERMELON]",
    CardType.HAIRY_POTATO_CAT: "[HAIRY POTATO]",
    CardType.TARGETED_ATTACK: "[TARGETED ATTACK]",
    CardType.DRAW_FROM_BOTTOM: "[DRAW FROM BOTTOM]",
    CardType.FERAL_CAT: "[FERAL CAT]",
    CardType.SUPER_SKIP: "[SUPER SKIP]",
    CardType.SWAP_TOP_AND_BOTTOM: "[SWAP TOP/BOTTOM]",
    CardType.SHUFFLE: "[SHUFFLE]",
    CardType.ALTER_THE_FUTURE: "[ALTER FUTURE]",
    CardType.ALTER_THE_FUTURE_5: "[ALTER FUTURE x5]",
    CardType.SEE_THE_FUTURE_5: "[SEE FUTURE x5]",
    CardType.IMPLODING_KITTEN: "[IMPLODING KITTEN]",
    CardType.STREAKING_KITTEN: "[STREAKING KITTEN]",
    CardType.GARBAGE_COLLECTION: "[GARBAGE COLLECT]",
}


def card_name(card: CardType) -> str:
    return CARD_SYMBOLS.get(card, f"[{card.name}]")


def action_description(action_idx: int) -> str:
    """Convert action index to a human-friendly description."""
    if action_idx == DRAW_IDX:
        return "Draw a card from the top of the deck"
    if action_idx == DRAW_BOTTOM_IDX:
        return "Draw a card from the BOTTOM of the deck"
    if action_idx == NOPE_IDX:
        return "Play NOPE! (cancel the action)"
    if action_idx == PASS_NOPE_IDX:
        return "Pass (don't nope)"
    if SINGLE_ACTION_START <= action_idx < SINGLE_ACTION_START + len(SINGLE_ACTION_CARDS):
        card = SINGLE_ACTION_CARDS[action_idx - SINGLE_ACTION_START]
        descriptions = {
            CardType.ATTACK: "Play ATTACK (end turn, next player takes 2 turns)",
            CardType.SKIP: "Play SKIP (end turn without drawing)",
            CardType.SHUFFLE: "Play SHUFFLE (shuffle the deck)",
            CardType.SEE_THE_FUTURE: "Play SEE THE FUTURE (peek top 3 cards)",
            CardType.SEE_THE_FUTURE_5: "Play SEE THE FUTURE x5 (peek top 5)",
            CardType.ALTER_THE_FUTURE: "Play ALTER THE FUTURE (rearrange top 3)",
            CardType.ALTER_THE_FUTURE_5: "Play ALTER THE FUTURE x5 (rearrange top 5)",
            CardType.SWAP_TOP_AND_BOTTOM: "Play SWAP TOP AND BOTTOM",
            CardType.GARBAGE_COLLECTION: "Play GARBAGE COLLECTION (reshuffle discard into deck)",
            CardType.SUPER_SKIP: "Play SUPER SKIP (end turn even under attack)",
        }
        return descriptions.get(card, f"Play {card.name}")
    if TARGETED_ATTACK_START <= action_idx < TARGETED_ATTACK_START + MAX_PLAYERS:
        target = action_idx - TARGETED_ATTACK_START
        return f"Play TARGETED ATTACK on Player {target}"
    if FAVOR_START <= action_idx < FAVOR_START + MAX_PLAYERS:
        target = action_idx - FAVOR_START
        return f"Play FAVOR (force Player {target} to give you a card)"
    if CAT_PAIR_START <= action_idx < CAT_PAIR_START + 30:
        return "Play Cat PAIR (blind steal from opponent)"
    if CAT_TRIPLE_START <= action_idx < CAT_TRIPLE_START + 30:
        target = (action_idx - CAT_TRIPLE_START) % MAX_PLAYERS
        return f"Play Cat TRIPLE on Player {target} (then name a card)"
    if REQUESTED_CARD_START <= action_idx < REQUESTED_CARD_END:
        card = CardType(action_idx - REQUESTED_CARD_START)
        return f"Ask for their {card.name} (blind guess; nothing if they lack it)"
    if FIVE_DIFF_START <= action_idx < FIVE_DIFF_START + 24:
        card = CardType(action_idx - FIVE_DIFF_START)
        return f"Play 5 DIFFERENT cards (take {card.name} from discard)"
    if DEFUSE_INSERT_START <= action_idx < DEFUSE_INSERT_START + 30:
        pos = action_idx - DEFUSE_INSERT_START
        if pos == 0:
            return "Insert Exploding Kitten at TOP of deck (risky!)"
        return f"Insert Exploding Kitten at position {pos} in deck"
    if FAVOR_GIVE_START <= action_idx < FAVOR_GIVE_START + 24:
        card = CardType(action_idx - FAVOR_GIVE_START)
        return f"Give away your {card.name} (favor response)"
    return f"Action #{action_idx}"


class HumanAgent(BaseAgent):
    """Interactive human player that prompts for actions via terminal."""

    def __init__(self):
        super().__init__(NUM_ACTIONS, OBS_DIM, agent_id="human")

    def select_action(self, obs: np.ndarray, action_mask: np.ndarray, **kwargs) -> int:
        legal_actions = np.where(action_mask)[0]

        if len(legal_actions) == 0:
            return 0
        if len(legal_actions) == 1:
            print(f"\n  Only one legal action: {action_description(legal_actions[0])}")
            return int(legal_actions[0])

        print(f"\n  Your legal actions:")
        print(f"  {'-'*50}")
        for i, action_idx in enumerate(legal_actions):
            desc = action_description(action_idx)
            print(f"    [{i}] {desc}")
        print(f"  {'-'*50}")

        while True:
            try:
                choice = input(f"  Choose action [0-{len(legal_actions)-1}]: ").strip()
                idx = int(choice)
                if 0 <= idx < len(legal_actions):
                    return int(legal_actions[idx])
                print(f"  Invalid choice. Enter a number 0-{len(legal_actions)-1}")
            except ValueError:
                print(f"  Please enter a number.")
            except (EOFError, KeyboardInterrupt):
                print("\n  Game aborted.")
                sys.exit(0)


def display_hand(state, player_idx: int) -> None:
    """Display the player's hand in a readable format."""
    hand = state.players[player_idx].hand
    if not hand:
        print("  Your hand is empty!")
        return

    hand_counter = Counter(hand)
    print(f"\n  YOUR HAND ({len(hand)} cards):")
    print(f"  {'-'*40}")
    for card, count in sorted(hand_counter.items(), key=lambda x: x[0].value):
        print(f"    {count}x {card_name(card)}")
    print(f"  {'-'*40}")


def display_game_info(env: ExplodingKittensEnv, human_idx: int, ai_name: str) -> None:
    """Display game information visible to the human player."""
    state = env.state
    if state is None:
        return

    print(f"\n{'='*60}")
    print(f"  Turn {state.turn_number} | Phase: {state.phase.name}")
    print(f"  Deck: {state.deck.size} cards remaining")
    print(f"  Discard pile: {len(state.discard)} cards")
    if state.discard:
        last_3 = state.discard[-3:]
        discard_str = ", ".join(card_name(c) for c in reversed(last_3))
        print(f"  Last discarded: {discard_str}")
    print(f"{'='*60}")

    ai_idx = 1 - human_idx
    ai_player = state.players[ai_idx]
    if ai_player.alive:
        print(f"  Opponent ({ai_name}): {len(ai_player.hand)} cards in hand")
    else:
        print(f"  Opponent ({ai_name}): ELIMINATED")

    # Show known top cards if available
    if human_idx in state.known_top_cards and state.known_top_cards[human_idx]:
        known = state.known_top_cards[human_idx]
        known_str = ", ".join(card_name(c) for c in known)
        print(f"  You know top cards: {known_str}")

    display_hand(state, human_idx)


def main():
    parser = argparse.ArgumentParser(
        description="Play Exploding Kittens against an AI agent!",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/play_human.py --opponent random
  python scripts/play_human.py --opponent rule_based
  python scripts/play_human.py --opponent ppo --checkpoint checkpoints/ppo.pt
        """,
    )
    parser.add_argument("--opponent", default="rule_based", choices=list(AGENT_REGISTRY.keys()),
                        help="AI opponent type")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint for the AI agent")
    parser.add_argument("--seed", type=int, default=None, help="Game seed (random if not set)")
    parser.add_argument("--max-turns", type=int, default=500, help="Max turns before draw")
    parser.add_argument("--base-game-only", action="store_true",
                        help="Official 2022 base-game ruleset")
    args = parser.parse_args()

    from src.environment.exploding_kittens_env import set_default_base_game_only
    set_default_base_game_only(args.base_game_only)

    # Create AI opponent
    print(f"\n  Loading {args.opponent} agent...")
    cls = AGENT_REGISTRY[args.opponent]
    if args.opponent in ("random", "rule_based"):
        ai_agent = cls(NUM_ACTIONS, OBS_DIM, seed=42)
    elif args.opponent == "super_agent":
        ai_agent = cls(NUM_ACTIONS, OBS_DIM, agent_id=args.opponent, num_experts=5)
    else:
        ai_agent = cls(NUM_ACTIONS, OBS_DIM, agent_id=args.opponent)

    if args.checkpoint:
        path = Path(args.checkpoint)
        if not path.exists():
            print(f"  Checkpoint not found: {args.checkpoint}")
            sys.exit(1)
        ai_agent.load(path)
        print(f"  Loaded checkpoint from {args.checkpoint}")

    human = HumanAgent()

    seed = args.seed
    if seed is None:
        import time
        seed = int(time.time()) % 100000

    env = ExplodingKittensEnv(num_players=2, max_turns=args.max_turns)

    # Randomly assign positions
    import random as rng_module
    rng_module.seed(seed)
    human_is_p0 = rng_module.random() < 0.5

    if human_is_p0:
        human_idx = 0
        ai_idx = 1
        agents_map = {
            env.possible_agents[0]: human,
            env.possible_agents[1]: ai_agent,
        }
    else:
        human_idx = 1
        ai_idx = 0
        agents_map = {
            env.possible_agents[0]: ai_agent,
            env.possible_agents[1]: human,
        }

    print(f"\n{'#'*60}")
    print(f"  EXPLODING KITTENS - Human vs {args.opponent.upper()}")
    print(f"  You are Player {human_idx}")
    print(f"  Seed: {seed}")
    print(f"{'#'*60}")

    env.reset(seed=seed)

    steps = 0
    while steps < 10000:
        agent_name = env.agent_selection
        player_idx = env.agent_name_mapping[agent_name]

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

        is_human_turn = (player_idx == human_idx)

        if is_human_turn:
            display_game_info(env, human_idx, args.opponent)
            action = human.select_action(obs, mask)
            print(f"\n  You chose: {action_description(action)}")
        else:
            action = ai_agent.select_action(obs, mask)
            from scripts.inference import action_to_readable
            print(f"\n  {args.opponent} plays: {action_to_readable(action)}")

        env.step(action)
        steps += 1

        # Check for eliminations
        if env.state:
            for i, a in enumerate(env.possible_agents):
                if env.terminations.get(a, False) and not env.state.players[i].alive:
                    if i == human_idx:
                        print(f"\n  !! YOU HAVE BEEN ELIMINATED !!")
                    else:
                        print(f"\n  ** {args.opponent} has been ELIMINATED! **")

    # Game over
    print(f"\n{'#'*60}")
    print(f"  GAME OVER!")
    if env.state and env.state.winner is not None:
        if env.state.winner == human_idx:
            print(f"  YOU WIN! Congratulations!")
        else:
            print(f"  {args.opponent.upper()} WINS. Better luck next time!")
    else:
        print(f"  DRAW - no winner (max turns reached)")
    print(f"  Game lasted {steps} steps")
    print(f"{'#'*60}\n")


if __name__ == "__main__":
    main()
