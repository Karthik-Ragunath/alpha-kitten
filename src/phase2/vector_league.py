"""Vectorized league game collection (Phase C1, widened 2026-09-30).

Runs M concurrent blocks x K games (default 8 x 64 = 512 games in flight),
each block against its own PFSP-chosen opponent, and batches all envs that are
waiting on the *learner* into a single forward pass ACROSS blocks
(PufferLib/EnvPool pattern). Neural opponents are batched per opponent too.
The pure-Python game engine is untouched; the win comes from replacing
hundreds of batch-1 network forwards per tick with a handful of fat ones.

Every learner step is stamped at PLAY time with old_log_prob (and value when
the learner exposes select_actions_batch_info): the honest record of the
policy that chose the move, which the update-time ratio corrects against.
Blocked PFSP maps directly onto this: one block = K games vs one opponent =
one GRPO group.
"""
from __future__ import annotations

import math

import numpy as np

from src.agents.base_agent import BaseAgent
from src.environment.exploding_kittens_env import ExplodingKittensEnv


class _GameSlot:
    """One in-flight game plus its trajectory bookkeeping."""

    def __init__(self, env: ExplodingKittensEnv, seed: int | None,
                 block_id: int = 0):
        self.env = env
        env.reset(seed=seed)
        self.block_id = block_id
        self.trajectory: list[dict] = []
        self.rewards = {a: 0.0 for a in env.possible_agents}
        self.captured = {a: 0.0 for a in env.possible_agents}
        self.last_step_idx: dict[str, int] = {}
        self.steps = 0
        self.done = False

    def finalize(self) -> None:
        """Patch terminal rewards credited outside an agent's own step
        (the winner's +1 arrives during the loser's fatal draw)."""
        for a, idx in self.last_step_idx.items():
            missing = self.rewards[a] - self.captured[a]
            if missing != 0.0:
                self.trajectory[idx]["reward"] += missing

    def record(self, agent_name: str, obs, mask, action: int,
               log_prob: float | None = None,
               value: float | None = None) -> None:
        step_reward = float(self.env.rewards.get(agent_name, 0.0))
        self.captured[agent_name] += step_reward
        self.last_step_idx[agent_name] = len(self.trajectory)
        step = {
            "player_idx": self.env.agent_name_mapping[agent_name],
            "obs": obs,
            "action_mask": mask,
            "action": int(action),
            "reward": step_reward,
        }
        if log_prob is not None:
            # Play-time stamp; must be finite (guard tested upstream too).
            if not math.isfinite(float(log_prob)):
                raise ValueError(
                    f"non-finite play-time log_prob {log_prob!r} for "
                    f"{agent_name} - collection is corrupt"
                )
            step["old_log_prob"] = float(log_prob)
        if value is not None:
            if not math.isfinite(float(value)):
                raise ValueError(
                    f"non-finite play-time value {value!r} for "
                    f"{agent_name} - collection is corrupt"
                )
            step["value"] = float(value)
        self.trajectory.append(step)
        for a in self.env.possible_agents:
            self.rewards[a] += self.env.rewards.get(a, 0.0)
        self.steps += 1

    def check_done(self) -> bool:
        env = self.env
        agent_name = env.agent_selection
        if env.terminations.get(agent_name, False) or env.truncations.get(agent_name, False):
            all_done = all(
                env.terminations.get(a, False) or env.truncations.get(a, False)
                for a in env.agents
            )
            if all_done:
                self.done = True
                return True
            env.step(0)  # dead player no-op
            self.steps += 1
        return self.done


def collect_blocks(
    learner: BaseAgent,
    opponents: list[BaseAgent],
    n_games_per_block: int,
    max_turns: int = 300,
    base_seed: int | None = None,
    max_steps_per_game: int = 5000,
) -> list[list[tuple[dict[str, float], list[dict]]]]:
    """Play M concurrent blocks (one opponent each) of `n_games_per_block`
    games, learner as player_0 everywhere.

    Learner forwards are batched ACROSS blocks; each neural opponent gets one
    batched forward per tick over its own waiting games. Returns one list of
    (rewards, trajectory) per block, in block order, matching
    `play_game_with_trajectory` semantics including terminal-reward patching.
    """
    n_blocks = len(opponents)
    total = n_blocks * n_games_per_block
    slots: list[_GameSlot] = []
    for g in range(total):
        seed = None if base_seed is None else base_seed + g
        slots.append(_GameSlot(
            ExplodingKittensEnv(num_players=2, max_turns=max_turns, seed=seed),
            seed=seed,
            block_id=g // n_games_per_block,
        ))
    learner_name = slots[0].env.possible_agents[0]

    use_info = hasattr(learner, "select_actions_batch_info")
    use_batch = hasattr(learner, "select_actions_batch")

    active = list(range(total))
    while active:
        # Advance dead-player no-ops and collect finished games.
        still_active = []
        for gi in active:
            slot = slots[gi]
            if slot.steps >= max_steps_per_game:
                slot.done = True
            elif not slot.check_done():
                still_active.append(gi)
        active = still_active
        if not active:
            break

        # Partition by whose turn it is; group opponent turns by block opponent.
        learner_group: list[int] = []
        opp_groups: dict[int, list[int]] = {}
        for gi in active:
            env = slots[gi].env
            agent_name = env.agent_selection
            if env.terminations.get(agent_name, False) or env.truncations.get(agent_name, False):
                continue  # handled next tick by check_done
            if agent_name == learner_name:
                learner_group.append(gi)
            else:
                opp_groups.setdefault(slots[gi].block_id, []).append(gi)

        # Opponent turns: one batched forward per neural opponent; cheap bots
        # act per game.
        for block_id, gis in opp_groups.items():
            opponent = opponents[block_id]
            obs_list, mask_list, valid_gis = [], [], []
            for gi in gis:
                env = slots[gi].env
                agent_name = env.agent_selection
                obs_dict = env.observe(agent_name)
                if obs_dict is None:
                    slots[gi].done = True
                    continue
                obs_list.append(obs_dict["observation"])
                mask_list.append(obs_dict["action_mask"])
                valid_gis.append(gi)
            if not valid_gis:
                continue
            if hasattr(opponent, "select_actions_batch") and len(valid_gis) > 1:
                actions = opponent.select_actions_batch(
                    np.stack(obs_list), np.stack(mask_list)
                )
            else:
                actions = [
                    opponent.select_action(obs_list[i], mask_list[i])
                    for i in range(len(valid_gis))
                ]
            for i, gi in enumerate(valid_gis):
                env = slots[gi].env
                agent_name = env.agent_selection
                env.step(actions[i])
                slots[gi].record(agent_name, obs_list[i], mask_list[i], actions[i])

        # Learner turns: ONE batched forward for every waiting game, all
        # blocks together, with play-time stamps.
        if learner_group:
            obs_list, mask_list = [], []
            for gi in learner_group:
                obs_dict = slots[gi].env.observe(learner_name)
                obs_list.append(obs_dict["observation"])
                mask_list.append(obs_dict["action_mask"])
            obs_batch = np.stack(obs_list)
            mask_batch = np.stack(mask_list)

            if use_info:
                actions, logps, values = learner.select_actions_batch_info(
                    obs_batch, mask_batch
                )
            elif use_batch:
                actions = learner.select_actions_batch(obs_batch, mask_batch)
                logps = [None] * len(actions)
                values = [None] * len(actions)
            else:
                actions = [
                    learner.select_action(obs_batch[i], mask_batch[i])
                    for i in range(len(learner_group))
                ]
                logps = [None] * len(actions)
                values = [None] * len(actions)

            for i, gi in enumerate(learner_group):
                slots[gi].env.step(actions[i])
                slots[gi].record(
                    learner_name, obs_list[i], mask_list[i], actions[i],
                    log_prob=logps[i], value=values[i],
                )

        active = [gi for gi in active if not slots[gi].done]

    for slot in slots:
        slot.finalize()

    blocks: list[list[tuple[dict[str, float], list[dict]]]] = []
    for b in range(n_blocks):
        lo = b * n_games_per_block
        blocks.append([
            (slots[gi].rewards, slots[gi].trajectory)
            for gi in range(lo, lo + n_games_per_block)
        ])
    return blocks


def collect_block(
    learner: BaseAgent,
    opponent: BaseAgent,
    n_games: int,
    max_turns: int = 300,
    base_seed: int | None = None,
    max_steps_per_game: int = 5000,
) -> list[tuple[dict[str, float], list[dict]]]:
    """Single-block wrapper around `collect_blocks` (kept for existing
    callers). Same semantics as before, now with play-time stamps."""
    return collect_blocks(
        learner=learner,
        opponents=[opponent],
        n_games_per_block=n_games,
        max_turns=max_turns,
        base_seed=base_seed,
        max_steps_per_game=max_steps_per_game,
    )[0]
