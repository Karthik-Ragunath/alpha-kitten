"""AlphaStar-inspired league training system."""
from __future__ import annotations

import contextlib
import copy
import random
from collections import defaultdict

import numpy as np
import torch

from src.agents.base_agent import BaseAgent
from src.environment.exploding_kittens_env import ExplodingKittensEnv
from src.phase2.elo_rating import EloSystem
from src.utils.metrics import play_game, play_game_with_trajectory


# Modules an agent uses to PLAY. Snapshots are parked on CPU between matches
# and moved to the learner's device only while they are actually playing: a
# 1.25M-game run adds a snapshot every `snapshot_interval` games and never
# evicts one, so GPU-resident snapshots would grow without bound (8 concurrent
# branches x 125 snapshots would not fit an 80 GB card).
_PLAY_MODULES = ("backbone", "moe_policy", "value_head", "network", "policy_module")


def _move_agent(agent: BaseAgent, device) -> None:
    """Move an agent's play-time modules to `device`.

    `agent.device` must travel with them: select_action/select_actions_batch
    push their inputs with `.to(self.device)`, so leaving it stale produces a
    device-mismatch on the first forward. Agents without modules (random,
    rule_based) are a no-op.
    """
    moved = False
    for attr in _PLAY_MODULES:
        m = getattr(agent, attr, None)
        if isinstance(m, torch.nn.Module):
            m.to(device)
            moved = True
    if moved and hasattr(agent, "device"):
        agent.device = torch.device(device)


class LeagueAgent:
    """Wrapper for an agent in the league with metadata."""

    def __init__(self, agent: BaseAgent, agent_id: str, frozen: bool = False,
                 is_snapshot: bool = False):
        self.agent = agent
        self.agent_id = agent_id
        self.frozen = frozen
        # `frozen` is NOT a snapshot discriminator: teachers, checkpoint-grid
        # extras, `random` and `rule_based` are all frozen too, and only the
        # learner is not. Filtering on `frozen` to find non-snapshots would
        # leave an empty pool, so snapshots carry their own flag.
        self.is_snapshot = is_snapshot
        self.games_played = 0
        self.wins = 0

    @property
    def win_rate(self) -> float:
        if self.games_played == 0:
            return 0.0
        return self.wins / self.games_played


class League:
    """AlphaStar-inspired league system.

    - Pool of frozen Phase 1 agents + historical snapshots
    - PFSP matchmaking: prioritize opponents the learner loses to most
    - Elo tracking
    - Periodic snapshots
    """

    def __init__(
        self,
        num_players: int = 2,
        max_turns: int = 300,
        snapshot_interval: int = 1000,
        pfsp_p: float = 0.7,
        seed: int = 42,
        block_size: int = 1,
        pfsp_window: int = 50,
        min_fixed_fraction: float = 0.0,
    ):
        self.num_players = num_players
        self.max_turns = max_turns
        self.snapshot_interval = snapshot_interval
        self.pfsp_p = pfsp_p
        self._rng = random.Random(seed)

        # Blocked PFSP: one matchmaking decision covers `block_size` games
        # (1 = classic per-game re-roll). The value target then stays
        # stationary within a block, and one block = one GRPO group.
        self.block_size = block_size
        self.pfsp_window = pfsp_window
        # With probability `min_fixed_fraction`, restrict matchmaking to
        # NON-snapshot opponents. Without this the fixed opponents decay from
        # ~85% of blocks early to ~18% late, because a snapshot is added every
        # `snapshot_interval` games and none is ever evicted.
        self.min_fixed_fraction = float(min_fixed_fraction)
        self._block_opponent: str | None = None
        self._block_remaining = 0
        # Realised fraction of block decisions that landed on a non-snapshot,
        # so the knob above can be verified rather than assumed.
        self.blocks_total = 0
        self.blocks_vs_fixed = 0

        self.elo = EloSystem()
        self.agents: dict[str, LeagueAgent] = {}
        self.matchup_results: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        self._step_count = 0

    def add_agent(self, agent: BaseAgent, agent_id: str, frozen: bool = False,
                  is_snapshot: bool = False) -> None:
        """Add an agent to the league."""
        self.agents[agent_id] = LeagueAgent(agent, agent_id, frozen, is_snapshot)
        self.elo.get_rating(agent_id)

    def add_snapshot(self, agent: BaseAgent, base_id: str) -> str:
        """Add a frozen snapshot of an agent."""
        snapshot_id = f"{base_id}_snapshot_{self._step_count}"
        # A snapshot only ever plays games (forward passes). Detach the
        # training-only state BEFORE copying so deepcopy never allocates it:
        # Adam moments (2x params), the frozen KL reference (1x), and the
        # episode buffer. That is 111.5 MB -> 28.0 MB per snapshot.
        _dead = ("optimizer", "ref_backbone", "ref_moe_policy", "_episode_buffer")
        _stash = {k: getattr(agent, k) for k in _dead if hasattr(agent, k)}
        for _k in _stash:
            setattr(agent, _k, None)
        try:
            snapshot = copy.deepcopy(agent)
        finally:
            # The LEARNER must be restored even if deepcopy raises.
            for _k, _v in _stash.items():
                setattr(agent, _k, _v)
        if hasattr(snapshot, 'backbone'):
            for p in snapshot.backbone.parameters():
                p.requires_grad = False
        if hasattr(snapshot, 'moe_policy'):
            for p in snapshot.moe_policy.parameters():
                p.requires_grad = False
        if hasattr(snapshot, 'value_head'):
            for p in snapshot.value_head.parameters():
                p.requires_grad = False
        if hasattr(snapshot, 'network'):
            for p in snapshot.network.parameters():
                p.requires_grad = False
        # Park it on CPU; it is moved to the learner's device only while it
        # is actually playing (see _opponents_on_device).
        _move_agent(snapshot, "cpu")
        self.add_agent(snapshot, snapshot_id, frozen=True, is_snapshot=True)
        return snapshot_id

    def select_opponent(self, learner_id: str) -> str:
        """Blocked PFSP matchmaking.

        A matchmaking decision holds for `block_size` consecutive games, so the
        learner faces a stationary opponent long enough for within-block
        statistics (GRPO group mean, value estimates) to be meaningful.

        The PFSP weighting is AlphaStar's f_var = x*(1-x) over a recent window
        of results: prefer opponents beaten ~50% of the time (the most
        informative matchups), rather than pure hardest-first, which schedules
        a weak learner into uninformative beatings.
        """
        # Continue the current block if one is active and still valid.
        if (
            self._block_opponent is not None
            and self._block_remaining > 0
            and self._block_opponent in self.agents
            and self._block_opponent != learner_id
        ):
            self._block_remaining -= 1
            return self._block_opponent

        opponents = [aid for aid in self.agents if aid != learner_id]
        if not opponents:
            return learner_id

        # Sustained-diversity knob. Guarded on > 0 so that the default leaves
        # the RNG stream untouched and reproduces prior runs bit-for-bit.
        if self.min_fixed_fraction > 0.0 and self._rng.random() < self.min_fixed_fraction:
            fixed = [aid for aid in opponents if not self.agents[aid].is_snapshot]
            if fixed:
                opponents = fixed

        if self._rng.random() < self.pfsp_p and self.matchup_results.get(learner_id):
            weights = []
            for opp_id in opponents:
                results = self.matchup_results[learner_id].get(opp_id, [])
                if results:
                    # Recent window only: the learner from thousands of games
                    # ago shouldn't decide today's schedule.
                    x = float(np.mean(results[-self.pfsp_window:]))
                    w = x * (1.0 - x)
                else:
                    w = 0.25  # Unknown opponent = assumed coin flip (f_var max)
                weights.append(max(w, 0.01))

            total = sum(weights)
            probs = [w / total for w in weights]
            opponent = self._rng.choices(opponents, weights=probs, k=1)[0]
        else:
            opponent = self._rng.choice(opponents)

        self._block_opponent = opponent
        self._block_remaining = self.block_size - 1
        self.blocks_total += 1
        if not self.agents[opponent].is_snapshot:
            self.blocks_vs_fixed += 1
        return opponent

    @property
    def fixed_opponent_fraction(self) -> float:
        """Realised share of block decisions made against a non-snapshot."""
        if self.blocks_total == 0:
            return 0.0
        return self.blocks_vs_fixed / self.blocks_total

    @contextlib.contextmanager
    def _opponents_on_device(self, learner_id: str, opponent_ids):
        """Bring CPU-parked snapshot opponents onto the learner's device for
        the duration of a match/block, then send them back.

        At most `concurrent_blocks` opponents are resident at once (~28 MB
        each), so GPU cost is O(1) in the number of snapshots instead of
        O(games). The transfer is amortised over a whole block.
        """
        dev = getattr(self.agents[learner_id].agent, "device", None)
        movable = []
        if dev is not None:
            for oid in opponent_ids:
                la = self.agents.get(oid)
                if la is not None and la.is_snapshot and la.agent is not None:
                    movable.append(la.agent)
        for a in movable:
            _move_agent(a, dev)
        try:
            yield
        finally:
            for a in movable:
                _move_agent(a, "cpu")

    def play_match(
        self,
        agent_a_id: str,
        agent_b_id: str,
        seed: int | None = None,
        collect_trajectory: bool = False,
    ):
        """Play a match between two agents.

        Returns:
            rewards dict by default, or (rewards, trajectory) when
            collect_trajectory=True. The trajectory is a list of per-step
            dicts (player_idx, obs, action_mask, action, reward).
        """
        env = ExplodingKittensEnv(
            num_players=2,
            max_turns=self.max_turns,
            seed=seed,
        )

        agents = {
            env.possible_agents[0]: self.agents[agent_a_id].agent,
            env.possible_agents[1]: self.agents[agent_b_id].agent,
        }

        with self._opponents_on_device(agent_a_id, [agent_b_id]):
            if collect_trajectory:
                rewards, trajectory = play_game_with_trajectory(env, agents, seed=seed)
            else:
                rewards = play_game(env, agents, seed=seed)
                trajectory = None

        # Determine winner
        r0 = rewards[env.possible_agents[0]]
        r1 = rewards[env.possible_agents[1]]

        if r0 > r1:
            self.elo.update(agent_a_id, agent_b_id)
            self.matchup_results[agent_a_id][agent_b_id].append(1.0)
            self.matchup_results[agent_b_id][agent_a_id].append(0.0)
            self.agents[agent_a_id].wins += 1
        elif r1 > r0:
            self.elo.update(agent_b_id, agent_a_id)
            self.matchup_results[agent_a_id][agent_b_id].append(0.0)
            self.matchup_results[agent_b_id][agent_a_id].append(1.0)
            self.agents[agent_b_id].wins += 1
        else:
            self.elo.update_draw(agent_a_id, agent_b_id)
            self.matchup_results[agent_a_id][agent_b_id].append(0.5)
            self.matchup_results[agent_b_id][agent_a_id].append(0.5)

        self.agents[agent_a_id].games_played += 1
        self.agents[agent_b_id].games_played += 1
        self._step_count += 1

        if collect_trajectory:
            return rewards, trajectory
        return rewards

    def play_block(
        self,
        agent_a_id: str,
        agent_b_id: str,
        n_games: int,
        seed: int | None = None,
        max_steps_per_game: int = 5000,
    ) -> list[tuple[dict[str, float], list[dict]]]:
        """Play a whole block of games vs one opponent, vectorized.

        Uses the batched collector (single forward per tick for the learner's
        pending games) and applies the same per-game Elo / matchup / snapshot
        bookkeeping as `play_match`. Consumes the current PFSP block so the
        next `select_opponent` call re-rolls.
        """
        from src.phase2.vector_league import collect_block

        with self._opponents_on_device(agent_a_id, [agent_b_id]):
            results = collect_block(
                learner=self.agents[agent_a_id].agent,
                opponent=self.agents[agent_b_id].agent,
                n_games=n_games,
                max_turns=self.max_turns,
                base_seed=seed,
                max_steps_per_game=max_steps_per_game,
            )

        for rewards, _trajectory in results:
            r0 = rewards["player_0"]
            r1 = rewards["player_1"]
            if r0 > r1:
                self.elo.update(agent_a_id, agent_b_id)
                self.matchup_results[agent_a_id][agent_b_id].append(1.0)
                self.matchup_results[agent_b_id][agent_a_id].append(0.0)
                self.agents[agent_a_id].wins += 1
            elif r1 > r0:
                self.elo.update(agent_b_id, agent_a_id)
                self.matchup_results[agent_a_id][agent_b_id].append(0.0)
                self.matchup_results[agent_b_id][agent_a_id].append(1.0)
                self.agents[agent_b_id].wins += 1
            else:
                self.elo.update_draw(agent_a_id, agent_b_id)
                self.matchup_results[agent_a_id][agent_b_id].append(0.5)
                self.matchup_results[agent_b_id][agent_a_id].append(0.5)
            self.agents[agent_a_id].games_played += 1
            self.agents[agent_b_id].games_played += 1
            self._step_count += 1

        # The vectorized path plays the whole block at once; make sure the
        # per-call block countdown doesn't hand out the same opponent again.
        self._block_remaining = 0
        return results

    def select_block_opponents(self, learner_id: str, m: int) -> list[str]:
        """Draw M block opponents up front (one PFSP decision each).

        Each draw is a fresh block-level matchmaking decision: the per-call
        block countdown is reset before every pick so consecutive picks
        re-roll instead of continuing one block.
        """
        picks = []
        for _ in range(m):
            self._block_remaining = 0
            self._block_opponent = None
            picks.append(self.select_opponent(learner_id))
        self._block_remaining = 0
        self._block_opponent = None
        return picks

    def play_blocks(
        self,
        agent_a_id: str,
        opponent_ids: list[str],
        n_games: int,
        seed: int | None = None,
        max_steps_per_game: int = 5000,
    ) -> list[list[tuple[dict[str, float], list[dict]]]]:
        """Play M concurrent blocks (widened collection), one opponent each.

        Same per-game Elo / matchup / snapshot bookkeeping as `play_block`,
        applied block by block. Returns one result list per block, in order.
        """
        from src.phase2.vector_league import collect_blocks

        with self._opponents_on_device(agent_a_id, opponent_ids):
            blocks = collect_blocks(
                learner=self.agents[agent_a_id].agent,
                opponents=[self.agents[oid].agent for oid in opponent_ids],
                n_games_per_block=n_games,
                max_turns=self.max_turns,
                base_seed=seed,
                max_steps_per_game=max_steps_per_game,
            )

        for opponent_id, results in zip(opponent_ids, blocks):
            for rewards, _trajectory in results:
                r0 = rewards["player_0"]
                r1 = rewards["player_1"]
                if r0 > r1:
                    self.elo.update(agent_a_id, opponent_id)
                    self.matchup_results[agent_a_id][opponent_id].append(1.0)
                    self.matchup_results[opponent_id][agent_a_id].append(0.0)
                    self.agents[agent_a_id].wins += 1
                elif r1 > r0:
                    self.elo.update(opponent_id, agent_a_id)
                    self.matchup_results[agent_a_id][opponent_id].append(0.0)
                    self.matchup_results[opponent_id][agent_a_id].append(1.0)
                    self.agents[opponent_id].wins += 1
                else:
                    self.elo.update_draw(agent_a_id, opponent_id)
                    self.matchup_results[agent_a_id][opponent_id].append(0.5)
                    self.matchup_results[opponent_id][agent_a_id].append(0.5)
                self.agents[agent_a_id].games_played += 1
                self.agents[opponent_id].games_played += 1
                self._step_count += 1

        self._block_remaining = 0
        return blocks

    def get_rankings(self) -> list[tuple[str, float]]:
        return self.elo.get_rankings()

    def should_snapshot(self) -> bool:
        return self._step_count > 0 and self._step_count % self.snapshot_interval == 0
