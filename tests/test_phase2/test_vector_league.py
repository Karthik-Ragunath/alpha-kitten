"""Tests for the widened vectorized collector (collect_blocks) and the
multi-block league plumbing."""
import math

import numpy as np
import pytest

from src.agents.random_agent import RandomAgent
from src.agents.rule_based_agent import RuleBasedAgent
from src.environment.action_space import NUM_ACTIONS
from src.environment.exploding_kittens_env import set_default_base_game_only
from src.environment.observation import OBS_DIM
from src.phase2.league import League
from src.phase2.super_agent import SuperAgent
from src.phase2.vector_league import collect_block, collect_blocks


@pytest.fixture(autouse=True)
def _base_game():
    set_default_base_game_only(True)
    yield
    set_default_base_game_only(False)


def _learner():
    return SuperAgent(NUM_ACTIONS, OBS_DIM, d_model=64, num_experts=2,
                      device="cpu")


class TestCollectBlocks:
    def test_blocks_shapes_and_schema(self):
        learner = _learner()
        opponents = [RandomAgent(NUM_ACTIONS, OBS_DIM, seed=1),
                     RuleBasedAgent(NUM_ACTIONS, OBS_DIM, seed=2)]
        blocks = collect_blocks(learner, opponents, n_games_per_block=4,
                                base_seed=11)
        assert len(blocks) == 2
        for results in blocks:
            assert len(results) == 4
            for rewards, traj in results:
                assert set(rewards) == {"player_0", "player_1"}
                assert len(traj) > 0
                for step in traj:
                    assert step["obs"].shape == (OBS_DIM,)
                    assert step["action_mask"].shape == (NUM_ACTIONS,)
                    if step["player_idx"] == 0:
                        # learner steps carry finite play-time stamps
                        assert math.isfinite(step["old_log_prob"])
                        assert math.isfinite(step["value"])

    def test_terminal_rewards_patched(self):
        learner = _learner()
        blocks = collect_blocks(
            learner, [RandomAgent(NUM_ACTIONS, OBS_DIM, seed=0)],
            n_games_per_block=6, base_seed=5)
        for rewards, traj in blocks[0]:
            for name, total in rewards.items():
                idx = 0 if name == "player_0" else 1
                captured = sum(s["reward"] for s in traj
                               if s["player_idx"] == idx)
                assert captured == pytest.approx(total)

    def test_single_block_wrapper_matches_schema(self):
        learner = _learner()
        results = collect_block(
            learner, RandomAgent(NUM_ACTIONS, OBS_DIM, seed=3),
            n_games=3, base_seed=7)
        assert len(results) == 3
        for _, traj in results:
            learner_steps = [s for s in traj if s["player_idx"] == 0]
            assert all("old_log_prob" in s for s in learner_steps)

    def test_learner_without_batch_info_still_works(self):
        """A learner exposing only select_action gets no stamps but the
        collection still completes (legacy fallback path)."""
        learner = RandomAgent(NUM_ACTIONS, OBS_DIM, seed=9)
        blocks = collect_blocks(
            learner, [RandomAgent(NUM_ACTIONS, OBS_DIM, seed=4)],
            n_games_per_block=3, base_seed=13)
        for _, traj in blocks[0]:
            assert all("old_log_prob" not in s for s in traj)


class TestMultiBlockLeague:
    def _league(self):
        league = League(num_players=2, block_size=4, seed=0)
        league.add_agent(RandomAgent(NUM_ACTIONS, OBS_DIM, seed=0),
                         "random", frozen=True)
        league.add_agent(RuleBasedAgent(NUM_ACTIONS, OBS_DIM, seed=1),
                         "rule_based", frozen=True)
        league.add_agent(_learner(), "super_agent", frozen=False)
        return league

    def test_select_block_opponents_rerolls(self):
        league = self._league()
        picks = league.select_block_opponents("super_agent", 20)
        assert len(picks) == 20
        assert "super_agent" not in picks
        assert len(set(picks)) > 1  # 20 independent draws over 2 opponents

    def test_play_blocks_bookkeeping(self):
        league = self._league()
        opponent_ids = ["random", "rule_based"]
        blocks = league.play_blocks("super_agent", opponent_ids,
                                    n_games=3, seed=21)
        assert len(blocks) == 2 and all(len(b) == 3 for b in blocks)
        assert league.agents["super_agent"].games_played == 6
        assert league.agents["random"].games_played == 3
        assert league.agents["rule_based"].games_played == 3
        assert len(league.matchup_results["super_agent"]["random"]) == 3
        assert len(league.matchup_results["super_agent"]["rule_based"]) == 3

    def test_grpo_group_update_from_blocks_ratio_engages(self):
        """Feed two collected blocks sequentially into a GRPO agent whose
        group size equals the block size: the first block's update moves the
        weights, so the second block's stamped ratios deviate from 1 and the
        update still produces finite metrics."""
        agent = SuperAgent(NUM_ACTIONS, OBS_DIM, d_model=64, num_experts=2,
                           algo="grpo", group_size=4, device="cpu",
                           drift_ceiling=1e9)
        blocks = collect_blocks(
            agent,
            [RandomAgent(NUM_ACTIONS, OBS_DIM, seed=0),
             RandomAgent(NUM_ACTIONS, OBS_DIM, seed=1)],
            n_games_per_block=4, base_seed=31)
        metrics_per_block = []
        for results in blocks:
            metrics = {}
            for rewards, traj in results:
                metrics = agent.update(episode_data={"trajectory": traj}) or metrics
            metrics_per_block.append(metrics)
        for m in metrics_per_block:
            assert "train/policy_loss" in m
            assert np.isfinite(m["train/policy_loss"])
            assert m["train/guard_rejected"] == 0.0
        # Two updates fired, one per block.
        assert agent._grpo_update_count == 2

    def test_ppo_burst_from_blocks(self):
        """PPO burst mode: store every game of a 2-block burst, then one
        rollout update over all of it with play-time stamps."""
        agent = SuperAgent(NUM_ACTIONS, OBS_DIM, d_model=64, num_experts=2,
                           algo="ppo", ppo_burst_mode=True, batch_size=32,
                           device="cpu")
        blocks = collect_blocks(
            agent,
            [RandomAgent(NUM_ACTIONS, OBS_DIM, seed=0),
             RuleBasedAgent(NUM_ACTIONS, OBS_DIM, seed=1)],
            n_games_per_block=4, base_seed=41)
        for results in blocks:
            for rewards, traj in results:
                assert agent.update(episode_data={"trajectory": traj}) == {}
        stored = agent.rollout_buffer.size
        assert stored > 0
        metrics = agent.ppo_update_burst()
        assert "train/policy_loss" in metrics
        assert np.isfinite(metrics["train/approx_kl"])
        assert agent.rollout_buffer.size == 0
