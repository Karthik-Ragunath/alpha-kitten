"""Tests for Experiment 2 machinery: SuperAgent GRPO mode + blocked PFSP."""
import numpy as np
import pytest
import torch

from src.agents.random_agent import RandomAgent
from src.environment.action_space import NUM_ACTIONS
from src.environment.observation import OBS_DIM
from src.phase2.league import League
from src.phase2.super_agent import SuperAgent


def _make_episode(num_steps: int, final_reward: float, seed: int = 0) -> dict:
    """Build a synthetic episode dict shaped like league trajectories."""
    rng = np.random.default_rng(seed)
    trajectory = []
    for i in range(num_steps):
        mask = np.zeros(NUM_ACTIONS, dtype=np.float32)
        legal = rng.choice(NUM_ACTIONS, size=5, replace=False)
        mask[legal] = 1.0
        trajectory.append({
            "player_idx": 0,
            "obs": rng.standard_normal(OBS_DIM).astype(np.float32),
            "action_mask": mask,
            "action": int(legal[0]),
            "reward": final_reward if i == num_steps - 1 else 0.0,
        })
    return {"trajectory": trajectory}


class TestSuperAgentGRPOMode:
    def _agent(self, group_size=4):
        return SuperAgent(
            NUM_ACTIONS, OBS_DIM, device="cpu",
            algo="grpo", group_size=group_size,
        )

    def test_invalid_algo_rejected(self):
        with pytest.raises(ValueError):
            SuperAgent(NUM_ACTIONS, OBS_DIM, algo="dqn")

    def test_no_update_until_group_full(self):
        agent = self._agent(group_size=4)
        for i in range(3):
            metrics = agent.update(episode_data=_make_episode(6, 1.0, seed=i))
            assert metrics == {}
        assert len(agent._episode_buffer) == 3

    def test_update_fires_on_full_group(self):
        agent = self._agent(group_size=4)
        metrics = {}
        for i in range(4):
            reward = 1.0 if i % 2 == 0 else -1.0
            metrics = agent.update(episode_data=_make_episode(6, reward, seed=i))
        assert "train/policy_loss" in metrics
        assert "train/kl" in metrics
        assert "train/lb_loss" in metrics
        for v in metrics.values():
            assert np.isfinite(v)
        # Buffer consumed
        assert len(agent._episode_buffer) == 0

    def test_group_advantages_center_on_group_mean(self):
        """Wins get positive advantage, losses negative, per group arithmetic."""
        returns = np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float32)
        advs = (returns - returns.mean()) / (returns.std() + 1e-8)
        assert advs[0] > 0 and advs[3] > 0
        assert advs[1] < 0 and advs[2] < 0
        assert advs.mean() == pytest.approx(0.0, abs=1e-6)

    def test_weights_change_after_update(self):
        # Assert on the backbone: it receives gradients on every sample,
        # whereas a specific expert only updates if the gate routed to it
        # (top-2 of 5), which is RNG-dependent for a random-init gate.
        agent = self._agent(group_size=4)
        before = agent.backbone.segment_proj.weight.data.clone()
        for i in range(4):
            agent.update(episode_data=_make_episode(6, 1.0 if i < 2 else -1.0, seed=i))
        after = agent.backbone.segment_proj.weight.data
        assert not torch.equal(before, after)

    def test_reference_created_and_frozen(self):
        agent = self._agent(group_size=2)
        for i in range(2):
            agent.update(episode_data=_make_episode(5, 1.0 if i == 0 else -1.0, seed=i))
        assert agent.ref_backbone is not None
        assert all(not p.requires_grad for p in agent.ref_backbone.parameters())
        assert all(not p.requires_grad for p in agent.ref_moe_policy.parameters())

    def test_reference_refresh_interval(self):
        agent = self._agent(group_size=2)
        agent.ref_update_interval = 2
        # Collapse guard 2: the reference refreshes at the interval only after
        # a HEALTHY-KL update. Make every update count as healthy here so the
        # interval semantics themselves are what's under test.
        agent.kl_target = 100.0
        # 2 updates -> refresh fires on the 2nd; reference should then match current.
        for i in range(4):
            agent.update(episode_data=_make_episode(5, 1.0 if i % 2 == 0 else -1.0, seed=i))
        assert agent._grpo_update_count == 2
        for p_ref, p_cur in zip(
            agent.ref_backbone.parameters(), agent.backbone.parameters()
        ):
            assert torch.equal(p_ref.data, p_cur.data)

    def test_zero_variance_group_is_safe(self):
        """All games same outcome -> advantages ~0; update must not NaN."""
        agent = self._agent(group_size=4)
        metrics = {}
        for i in range(4):
            metrics = agent.update(episode_data=_make_episode(6, 1.0, seed=i))
        assert np.isfinite(metrics["train/policy_loss"])

    def test_select_action_still_legal(self):
        agent = self._agent()
        rng = np.random.default_rng(0)
        obs = rng.standard_normal(OBS_DIM).astype(np.float32)
        mask = np.zeros(NUM_ACTIONS, dtype=np.float32)
        mask[[1, 5, 9]] = 1.0
        for _ in range(10):
            assert mask[agent.select_action(obs, mask)] == 1.0

    def test_save_load_roundtrip(self, tmp_path):
        agent = self._agent(group_size=2)
        for i in range(2):
            agent.update(episode_data=_make_episode(5, 1.0 if i == 0 else -1.0, seed=i))
        path = tmp_path / "grpo_super.pt"
        agent.save(path)

        fresh = self._agent(group_size=2)
        fresh.load(path)
        for p1, p2 in zip(agent.backbone.parameters(), fresh.backbone.parameters()):
            assert torch.equal(p1.data, p2.data)

    def test_ppo_mode_unaffected(self):
        """Default algo stays 'ppo' and uses the rollout-buffer path."""
        agent = SuperAgent(NUM_ACTIONS, OBS_DIM, device="cpu")
        assert agent.algo == "ppo"
        agent.update(episode_data=_make_episode(6, 1.0))
        assert agent.rollout_buffer.size == 6
        assert len(agent._episode_buffer) == 0


class TestBlockedPFSP:
    def _league(self, block_size, seed=0):
        league = League(num_players=2, block_size=block_size, seed=seed)
        league.add_agent(RandomAgent(NUM_ACTIONS, OBS_DIM, seed=0), "opp_a", frozen=True)
        league.add_agent(RandomAgent(NUM_ACTIONS, OBS_DIM, seed=1), "opp_b", frozen=True)
        league.add_agent(RandomAgent(NUM_ACTIONS, OBS_DIM, seed=2), "learner", frozen=False)
        return league

    def test_block_size_one_matches_old_behavior(self):
        """block_size=1 re-rolls every call (over many calls, both appear)."""
        league = self._league(block_size=1)
        picks = {league.select_opponent("learner") for _ in range(50)}
        assert picks == {"opp_a", "opp_b"}

    def test_block_holds_opponent_fixed(self):
        league = self._league(block_size=8)
        picks = [league.select_opponent("learner") for _ in range(24)]
        # Exactly 3 blocks of 8 identical picks
        for b in range(3):
            block = picks[b * 8:(b + 1) * 8]
            assert len(set(block)) == 1, f"block {b} mixed opponents: {block}"

    def test_learner_never_selected_as_own_opponent(self):
        league = self._league(block_size=4)
        for _ in range(40):
            assert league.select_opponent("learner") != "learner"

    def test_fvar_prefers_coinflip_opponents(self):
        """~50% win-rate opponents should be scheduled more than ~95% ones."""
        league = self._league(block_size=1, seed=1)
        # Learner beats opp_a ~95% (weight ~0.0475), opp_b ~50% (weight 0.25)
        league.matchup_results["learner"]["opp_a"] = [1.0] * 19 + [0.0]
        league.matchup_results["learner"]["opp_b"] = [1.0, 0.0] * 10
        counts = {"opp_a": 0, "opp_b": 0}
        for _ in range(600):
            counts[league.select_opponent("learner")] += 1
        assert counts["opp_b"] > counts["opp_a"]

    def test_recent_window_used(self):
        """Old results beyond the window must not influence the weight."""
        league = League(num_players=2, block_size=1, pfsp_window=10, seed=2)
        league.add_agent(RandomAgent(NUM_ACTIONS, OBS_DIM, seed=0), "opp_a", frozen=True)
        league.add_agent(RandomAgent(NUM_ACTIONS, OBS_DIM, seed=1), "opp_b", frozen=True)
        league.add_agent(RandomAgent(NUM_ACTIONS, OBS_DIM, seed=2), "learner", frozen=False)
        # opp_a: ancient 50/50 history, but recent 10 games all wins (x=1.0 -> w=0.01 floor)
        league.matchup_results["learner"]["opp_a"] = [1.0, 0.0] * 50 + [1.0] * 10
        # opp_b: recent coin flip (w=0.25)
        league.matchup_results["learner"]["opp_b"] = [1.0, 0.0] * 5
        counts = {"opp_a": 0, "opp_b": 0}
        for _ in range(600):
            counts[league.select_opponent("learner")] += 1
        # If the full history were used, opp_a would look like a coin flip too
        # and the counts would be close; with the window, opp_b dominates.
        assert counts["opp_b"] > counts["opp_a"] * 2
