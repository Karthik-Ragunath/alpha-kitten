"""Tests for the collapse guards, v2.

Post-mortems encoded here:
- game-242k (original run): one huge update, then the reference refreshed at
  the wreck and the run never recovered.
- 2026-09-29 PPO branch: exp(new-old) overflow -> NaN weights -> the old
  `kl > threshold` guard went silent because NaN compares False to everything.
- 2026-09-29 GRPO branch: a smoke-calibrated 10x-kl_target tripwire measured
  against a never-refreshing reference rejected 53% of NORMAL full-scale
  updates (deadlock).

New semantics under test:
- Gradient gate: non-finite loss/grad-norm -> step skipped BEFORE the
  optimizer (Adam moments stay clean), counted as rejection.
- GRPO drift ceiling: per-update drift vs the collecting policy; non-finite or
  > drift_ceiling -> snap back to the PRE-UPDATE snapshot.
- Scheduled-with-veto reference refresh: refresh every ref_update_interval
  unless the landing update was rejected; a veto delays one cycle, never
  freezes.
- PPO: isfinite checks on the buffer-KL guard; log-ratio clamp; buffer always
  cleared; play-time stamps used when present.
"""
import copy
import math

import numpy as np
import pytest
import torch

from src.phase2.super_agent import SuperAgent


def _make_agent(**kwargs) -> SuperAgent:
    defaults = dict(
        obs_dim=512, num_actions=186, d_model=64, num_experts=2,
        algo="grpo", group_size=2, device="cpu",
    )
    defaults.update(kwargs)
    return SuperAgent(**defaults)


def _fake_episode(agent: SuperAgent, ret: float, steps: int = 3,
                  old_log_prob: float | None = None) -> dict:
    rng = np.random.default_rng(0)
    trajectory = []
    for i in range(steps):
        mask = np.zeros(186, dtype=np.float32)
        mask[[0, 2, 3]] = 1.0
        step = {
            "player_idx": 0,
            "obs": rng.standard_normal(512).astype(np.float32),
            "action_mask": mask,
            "action": 0,
            "reward": ret if i == steps - 1 else 0.0,
        }
        if old_log_prob is not None:
            step["old_log_prob"] = old_log_prob
        trajectory.append(step)
    return {"trajectory": trajectory}


def _run_one_group(agent: SuperAgent, **ep_kwargs) -> dict:
    m1 = agent.update(episode_data=_fake_episode(agent, +1.0, **ep_kwargs))
    m2 = agent.update(episode_data=_fake_episode(agent, -1.0, **ep_kwargs))
    return m2 or m1


def _params_equal(mod_a_state: dict, mod_b) -> bool:
    sb = mod_b.state_dict()
    return all(torch.equal(mod_a_state[k], sb[k]) for k in mod_a_state)


def _weights_finite(agent: SuperAgent) -> bool:
    return all(torch.isfinite(p).all() for p in agent._all_params())


def _adam_moments_finite(agent: SuperAgent) -> bool:
    for state in agent.optimizer.state.values():
        for v in state.values():
            if torch.is_tensor(v) and not torch.isfinite(v).all():
                return False
    return True


class TestGRPOGuards:
    def test_healthy_update_not_rejected(self):
        agent = _make_agent()
        metrics = _run_one_group(agent)
        assert metrics.get("train/guard_rejected") == 0.0
        assert math.isfinite(metrics["train/drift"])

    def test_drift_ceiling_rejects_and_snaps_to_pre_update(self):
        """A step whose measured drift exceeds the ceiling is undone: the
        policy returns to the weights from just BEFORE this update (not to
        the ancient reference)."""
        agent = _make_agent(drift_ceiling=-1.0)  # any positive drift trips it
        pre_backbone = copy.deepcopy(agent.backbone.state_dict())
        pre_moe = copy.deepcopy(agent.moe_policy.state_dict())
        # Stamps far from current policy so the update produces real drift.
        metrics = _run_one_group(agent, old_log_prob=-1.0)
        assert metrics["train/guard_rejected"] == 1.0
        assert metrics["train/guard_rejections_total"] >= 1.0
        assert _params_equal(pre_backbone, agent.backbone)
        assert _params_equal(pre_moe, agent.moe_policy)

    def test_normal_drift_passes_default_ceiling(self):
        agent = _make_agent()  # default ceiling 2.0
        for i in range(3):
            metrics = _run_one_group(agent)
        assert metrics["train/guard_rejected"] == 0.0
        assert 0.0 <= abs(metrics["train/drift"]) < agent.drift_ceiling

    def test_nan_stamps_rejected_not_stepped(self):
        """Non-finite play-time stamps must not poison the update: the stored
        old_log_prob path falls back to a fresh recompute, and a NaN loss can
        never reach the optimizer."""
        agent = _make_agent()
        metrics = _run_one_group(agent, old_log_prob=float("nan"))
        # NaN stamps -> fallback recompute path -> normal healthy update.
        assert metrics["train/guard_rejected"] == 0.0
        assert _weights_finite(agent)

    def test_nan_weights_update_rejected_and_moments_clean(self):
        """Wreck the network -> forward produces NaN loss -> gradient gate
        skips the step BEFORE Adam sees it; moments stay finite."""
        agent = _make_agent()
        _run_one_group(agent)  # one healthy update so Adam has state
        assert _adam_moments_finite(agent)
        with torch.no_grad():
            for p in agent.backbone.parameters():
                p.mul_(float("nan"))
        metrics = _run_one_group(agent)
        assert metrics["train/guard_rejected"] == 1.0
        assert _adam_moments_finite(agent)

    def test_reference_refresh_scheduled_with_veto(self):
        """Refresh fires on the interval; a rejection vetoes that cycle but
        the NEXT on-interval healthy update refreshes (never frozen)."""
        agent = _make_agent(ref_update_interval=2)
        # Update 1 healthy (count=1, no refresh at odd count).
        _run_one_group(agent)
        # Update 2: force rejection (count=2, refresh VETOED via early return).
        agent.drift_ceiling = -1.0
        _run_one_group(agent, old_log_prob=-1.0)
        assert agent._grpo_update_count == 2
        ref_before = copy.deepcopy(agent.ref_backbone.state_dict())
        # Updates 3 and 4 healthy; at count=4 the refresh MUST fire.
        agent.drift_ceiling = 1e9
        _run_one_group(agent)
        _run_one_group(agent)
        assert agent._grpo_update_count == 4
        assert not _params_equal(ref_before, agent.ref_backbone) or \
            _params_equal(
                copy.deepcopy(agent.backbone.state_dict()), agent.ref_backbone
            )
        # And the reference now equals the current policy (fresh anchor).
        assert _params_equal(
            copy.deepcopy(agent.backbone.state_dict()), agent.ref_backbone
        )

    def test_stored_stamps_make_ratio_meaningful(self):
        """With play-time stamps far from the current policy, the clip must
        engage (finite loss, no NaN) - the log-ratio clamp keeps exp() sane
        even for adversarial stamps."""
        agent = _make_agent(drift_ceiling=1e9)
        metrics = _run_one_group(agent, old_log_prob=-50.0)  # absurd stamp
        assert metrics["train/guard_rejected"] == 0.0
        assert math.isfinite(metrics["train/policy_loss"])
        assert _weights_finite(agent)

    def test_entropy_floor_boosts_coefficient(self):
        agent = _make_agent()
        agent.entropy_floor = 10.0  # force the boost path on any update
        metrics = _run_one_group(agent)
        assert metrics.get("train/entropy_boosted") == 1.0


def _make_ppo_agent(**kwargs) -> SuperAgent:
    defaults = dict(
        obs_dim=512, num_actions=186, d_model=64, num_experts=2,
        algo="ppo", batch_size=4, ppo_epochs=4, device="cpu",
    )
    defaults.update(kwargs)
    return SuperAgent(**defaults)


class TestPPOGuards:
    def _fill_and_update(self, agent: SuperAgent, episodes: int = 4,
                         **ep_kwargs) -> dict:
        metrics = {}
        for i in range(episodes):
            ret = 1.0 if i % 2 == 0 else -1.0
            metrics = agent.update(
                episode_data=_fake_episode(agent, ret, steps=4, **ep_kwargs))
            if metrics:
                return metrics
        return metrics

    def test_healthy_ppo_update_not_rejected(self):
        agent = _make_ppo_agent()
        metrics = self._fill_and_update(agent)
        assert metrics, "PPO update never fired"
        assert metrics["train/guard_rejected"] == 0.0
        assert np.isfinite(metrics["train/approx_kl"])

    def test_ppo_huge_kl_rejected_and_snapped_back(self):
        agent = _make_ppo_agent(lr=1.0)  # absurd LR -> first step wrecks policy
        agent.kl_target = 1e-6           # threshold 1e-5: any drift rejects
        pre_backbone = copy.deepcopy(agent.backbone.state_dict())
        pre_value = copy.deepcopy(agent.value_head.state_dict())

        metrics = self._fill_and_update(agent)
        assert metrics, "PPO update never fired"
        assert metrics["train/guard_rejected"] == 1.0
        assert _params_equal(pre_backbone, agent.backbone)
        assert _params_equal(pre_value, agent.value_head)
        assert agent.rollout_buffer.size == 0

    def test_ppo_nan_weights_never_reach_adam(self):
        agent = _make_ppo_agent()
        self._fill_and_update(agent)  # healthy update -> Adam has state
        with torch.no_grad():
            for p in agent.backbone.parameters():
                p.mul_(float("nan"))
        metrics = self._fill_and_update(agent)
        # Every minibatch loss is NaN -> all skipped -> no metrics, and the
        # non-finite buffer KL triggers the snap-back; moments stay clean.
        assert _adam_moments_finite(agent)
        assert agent.rollout_buffer.size == 0

    def test_ppo_early_stop_keeps_progress(self):
        agent = _make_ppo_agent(lr=0.01)
        agent.ppo_early_stop_mult = 0.0  # any positive drift stops the update
        agent.kl_guard_mult = 1e9        # keep the snap-back out of this test
        pre_backbone = copy.deepcopy(agent.backbone.state_dict())

        metrics = self._fill_and_update(agent)
        assert metrics, "PPO update never fired"
        assert metrics["train/early_stopped"] == 1.0
        assert metrics["train/guard_rejected"] == 0.0
        moved = any(
            not torch.equal(v, pre_backbone[k])
            for k, v in agent.backbone.state_dict().items()
        )
        assert moved, "early stop must keep the applied steps"

    def test_ppo_buffer_cleared_even_on_rejection(self):
        agent = _make_ppo_agent(lr=1.0)
        agent.kl_target = 1e-6
        self._fill_and_update(agent)
        assert agent.rollout_buffer.size == 0

    def test_ppo_entropy_floor_boosts_coefficient(self):
        agent = _make_ppo_agent()
        agent.entropy_floor = 10.0
        metrics = self._fill_and_update(agent)
        assert metrics, "PPO update never fired"
        assert metrics["train/entropy_boosted"] == 1.0

    def test_chunked_buffer_kl_matches_unchunked(self):
        agent = _make_ppo_agent(ppo_burst_mode=True)
        for i in range(6):
            agent.update(episode_data=_fake_episode(agent, 1.0, steps=5))
        full = agent._ppo_buffer_kl(chunk_size=10_000)
        chunked = agent._ppo_buffer_kl(chunk_size=4)
        assert full == pytest.approx(chunked, abs=1e-5)


class TestPPOBurstMode:
    def test_store_only_until_burst_update(self):
        agent = _make_ppo_agent(ppo_burst_mode=True, batch_size=4)
        for i in range(4):
            metrics = agent.update(
                episode_data=_fake_episode(agent, 1.0 if i % 2 == 0 else -1.0,
                                           steps=4))
            assert metrics == {}, "burst mode must never auto-fire"
        assert agent.rollout_buffer.size == 16
        metrics = agent.ppo_update_burst()
        assert "train/policy_loss" in metrics
        assert agent.rollout_buffer.size == 0

    def test_play_time_stamps_survive_into_buffer(self):
        agent = _make_ppo_agent(ppo_burst_mode=True)
        stamp = -0.777
        ep = _fake_episode(agent, 1.0, steps=3, old_log_prob=stamp)
        for step in ep["trajectory"]:
            step["value"] = 0.25
        agent.update(episode_data=ep)
        assert all(s.log_prob == pytest.approx(stamp)
                   for s in agent.rollout_buffer.buffer)
        assert all(s.value == pytest.approx(0.25)
                   for s in agent.rollout_buffer.buffer)

    def test_batch_info_stamps_are_finite(self):
        agent = _make_ppo_agent()
        rng = np.random.default_rng(3)
        obs = rng.standard_normal((16, 512)).astype(np.float32)
        masks = np.zeros((16, 186), dtype=np.float32)
        masks[:, [1, 5, 9]] = 1.0
        actions, logps, values = agent.select_actions_batch_info(obs, masks)
        assert len(actions) == len(logps) == len(values) == 16
        assert all(masks[i][a] == 1.0 for i, a in enumerate(actions))
        assert all(math.isfinite(lp) for lp in logps)
        assert all(math.isfinite(v) for v in values)


class TestKLThermostat:
    def test_no_runaway_doubling_under_calibrated_target(self):
        """20 healthy synthetic updates: kl_coeff must stay bounded and not
        pin at the 1.0 max when the target matches actual drift scale."""
        agent = _make_agent(kl_target=0.5, drift_ceiling=1e9)
        for i in range(20):
            _run_one_group(agent)
        assert agent.kl_coeff < 1.0
