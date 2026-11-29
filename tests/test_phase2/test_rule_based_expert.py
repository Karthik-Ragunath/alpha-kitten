"""Tests for the rule-based 6th expert: heuristic teacher in distillation v2,
6-expert SuperAgent handling, and checkpoint shape inference."""
import numpy as np
import pytest
import torch

from src.agents.grpo_agent import GRPOAgent
from src.agents.ppo_agent import PPOAgent
from src.agents.rule_based_agent import RuleBasedAgent
from src.environment.action_space import NUM_ACTIONS
from src.environment.observation import OBS_DIM
from src.phase2.policy_distillation import PolicyDistillerV2, teacher_forward
from src.phase2.super_agent import SuperAgent


def _batch(batch_size=4, legal=5, seed=0):
    rng = np.random.default_rng(seed)
    obs = torch.randn(batch_size, OBS_DIM)
    masks = torch.zeros(batch_size, NUM_ACTIONS)
    for i in range(batch_size):
        masks[i, rng.choice(NUM_ACTIONS, size=legal, replace=False)] = 1.0
    return obs, masks


class TestHeuristicTeacherInDistillerV2:
    def _setup(self, d_model=256):
        student = SuperAgent(
            NUM_ACTIONS, OBS_DIM, num_experts=3, d_model=d_model, device="cpu",
        )
        teachers = [
            PPOAgent(NUM_ACTIONS, OBS_DIM, agent_id="ppo", device="cpu"),
            GRPOAgent(NUM_ACTIONS, OBS_DIM, agent_id="grpo", device="cpu"),
            RuleBasedAgent(NUM_ACTIONS, OBS_DIM, agent_id="rule_based_teacher", seed=7),
        ]
        distiller = PolicyDistillerV2(
            student.backbone, student.moe_policy, teachers, device="cpu",
        )
        return student, teachers, distiller

    def test_teacher_forward_rejects_heuristic(self):
        """teacher_forward must raise TypeError for network-less agents
        (that's the dispatch signal for the sampled-target fallback)."""
        rb = RuleBasedAgent(NUM_ACTIONS, OBS_DIM, seed=0)
        obs, masks = _batch()
        with pytest.raises(TypeError):
            teacher_forward(rb, obs, masks)

    def test_step_finite_with_heuristic_teacher(self):
        _, _, distiller = self._setup()
        obs, masks = _batch()
        metrics = distiller.distill_step(obs, masks)
        for k, v in metrics.items():
            assert np.isfinite(v), f"{k} not finite"
        assert "distill_v2/kl_rule_based_teacher" in metrics

    def test_heuristic_targets_are_valid_distributions(self):
        _, teachers, distiller = self._setup()
        obs, masks = _batch(batch_size=3, seed=1)
        probs = distiller._heuristic_teacher_probs(teachers[2], obs, masks)
        # Rows sum to 1 and never put mass on illegal actions.
        assert torch.allclose(probs.sum(dim=-1), torch.ones(3), atol=1e-6)
        assert (probs[~masks.bool()] == 0).all()

    def test_heuristic_projection_never_updates(self):
        """The feature-MSE term must skip the heuristic slot: its projection
        weights stay bit-identical (grads stay None, Adam never touches it)."""
        _, _, distiller = self._setup()
        proj_rb_before = distiller.feature_projs[2].weight.data.clone()
        proj_nn_before = distiller.feature_projs[0].weight.data.clone()
        obs, masks = _batch(batch_size=8, seed=2)
        for _ in range(5):
            distiller.distill_step(obs, masks)
        assert torch.equal(proj_rb_before, distiller.feature_projs[2].weight.data), \
            "heuristic teacher's projection must never receive gradients"
        assert not torch.equal(proj_nn_before, distiller.feature_projs[0].weight.data), \
            "NN teacher's projection should be training"

    def test_expert_learns_rule_based_behavior(self):
        """After training, expert 2 should agree with rule_based's choices."""
        student, teachers, distiller = self._setup()
        obs, masks = _batch(batch_size=16, seed=3)
        for _ in range(60):
            distiller.distill_step(obs, masks)

        rb = teachers[2]
        features = student.backbone(obs)
        s_logits = student.moe_policy.experts[2](features).masked_fill(
            ~masks.bool(), float("-inf")
        )
        s_top = s_logits.argmax(dim=-1)
        # Rule-based is deterministic outside Nope/Shuffle branches; compare
        # against its majority vote per state.
        agree = 0
        for b in range(16):
            counts = np.zeros(NUM_ACTIONS)
            for _ in range(16):
                counts[rb.select_action(obs[b].numpy(), masks[b].numpy())] += 1
            if s_top[b].item() == counts.argmax():
                agree += 1
        assert agree / 16 > 0.5, f"expert 2 agrees on only {agree}/16 states"

    def test_works_at_d_model_512(self):
        _, _, distiller = self._setup(d_model=512)
        obs, masks = _batch()
        metrics = distiller.distill_step(obs, masks)
        assert np.isfinite(metrics["distill_v2/loss"])


class TestSixExpertSuperAgent:
    def test_warm_start_skips_heuristic_slot(self):
        agent = SuperAgent(NUM_ACTIONS, OBS_DIM, num_experts=6, device="cpu")
        teachers = [
            PPOAgent(NUM_ACTIONS, OBS_DIM, agent_id="ppo", device="cpu"),
            GRPOAgent(NUM_ACTIONS, OBS_DIM, agent_id="grpo", device="cpu"),
        ] + [None] * 0  # only two NN teachers for speed
        teachers.append(RuleBasedAgent(NUM_ACTIONS, OBS_DIM, seed=7))

        slot2_before = agent.moe_policy.experts[2].weight.data.clone()
        agent.initialize_from_experts(teachers)
        # NN teacher slots copied...
        assert torch.equal(
            agent.moe_policy.experts[0].weight.data,
            teachers[0].network.policy_head.fc.weight.data,
        )
        # ...heuristic slot untouched (random init preserved).
        assert torch.equal(slot2_before, agent.moe_policy.experts[2].weight.data)

    def test_six_expert_grpo_update_and_actions(self):
        agent = SuperAgent(
            NUM_ACTIONS, OBS_DIM, num_experts=6, device="cpu",
            algo="grpo", group_size=2,
        )
        rng = np.random.default_rng(0)
        # Two synthetic episodes -> one GRPO update.
        for e in range(2):
            traj = []
            for i in range(5):
                mask = np.zeros(NUM_ACTIONS, dtype=np.float32)
                legal = rng.choice(NUM_ACTIONS, size=4, replace=False)
                mask[legal] = 1.0
                traj.append({
                    "player_idx": 0,
                    "obs": rng.standard_normal(OBS_DIM).astype(np.float32),
                    "action_mask": mask,
                    "action": int(legal[0]),
                    "reward": (1.0 if e == 0 else -1.0) if i == 4 else 0.0,
                })
            metrics = agent.update(episode_data={"trajectory": traj})
        assert np.isfinite(metrics["train/policy_loss"])

        obs = rng.standard_normal(OBS_DIM).astype(np.float32)
        mask = np.zeros(NUM_ACTIONS, dtype=np.float32)
        mask[[0, 3, 7]] = 1.0
        assert mask[agent.select_action(obs, mask)] == 1.0

    def test_checkpoint_shape_inference(self, tmp_path):
        import sys
        sys.path.insert(0, "scripts")
        from inference import infer_super_agent_shape

        for num_experts, d_model in [(5, 256), (6, 256), (6, 512)]:
            agent = SuperAgent(
                NUM_ACTIONS, OBS_DIM, num_experts=num_experts,
                d_model=d_model, device="cpu",
            )
            path = tmp_path / f"sa_{num_experts}_{d_model}.pt"
            agent.save(path)
            assert infer_super_agent_shape(str(path)) == (num_experts, d_model)

            # Round-trip: reconstruct with inferred shape and load.
            fresh = SuperAgent(
                NUM_ACTIONS, OBS_DIM, num_experts=num_experts,
                d_model=d_model, device="cpu",
            )
            fresh.load(path)
