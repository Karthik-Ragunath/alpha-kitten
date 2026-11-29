"""Tests for Phase C: exact-logit teacher adapters, expert-aligned
distillation (v2), and vectorized block collection."""
import numpy as np
import pytest
import torch

from src.agents.dpo_agent import DPOAgent
from src.agents.dream_agent import DREAMAgent
from src.agents.grpo_agent import GRPOAgent
from src.agents.ppo_agent import PPOAgent
from src.agents.random_agent import RandomAgent
from src.agents.sac_agent import SACAgent
from src.environment.action_space import NUM_ACTIONS
from src.environment.observation import OBS_DIM
from src.phase2.policy_distillation import PolicyDistillerV2, teacher_forward
from src.phase2.super_agent import SuperAgent
from src.phase2.vector_league import collect_block


def _batch(batch_size=4, legal=5, seed=0):
    rng = np.random.default_rng(seed)
    obs = torch.randn(batch_size, OBS_DIM)
    masks = torch.zeros(batch_size, NUM_ACTIONS)
    for i in range(batch_size):
        masks[i, rng.choice(NUM_ACTIONS, size=legal, replace=False)] = 1.0
    return obs, masks


ALL_TEACHER_CLASSES = [PPOAgent, GRPOAgent, DPOAgent, SACAgent, DREAMAgent]


class TestTeacherForward:
    @pytest.mark.parametrize("cls", ALL_TEACHER_CLASSES)
    def test_features_and_logits_shapes(self, cls):
        teacher = cls(NUM_ACTIONS, OBS_DIM, device="cpu")
        obs, masks = _batch()
        features, logits = teacher_forward(teacher, obs, masks)
        assert features.shape == (4, 256)
        assert logits.shape == (4, NUM_ACTIONS)

    @pytest.mark.parametrize("cls", ALL_TEACHER_CLASSES)
    def test_illegal_actions_masked(self, cls):
        teacher = cls(NUM_ACTIONS, OBS_DIM, device="cpu")
        obs, masks = _batch()
        _, logits = teacher_forward(teacher, obs, masks)
        illegal = ~masks.bool()
        assert torch.isinf(logits[illegal]).all()
        assert torch.isfinite(logits[masks.bool()]).all()

    def test_exact_probs_match_teacher_distribution(self):
        """Adapter logits softmax to a valid distribution over legal actions."""
        teacher = GRPOAgent(NUM_ACTIONS, OBS_DIM, device="cpu")
        obs, masks = _batch(batch_size=2)
        _, logits = teacher_forward(teacher, obs, masks)
        probs = torch.softmax(logits, dim=-1)
        assert probs.sum(dim=-1).allclose(torch.ones(2), atol=1e-5)
        assert (probs[~masks.bool()] == 0).all()


class TestPolicyDistillerV2:
    def _setup(self, d_model=256):
        student = SuperAgent(NUM_ACTIONS, OBS_DIM, d_model=d_model, device="cpu")
        teachers = [
            PPOAgent(NUM_ACTIONS, OBS_DIM, agent_id="ppo", device="cpu"),
            GRPOAgent(NUM_ACTIONS, OBS_DIM, agent_id="grpo", device="cpu"),
        ]
        distiller = PolicyDistillerV2(
            student.backbone, student.moe_policy, teachers, device="cpu",
        )
        return student, teachers, distiller

    def test_step_finite_with_sparse_masks(self):
        _, _, distiller = self._setup()
        obs, masks = _batch()
        metrics = distiller.distill_step(obs, masks)
        for k, v in metrics.items():
            assert np.isfinite(v), f"{k} not finite"
        assert "distill_v2/kl_ppo" in metrics
        assert "distill_v2/kl_grpo" in metrics

    def test_kl_decreases_over_steps(self):
        _, _, distiller = self._setup()
        obs, masks = _batch(batch_size=16, seed=1)
        first = distiller.distill_step(obs, masks)["distill_v2/kl_total"]
        for _ in range(30):
            last = distiller.distill_step(obs, masks)["distill_v2/kl_total"]
        assert last < first

    def test_expert_alignment_each_expert_chases_own_teacher(self):
        """Expert i must move toward teacher i specifically."""
        student, teachers, distiller = self._setup()
        obs, masks = _batch(batch_size=16, seed=2)
        for _ in range(60):
            distiller.distill_step(obs, masks)

        features = student.backbone(obs)
        mask_bool = masks.bool()
        for i, teacher in enumerate(teachers):
            _, t_logits = teacher_forward(teacher, obs, masks)
            t_probs = torch.softmax(t_logits / distiller.temperature, dim=-1)
            s_logits = student.moe_policy.experts[i](features).masked_fill(
                ~mask_bool, float("-inf")
            )
            s_probs = torch.softmax(s_logits / distiller.temperature, dim=-1)
            # Should agree on the teacher's top action most of the time.
            agreement = (
                (t_probs.argmax(dim=-1) == s_probs.argmax(dim=-1)).float().mean()
            )
            assert agreement > 0.5, (
                f"expert {i} disagrees with its teacher on "
                f"{(1 - agreement) * 100:.0f}% of states"
            )

    def test_works_with_d_model_512(self):
        """Feature projections must bridge student 512 -> teacher 256."""
        _, _, distiller = self._setup(d_model=512)
        obs, masks = _batch()
        metrics = distiller.distill_step(obs, masks)
        assert np.isfinite(metrics["distill_v2/loss"])

    def test_gate_untouched(self):
        student, _, distiller = self._setup()
        gate_before = student.moe_policy.gating.gate.weight.data.clone()
        obs, masks = _batch()
        for _ in range(5):
            distiller.distill_step(obs, masks)
        assert torch.equal(gate_before, student.moe_policy.gating.gate.weight.data)


class TestVectorizedCollection:
    def test_collect_block_shapes_and_reward_patch(self):
        learner = SuperAgent(NUM_ACTIONS, OBS_DIM, device="cpu")
        opponent = RandomAgent(NUM_ACTIONS, OBS_DIM, seed=1)
        results = collect_block(learner, opponent, n_games=6, base_seed=0)
        assert len(results) == 6
        for rewards, trajectory in results:
            assert set(rewards.keys()) == {"player_0", "player_1"}
            # Trajectory reward sums must match game outcomes per player
            # (the terminal-reward patch).
            for pidx, name in [(0, "player_0"), (1, "player_1")]:
                traj_sum = sum(
                    s["reward"] for s in trajectory if s["player_idx"] == pidx
                )
                assert traj_sum == pytest.approx(rewards[name], abs=1e-6)

    def test_batch_and_sequential_actions_are_legal(self):
        learner = SuperAgent(NUM_ACTIONS, OBS_DIM, device="cpu")
        rng = np.random.default_rng(0)
        obs = rng.standard_normal((5, OBS_DIM)).astype(np.float32)
        masks = np.zeros((5, NUM_ACTIONS), dtype=np.float32)
        for i in range(5):
            masks[i, rng.choice(NUM_ACTIONS, size=4, replace=False)] = 1.0
        actions = learner.select_actions_batch(obs, masks)
        assert len(actions) == 5
        for i, a in enumerate(actions):
            assert masks[i, a] == 1.0
