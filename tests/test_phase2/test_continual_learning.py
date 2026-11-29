"""Tests for EWC and continual learning."""
import numpy as np
import torch
import torch.nn as nn
import pytest

from src.phase2.continual_learner import EWC, ExperienceReplay


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 5)

    def forward(self, x):
        return self.fc(x)


class TestEWC:
    def test_compute_fisher(self):
        model = SimpleModel()
        ewc = EWC(model, ewc_lambda=1000.0)

        data = [{
            "obs": torch.randn(8, 10),
            "actions": torch.randint(0, 5, (8,)),
            "action_masks": torch.ones(8, 5),
        }]

        ewc.compute_fisher(data)
        assert ewc.has_fisher
        assert len(ewc._fisher) > 0

    def test_penalty_zero_before_fisher(self):
        model = SimpleModel()
        ewc = EWC(model)
        penalty = ewc.penalty()
        assert penalty.item() == 0.0

    def test_penalty_increases_with_change(self):
        model = SimpleModel()
        ewc = EWC(model, ewc_lambda=1000.0)

        data = [{
            "obs": torch.randn(16, 10),
            "actions": torch.randint(0, 5, (16,)),
            "action_masks": torch.ones(16, 5),
        }]
        ewc.compute_fisher(data)

        # Penalty should be 0 right after computing Fisher (at optimal params)
        penalty_before = ewc.penalty().item()
        assert penalty_before == pytest.approx(0.0, abs=1e-6)

        # Modify parameters
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.1)

        penalty_after = ewc.penalty().item()
        assert penalty_after > penalty_before

    def test_ewc_prevents_forgetting(self):
        """EWC penalty should be higher when important params change."""
        model = SimpleModel()
        ewc = EWC(model, ewc_lambda=5000.0)

        # Task 1 data
        data = [{
            "obs": torch.randn(32, 10),
            "actions": torch.randint(0, 5, (32,)),
            "action_masks": torch.ones(32, 5),
        }]
        ewc.compute_fisher(data)

        # Small change should have small penalty
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.001)
        small_penalty = ewc.penalty().item()

        # Large change should have large penalty
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 1.0)
        large_penalty = ewc.penalty().item()

        assert large_penalty > small_penalty


class TestExperienceReplay:
    def test_add_and_sample(self):
        replay = ExperienceReplay(capacity=100, replay_ratio=0.3)
        samples = [{"obs": np.random.randn(10), "action": i} for i in range(50)]
        replay.add_current(samples)
        batch = replay.sample(16)
        assert len(batch) <= 16

    def test_replay_ratio(self):
        replay = ExperienceReplay(capacity=1000, replay_ratio=0.3)

        # Add historical
        hist_samples = [{"obs": np.random.randn(10), "action": i, "source": "hist"} for i in range(100)]
        replay.add_current(hist_samples)
        replay.archive_current()

        # Add current
        curr_samples = [{"obs": np.random.randn(10), "action": i, "source": "curr"} for i in range(100)]
        replay.add_current(curr_samples)

        assert replay.size == 200

        # Sample should mix historical and current
        batch = replay.sample(100)
        assert len(batch) == 100

    def test_archive_moves_to_historical(self):
        replay = ExperienceReplay(capacity=100)
        samples = [{"obs": np.zeros(5)} for _ in range(20)]
        replay.add_current(samples)
        assert len(replay._current) == 20
        assert len(replay._historical) == 0

        replay.archive_current()
        assert len(replay._current) == 0
        assert len(replay._historical) == 20
