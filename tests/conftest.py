"""Shared test fixtures."""
import random

import pytest


@pytest.fixture
def rng():
    """Seeded random number generator for reproducible tests."""
    return random.Random(42)


@pytest.fixture
def rng_factory():
    """Factory for creating seeded RNGs."""
    def _make(seed: int = 42) -> random.Random:
        return random.Random(seed)
    return _make
