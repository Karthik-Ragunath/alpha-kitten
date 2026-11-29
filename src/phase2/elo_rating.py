"""Elo rating system for agent evaluation."""
from __future__ import annotations

from collections import defaultdict


class EloSystem:
    """Elo rating tracker for agents."""

    def __init__(self, initial_rating: float = 1200.0, k_factor: float = 32.0):
        self.initial_rating = initial_rating
        self.k_factor = k_factor
        self.ratings: dict[str, float] = {}
        self.history: dict[str, list[float]] = defaultdict(list)

    def get_rating(self, agent_id: str) -> float:
        if agent_id not in self.ratings:
            self.ratings[agent_id] = self.initial_rating
        return self.ratings[agent_id]

    def expected_score(self, rating_a: float, rating_b: float) -> float:
        return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))

    def update(self, winner_id: str, loser_id: str) -> None:
        """Update ratings after a game."""
        r_w = self.get_rating(winner_id)
        r_l = self.get_rating(loser_id)

        e_w = self.expected_score(r_w, r_l)
        e_l = self.expected_score(r_l, r_w)

        self.ratings[winner_id] = r_w + self.k_factor * (1.0 - e_w)
        self.ratings[loser_id] = r_l + self.k_factor * (0.0 - e_l)

        self.history[winner_id].append(self.ratings[winner_id])
        self.history[loser_id].append(self.ratings[loser_id])

    def update_draw(self, agent_a: str, agent_b: str) -> None:
        r_a = self.get_rating(agent_a)
        r_b = self.get_rating(agent_b)

        e_a = self.expected_score(r_a, r_b)
        e_b = self.expected_score(r_b, r_a)

        self.ratings[agent_a] = r_a + self.k_factor * (0.5 - e_a)
        self.ratings[agent_b] = r_b + self.k_factor * (0.5 - e_b)

    def get_rankings(self) -> list[tuple[str, float]]:
        return sorted(self.ratings.items(), key=lambda x: -x[1])
