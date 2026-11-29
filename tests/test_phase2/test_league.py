"""Tests for league system."""
import pytest

from src.agents.random_agent import RandomAgent
from src.agents.rule_based_agent import RuleBasedAgent
from src.environment.action_space import NUM_ACTIONS
from src.environment.observation import OBS_DIM
from src.phase2.league import League
from src.phase2.elo_rating import EloSystem


class TestEloSystem:
    def test_initial_rating(self):
        elo = EloSystem()
        assert elo.get_rating("agent_a") == 1200.0

    def test_winner_gains_rating(self):
        elo = EloSystem()
        elo.update("a", "b")
        assert elo.get_rating("a") > 1200.0
        assert elo.get_rating("b") < 1200.0

    def test_elo_convergence(self):
        """Strong agent should converge to higher Elo."""
        elo = EloSystem()
        for _ in range(100):
            elo.update("strong", "weak")
        assert elo.get_rating("strong") > elo.get_rating("weak")

    def test_rankings(self):
        elo = EloSystem()
        for _ in range(50):
            elo.update("best", "mid")
            elo.update("mid", "worst")
        rankings = elo.get_rankings()
        names = [r[0] for r in rankings]
        assert names[0] == "best"


class TestLeague:
    def test_add_agents(self):
        league = League()
        agent = RandomAgent(NUM_ACTIONS, OBS_DIM, seed=0)
        league.add_agent(agent, "random", frozen=True)
        assert "random" in league.agents

    def test_play_match(self):
        league = League()
        a = RandomAgent(NUM_ACTIONS, OBS_DIM, seed=0)
        b = RandomAgent(NUM_ACTIONS, OBS_DIM, seed=1)
        league.add_agent(a, "a")
        league.add_agent(b, "b")
        rewards = league.play_match("a", "b", seed=42)
        assert "player_0" in rewards
        assert "player_1" in rewards

    def test_matchmaking_diversity(self):
        """PFSP should select different opponents."""
        league = League()
        for i in range(5):
            league.add_agent(
                RandomAgent(NUM_ACTIONS, OBS_DIM, seed=i), f"agent_{i}"
            )
        opponents_selected = set()
        for _ in range(50):
            opp = league.select_opponent("agent_0")
            opponents_selected.add(opp)
        # Should have selected at least 2 different opponents
        assert len(opponents_selected) >= 2

    def test_snapshots_frozen(self):
        league = League(snapshot_interval=5)
        agent = RandomAgent(NUM_ACTIONS, OBS_DIM, seed=0)
        league.add_agent(agent, "learner")
        league.add_agent(RandomAgent(NUM_ACTIONS, OBS_DIM, seed=1), "opp")

        # Play some games
        for i in range(6):
            league.play_match("learner", "opp", seed=i)

        if league.should_snapshot():
            snap_id = league.add_snapshot(agent, "learner")
            assert league.agents[snap_id].frozen is True

    def test_elo_tracking_through_matches(self):
        league = League()
        league.add_agent(RuleBasedAgent(NUM_ACTIONS, OBS_DIM, seed=0), "rule_based")
        league.add_agent(RandomAgent(NUM_ACTIONS, OBS_DIM, seed=1), "random")

        for i in range(50):
            league.play_match("rule_based", "random", seed=i)

        rankings = league.get_rankings()
        # Rule-based should generally rank higher
        assert len(rankings) == 2
        # Both should have played games
        assert league.agents["rule_based"].games_played == 50
        assert league.agents["random"].games_played == 50
