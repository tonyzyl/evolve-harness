"""Contract for opaque source strengths and fixed-pool fitness projection."""
import math

import pytest

pytest.importorskip("scipy")

from evolve_harness.league.ratings import fit_ratings, project_scores


def test_connected_fit_counts_draws_and_preserves_player_order():
    sources = ["source-a", "source-b", "source-c"]
    games = [{"players": ["source-a", "source-b"], "score": 1},
             {"players": ["source-b", "source-c"], "score": 1},
             {"players": ["source-a", "source-c"], "score": 0.5}]
    ratings = fit_ratings(iter(sources), iter(games))
    assert ratings["source-a"] > ratings["source-b"] > ratings["source-c"]
    assert sum(ratings.values()) == pytest.approx(0.0, abs=1e-8)
    reversed_games = [{"players": game["players"][::-1], "score": 1 - game["score"]}
                      for game in reversed(games)]
    assert fit_ratings(reversed(sources), reversed_games, initial=ratings) == pytest.approx(ratings)
    assert fit_ratings(["source-a"], []) == {"source-a": 0.0}
    assert fit_ratings(sources[:2], [{"players": sources[:2], "score": 0.5}]) == {
        "source-a": 0.0, "source-b": 0.0}


def test_projection_uses_shared_pool_denominator_including_self():
    ratings = {"strong": math.log(3), "neutral": 0.0, "weak": -math.log(3)}
    scores = project_scores(ratings, iter(["strong", "neutral"]))
    assert scores == pytest.approx({"strong": 0.625, "neutral": 0.375, "weak": 0.175})
    assert scores["strong"] > scores["neutral"] > scores["weak"]
    extreme = {"strong": 1e308, "weak": -1e308}
    for pool in (["strong"], ["weak"]):
        projected = project_scores(extreme, pool)
        assert projected[pool[0]] == 0.5
        assert all(0.0 < value < 1.0 for value in projected.values())
    with pytest.raises(ValueError, match="unique"):
        project_scores(ratings, ["strong", "strong"])


@pytest.mark.parametrize("games", [[], [{"players": ["a", "b"], "score": 1}]])
def test_disconnected_graph_is_not_fitted_using_prior_alone(games):
    with pytest.raises(ValueError, match="connected"):
        fit_ratings(["a", "b", "isolated"], games)
