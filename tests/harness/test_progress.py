"""Progress ledger and final-selection report: arithmetic on small inputs, no campaign or API calls."""
import pytest
from openevolve.database import Program

from evolve_harness.storage import progress
from evolve_harness.storage.records import digest

USAGE = {"reported_cost_usd": 0.0, "cost_status": "not_started"}


def population(*scores):
    return [Program(id=str(index), code=f"x = {index}\n", metrics={"combined_score": score})
            for index, score in enumerate(scores)]


def test_best_so_far_curve_steps_through_batches_and_a_rerun_batch_replaces_rows(tmp_path):
    def record(completed, scores, cost):
        progress.record(tmp_path, population(*scores), completed, {"reported_cost_usd": cost, "cost_status": "complete"})

    record(0, [.1], 0.0)
    record(2, [.1, .3], 1.0)
    record(4, [.3], 2.0)
    record(2, [.1, .25], 1.5)  # a retried batch replaces its row and every later one
    record(4, [.1, .2], 2.5)  # refreshed scores fell; the curve keeps .25
    record(6, [.5], 3.0)
    ledger = progress.rows(tmp_path)
    assert [row["completed_proposals"] for row in ledger] == [0, 2, 4, 6]
    assert [row["best_score"] for row in ledger] == [.1, .25, .2, .5]
    assert ledger[-1]["best_sha256"] == digest("x = 0\n")
    peak_program = population(.5)[0]
    peak_program.metadata.update(evaluation_context={"seeds": [47], "league_key": "2"},
                                 rating_context={"revision": 7, "pool_id": "new-pool"})
    progress.record(tmp_path, [peak_program], 6, {"reported_cost_usd": 3., "cost_status": "complete"})
    summary = progress.summary(tmp_path, 6)
    assert summary["peak_score_context"] == {"seeds": [47], "league_key": "2",
                                             "rating_projection": {"revision": 7, "pool_id": "new-pool"}}
    assert summary["last_known_peak_auc"] == summary["best_so_far_auc"]
    # Proposals 1..6 see .1, .25, .25, .25, .25, .5: a batch's value applies from its commit.
    assert summary["best_so_far_auc"] == pytest.approx(1.6 / 6)
    assert summary["from_proposal"] == 0 and summary["to_proposal"] == 6 and summary["best_score"] == .5
    assert summary["proposals_to_best"] == 6 and summary["cost_to_best_usd"] == 3.0
    assert summary["reported_cost_usd"] == 3.0 and summary["cost_status"] == "complete"
    assert progress.summary(tmp_path / "absent", 6) is None


def test_selection_report_follows_the_in_loop_leader_and_compares_with_the_seed(tmp_path):
    seed = digest("seed\n")
    progress.record(tmp_path, [Program(id="s", code="seed\n", metrics={"combined_score": .2})], 0, USAGE)
    # Sorted by final score. The search's favourite "b" fails on the held-back seeds.
    candidates = [{"code_sha256": "c", "combined_score": .8, "valid": True},
                  {"code_sha256": "a", "combined_score": .5, "valid": True},
                  {"code_sha256": "b", "combined_score": 0.0, "valid": False},
                  {"code_sha256": "d", "combined_score": .4, "valid": True}]
    seed_final = {"code_sha256": seed, "combined_score": .3, "valid": True}
    report = progress.selection_report(candidates, {"a": .9, "b": .95, "c": .6}, seed, seed_final, tmp_path, 0)
    assert [row["in_loop_score"] for row in candidates] == [.6, .9, .95, None]  # "d" was evicted
    assert report["seed"] == {"code_sha256": seed, "finalist": False, "in_loop_score": .2,
                              "in_loop_source": "initialization", "final": seed_final}
    assert report["in_loop_leader"] == {"code_sha256": "b", "final_rank": 3}
    assert report["gain_over_seed"] == pytest.approx({"in_loop": .75, "final": -.3, "retained": -.4, "best_final": .5})
    # A seed still in the population keeps its later score; no positive in-loop gain, no ratio.
    report = progress.selection_report(candidates, {"b": .95, seed: .96}, seed, seed_final, tmp_path, 0)
    assert report["seed"]["in_loop_source"] == "final_population"
    assert report["gain_over_seed"]["in_loop"] == pytest.approx(-.01) and report["gain_over_seed"]["retained"] is None
    # A continuation's ledger starts at its resume point, so the seed's first score is unknown there.
    continuation = tmp_path / "continuation"
    progress.record(continuation, [Program(id="a", code="a\n", metrics={"combined_score": .7})], 3, USAGE)
    report = progress.selection_report(candidates, {"a": .7}, seed, None, continuation, 5)
    assert report["seed"]["in_loop_score"] is None and report["seed"]["final"] is None
    assert report["in_loop_leader"] == {"code_sha256": "a", "final_rank": 2}
    assert report["gain_over_seed"] == {"in_loop": None, "final": None, "retained": None, "best_final": None}
    assert report["progress"]["from_proposal"] == 3 and report["progress"]["best_so_far_auc"] == pytest.approx(.7)
    assert progress.selection_report([], {}, seed, None, continuation, 5)["in_loop_leader"] is None
