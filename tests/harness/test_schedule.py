"""Small contracts for independent evaluation clocks; no evaluator or inference."""
from types import SimpleNamespace

import pytest

from evolve_harness.campaign.schedule import Schedule, from_manifest, resolve


def test_independent_clocks_barriers_and_legacy_normalization():
    args = SimpleNamespace(iterations=7, validation_seed_interval=2, rescore_on="league",
                           league_refresh_interval=4, explicit_options={"--iterations"})
    schedule = resolve(args, league=True)
    assert schedule.batch(1, 3) == [1, 2, 3]  # a validation change alone is not a barrier
    assert schedule.batch(4, 3) == [4]  # stop before changing the opponent population
    assert schedule.batch(5, 3) == [5, 6, 7]
    assert schedule.context(1)["seeds"] == schedule.context(2)["seeds"] == [43]
    assert schedule.context(3)["seeds"] == [44] and schedule.context(3)["league_key"] == "0"
    assert not schedule.needs_rescore(schedule.context(2), schedule.context(3))
    assert schedule.needs_rescore(schedule.context(4), schedule.context(5))
    both = Schedule(**{**schedule.to_dict(), "rescore_on": "both"})
    assert both.batch(1, 3) == [1, 2] and both.batch(3, 3) == [3, 4]
    assert both.needs_rescore(both.context(2), both.context(3))
    assert from_manifest({"evaluation_schedule": schedule.to_dict()}) == schedule
    legacy = from_manifest({"rotation_seeds": [42, 43], "iterations_per_epoch": 3})
    assert [legacy.context(i)["seeds"] for i in range(1, 7)] == [[42]] * 3 + [[43]] * 3
    iid = from_manifest({"rotation_seeds": [42, 43], "iterations_per_epoch": 3, "validation_mode": "iid"})
    assert iid.batch(3, 3) == [3, 4, 5]
    assert [iid.context(i)["seeds"] for i in range(1, 7)] == [[seed] for seed in range(43, 49)]
    assert iid.rescore_on == "none" and iid.archive_ties == "incumbent"
    args.explicit_options.add("--epochs")
    with pytest.raises(ValueError, match="not both"):
        resolve(args, league=True)
