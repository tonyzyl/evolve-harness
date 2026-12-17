"""Refresh, elites and checkpoint/continuation integrity without workers or inference."""
import json

import pytest
from openevolve.config import DatabaseConfig
from openevolve.database import Program, ProgramDatabase

from evolve_harness.campaign import elites, runner
from evolve_harness.storage import resume
from evolve_harness.problem import load_problem
from evolve_harness.storage.records import digest, save_json
from harness_offline import INITIAL, SPEC

PROBLEM = load_problem(SPEC)


@pytest.mark.parametrize("preserve_ties", [False, True])
def test_refresh_preserves_islands_lineage_and_migration_clock(tmp_path, preserve_ties):
    database = ProgramDatabase(DatabaseConfig(num_islands=2, archive_size=2,
                               feature_dimensions=["feature_count"], migration_interval=10))
    for pid, parent, generation, island, score in [
        ("a", None, 0, 0, 0.9), ("b", "a", 1, 0, 0.7),
        ("c", "a", 1, 1, 0.8), ("d", "c", 2, 1, 0.6),
    ]:
        database.add(Program(id=pid, code=pid, parent_id=parent, generation=generation,
                             metrics={"combined_score": score, "feature_count": 2, "valid": 1},
                             metadata={"parent_metrics": {"combined_score": 0.99},
                                       "design_rationale": f"Design note for {pid}"},
                             artifacts_json='{"feedback":"old schedule"}'), target_island=island)
    database.island_generations = [9, 8]
    database.last_iteration = 17
    database.current_island = 1
    membership = [set(s) for s in database.islands]
    programs = {p.id: (p, p.parent_id, p.generation, p.iteration_found) for p in database.programs.values()}
    calls = []
    class Evaluator:
        def evaluate(self, code, seeds):
            calls.append(code)
            return {"combined_score": {"a": .2, "b": .95, "c": .1, "d": .8}[code],
                    "feature_count": 2}, {"feedback": "round 43 facts"} if code == "b" else {}
    runner.refresh_population(database, Evaluator(), [43], preserve_ties=preserve_ties)
    assert sorted(calls) == ["a", "b", "c", "d"]
    assert database.islands == membership
    assert (database.current_island, database.last_iteration, database.last_migration_generation) == (1, 17, 0)
    assert database.island_generations == [9, 8]
    assert database.best_program_id == "b" and database.archive == {"b", "d"}
    assert database.island_best_programs == ["b", "d"]
    assert [set(grid.values()) for grid in database.island_feature_maps] == [{"b"}, {"d"}]
    for pid, (original, parent, generation, iteration) in programs.items():
        p = database.programs[pid]
        assert p is original and (p.parent_id, p.generation, p.iteration_found) == (parent, generation, iteration)
        assert p.artifacts_json == ('{"feedback": "round 43 facts"}' if pid == "b" else None)
        assert p.metadata["validation_seeds"] == [43]
        assert p.metadata["design_rationale"] == f"Design note for {pid}"
        if parent:
            assert p.metadata["parent_metrics"] == database.programs[parent].metrics
    assert not database.should_migrate()
    database.increment_island_generation(0)
    assert database.should_migrate()
    database.migrate_programs()
    assert database.last_migration_generation == 10
    calls.clear()
    migrated_membership = [set(s) for s in database.islands]
    surviving_codes = {p.code for p in database.programs.values()}
    runner.refresh_population(database, Evaluator(), [44], preserve_ties=preserve_ties)
    assert sorted(calls) == sorted(surviving_codes)  # identical migrant code evaluated once
    assert database.islands == migrated_membership and database.last_migration_generation == 10
    database.save(str(tmp_path / "population"), iteration=17)
    assert json.loads((tmp_path / "population/metadata.json").read_text())["last_migration_generation"] == 10
    # Revalidate a source migration without perturbing saved feature bins/state.
    frozen_stats = json.loads(json.dumps(database._serialize_feature_stats()))
    frozen_metrics = {p.id: p.metrics.copy() for p in database.programs.values()}
    class Matching:
        def evaluate(self, code, seeds):
            return next(p for p in database.programs.values() if p.code == code).metrics.copy(), {}
    runner.refresh_population(database, Matching(), [44], verify_only=True)
    assert database._serialize_feature_stats() == frozen_stats
    assert {p.id: p.metrics for p in database.programs.values()} == frozen_metrics
    class Mismatching(Matching):
        def evaluate(self, code, seeds):
            metrics, details = super().evaluate(code, seeds)
            metrics["combined_score"] *= .9
            return metrics, details
    with pytest.raises(RuntimeError, match="changed stored fitness"):
        runner.refresh_population(database, Mismatching(), [44], verify_only=True)


def test_refresh_and_final_selection_accept_a_valid_zero_score(tmp_path):
    database = ProgramDatabase(DatabaseConfig(num_islands=1, feature_dimensions=["feature_count"]))
    database.add(Program(id="a", code="a", metrics={"combined_score": .5, "feature_count": 1, "valid": 1}))
    class Worst:
        def evaluate(self, code, seeds):
            return {"combined_score": 0.0, "feature_count": 1}, {}
    runner.refresh_population(database, Worst(), [43])
    assert database.programs["a"].metrics["combined_score"] == 0.0
    assert runner.admit_valid(None, database.programs["a"], None)
    row = runner.score_final_candidate(Worst(), digest("a"), "a", [100042], tmp_path)
    assert row["valid"] is True and row["combined_score"] == 0.0
    assert not (tmp_path / "final_selection").exists()


def test_partial_elite_refresh_caps_deduplicates_and_keeps_stale_parents():
    config = runner.make_config(42, problem=PROBLEM, num_islands=3, max_elites_per_island=2, refresh_elites_per_island=1)
    assert "last-known fitness" in config.prompt.system_message
    with pytest.raises(ValueError):
        runner.make_config(42, problem=PROBLEM, max_elites_per_island=2, refresh_elites_per_island=3)
    db = ProgramDatabase(config.database, population_strategy=elites.strategy(runner.admit_evaluated, 2))
    for island in range(3):
        for j in range(3):
            code = "shared" if island < 2 and j == 0 else f"code-{island}-{j}"
            p = Program(id=f"{island}-{j}", code=code,
                        metrics={"valid": 1, "combined_score": .9 - .1 * j, "feature_count": j + 1},
                        metadata={"validation_seeds": [42], "island": island})
            db.programs[p.id] = p
            db.islands[island].add(p.id)
    db.island_generations = [7, 8, 9]
    members = [set(s) for s in db.islands]
    calls = []
    class Evaluator:
        def evaluate(self, code, seeds):
            calls.append(code)
            return {"combined_score": .4, "feature_count": 1}, {}
    runner.refresh_population(db, Evaluator(), [43], refresh_limit=1, fitness_epoch=1)
    assert set(calls) == {"shared", "code-2-0"} and len(calls) == 2
    assert db.islands == members and db.island_generations == [7, 8, 9]
    assert db.programs["0-0"].metrics["fitness_is_stale"] == 0
    assert db.programs["1-0"].metadata["validation_seeds"] == [43]
    assert db.programs["2-1"].metrics["combined_score"] == .8
    assert db.programs["2-1"].metrics["fitness_is_stale"] == 1
    assert db.programs["2-1"].metrics["fitness_epoch"] == 0
    assert runner.admit_valid(None, db.programs["2-1"], None)  # remains parent eligible
    verified = []
    class Verify:
        def evaluate(self, code, seeds):
            verified.append(tuple(seeds))
            p = next(p for p in db.programs.values() if p.code == code and p.metadata["validation_seeds"] == list(seeds))
            return {k: p.metrics[k] for k in ("combined_score", "feature_count")}, {}
    runner.refresh_population(db, Verify(), [43], verify_only=True)
    assert set(verified) == {(42,), (43,)}  # verify stale scores on their OWN schedules
    elites.rebuild_archive(db, 2)
    assert all(len(db.archive & ids) <= 2 for ids in db.islands)
    assert len(elites.final_sources(db, 2)) <= 6


def test_iid_elites_replace_only_a_worse_score_and_keep_ties_through_rebuild():
    config = runner.make_config(42, problem=PROBLEM, num_islands=2, max_elites_per_island=2,
                                validation_mode="iid")
    db = ProgramDatabase(config.database, population_strategy=elites.strategy(runner.admit_evaluated, 2,
                                                                              strict_improvement=True))

    def add(pid, score, island=0):
        db.add(Program(id=pid, code=pid, metrics={"valid": 1, "combined_score": score, "feature_count": 1},
                       metadata={"validation_seeds": [42 + len(db.programs)]}), target_island=island)
        elites.rebuild_archive(db, 2, preserve_ties=True)

    add("best", .8)
    add("incumbent", .5)
    add("other-island", .4, island=1)
    add("tie", .5)
    assert db.archive == {"best", "incumbent", "other-island"}
    add("better", .6)
    assert db.archive == {"best", "better", "other-island"}
    add("another-tie", .6)
    assert db.archive == {"best", "better", "other-island"}
    assert set(elites.final_sources(db, 2, preserve_ties=True).values()) == {"best", "better", "other-island"}
    assert db.programs["best"].metrics["combined_score"] == .8


def test_checkpoint_integrity_locks_and_informational_code_provenance(tmp_path):
    parent = tmp_path / "parent"
    manifest = {"code_provenance": {"evolve_harness/campaign/runner.py": "before"}, "rotation_seeds": [42, 43],
                "session_id": "test-campaign", "iterations_per_epoch": 3, "shortlist_per_epoch": 1,
                "evolution_proposals": 6, "problem_settings": {"toy_points": 120}}
    save_json(parent / "manifest.json", manifest)
    save_json(parent / "status.json", {"stage": "failed", "completed_proposals": 3})
    config = runner.make_config(42, problem=PROBLEM, num_islands=3, population_size=36)
    database = ProgramDatabase(config.database)
    for i in range(3):
        database.add(Program(id=str(i), code=INITIAL + f"\n# version{i}",
                             metrics={"valid": 1, "combined_score": .4 + i / 10, "feature_count": i + 1},
                             metadata={"validation_seeds": [43]}), target_island=i)
        database.increment_island_generation(i)
    database.last_iteration = 3
    current = {**manifest, "code_provenance": {"evolve_harness/campaign/runner.py": "after"}}
    with pytest.raises(ValueError, match="checkpoint pointer"):
        resume.prepare(parent, current, ["evolve_harness/campaign/runner.py"])
    resume.save_checkpoint(parent, database, {digest(INITIAL): INITIAL}, INITIAL, 3, 43)
    with resume.continuation_lock(parent):
        with pytest.raises(ValueError, match="active"):
            with resume.continuation_lock(parent):
                pass
    restored = resume.prepare(parent, current)
    assert restored["lineage"]["changed_implementation"] == {
        "evolve_harness/campaign/runner.py": {"previous": "before", "current": "after"}}
    assert restored["completed_proposals"] == 3 and restored["validation_seed"] == 43
    loaded = resume.load_database(restored, config, runner.admit_evaluated)
    assert loaded.islands == database.islands and loaded.island_generations == database.island_generations
    assert loaded.island_feature_maps == database.island_feature_maps
    with pytest.raises(ValueError, match="problem_settings"):
        resume.prepare(parent, {**current, "problem_settings": {"toy_points": 180}}, ["evolve_harness/campaign/runner.py"])
    # A process may die after checkpoint publication but before status catches up.
    save_json(parent / "status.json", {"stage": "failed", "completed_proposals": 2})
    assert resume.prepare(parent, current, ["evolve_harness/campaign/runner.py"])["completed_proposals"] == 3
    assert not (parent / resume.ACTIVE_LOCK).exists()  # probing never alters the ancestor
    with resume.active_run(parent):
        with pytest.raises(ValueError, match="stopped"):
            resume.prepare(parent, current, ["evolve_harness/campaign/runner.py"])
        with pytest.raises(ValueError, match="already active"):
            with resume.active_run(parent):
                pass
    path = next(restored["database"].glob("programs/*.json"))
    resume.save_checkpoint(parent, database, {digest(INITIAL): INITIAL}, INITIAL, 3, 43)
    new_path = resume.prepare(parent, current)["database"] / "programs" / path.name
    assert path.samefile(new_path) and not path.stat().st_mode & 0o222
    # Replacing a sealed entry must still be detected; the older rollback stays intact.
    old = path.read_bytes()
    new_path.unlink()
    new_path.write_bytes(old + b" ")
    with pytest.raises(ValueError, match="hash mismatch"):
        resume.prepare(parent, current, ["evolve_harness/campaign/runner.py"])
    assert path.read_bytes() == old
