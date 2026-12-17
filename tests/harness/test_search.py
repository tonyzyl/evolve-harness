"""End-to-end toy campaigns: real OpenEvolve workers and sandbox, offline LLM, no API calls."""
import asyncio
from dataclasses import replace
from functools import partial
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import signal

import pytest
from openevolve import OpenEvolve
from openevolve.database import Program
from openevolve.population import PopulationStrategy

from evolve_harness.campaign import batch, cli, runner
from evolve_harness.llm.config import DEFAULT_CONFIG, PROFILE_FILE
from evolve_harness.problem import load_problem
from evolve_harness.storage import progress, resume
from evolve_harness.storage.journal import controller_logs, record_generations
from evolve_harness.storage.records import digest, save_json, sha256
from harness_offline import INITIAL, SPEC, OfflineDrawsLLM, OfflineLLM, offline_config

TOY = ["--toy-points", "120", "--toy-workers", "2"]


def run(monkeypatch, *argv):
    monkeypatch.setattr(runner, "load_llm_config", offline_config)
    cli.main(["--problem", SPEC, *TOY, *argv])


def test_dry_run_previews_problem_settings_without_credentials(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OR_KEY", raising=False)
    cli.main(["--problem", SPEC, "--output", str(tmp_path / "run"), "--toy-points", "90"])
    preview = json.loads(capsys.readouterr().out)
    assert preview["mode"].startswith("dry-run") and preview["feedback_max_bytes"] == 12_000
    assert preview["problem_settings"] == {"toy_points": 90, "toy_workers": 2}
    assert preview["problem_description"]["development_points"] == 72
    assert preview["llm_models"] == ["openai/gpt-6-luna"] and preview["llm_provider"]["zdr"] is True
    assert preview["native_final_evaluations_max"] == 10  # two starts plus four leaders in each of two rounds
    assert preview["rotation_seeds"] == [42, 43] and preview["final_selection_seeds"] == [100042, 100043, 100044]
    assert preview["per_island_initialization"] is True and "the first alone, then the rest at once" in preview["initialization"]
    assert not (tmp_path / "run").exists()
    parser, options = cli.build_parser(load_problem(SPEC))
    assert options == {"toy_points": "--toy-points", "toy_workers": "--toy-workers"}
    assert "--toy-points" in parser.format_help()
    assert cli.llm_profile("sol") == DEFAULT_CONFIG.with_name("sol.yaml")
    assert cli.llm_profile("custom/sol.yaml") == Path("custom/sol.yaml")
    cli.main(["--problem", SPEC, "--output", str(tmp_path / "run"), "--llm-config", "deepseek"])
    assert json.loads(capsys.readouterr().out)["llm_models"] == ["deepseek/deepseek-v4.1-flash-1017"]


def test_compact_full_rewrites_survive_worker_retries(tmp_path, monkeypatch):
    profile = tmp_path / "rewrite.yaml"
    profile.write_text(DEFAULT_CONFIG.read_text() + "\nfull_rewrite_probability: 1.0\n")
    output = tmp_path / "run"
    run(monkeypatch, "--output", str(output), "--run", "--iterations", "2", "--llm-config", str(profile))
    assert json.loads((output / "manifest.json").read_text())["full_rewrite_probability"] == 1
    assert json.loads((output / "status.json").read_text())["stage"] == "complete"
    traces = [json.loads(p.read_text().splitlines()[0]) for p in output.glob("epoch_*/proposal_*/evolution_trace.jsonl")]
    assert len(traces) == 2 and all(t["metadata"]["evolution_mode"] == "full_rewrite" for t in traces)
    requests = [json.loads(p.read_text())["messages"] for p in output.glob("epoch_*/proposal_*/generations/*/request.json")]
    assert sorted(map(len, requests)) == [1, 1, 3]
    assert all(m[0]["content"].count(INITIAL) == 1 and "# Response Format\nReturn the complete replacement" in m[0]["content"]
               for m in requests)
    retry = next(m for m in requests if len(m) == 3)
    assert "```python" in retry[1]["content"] and "rejected without evaluation" in retry[2]["content"]


def test_toy_campaign_selects_assesses_once_and_records_prompts(tmp_path, monkeypatch):
    output = tmp_path / "runs" / "toy"
    run(monkeypatch, "--output", str(output), "--run", "--epochs", "2", "--iterations-per-epoch", "2",
        "--num-islands", "2", "--population-size", "8", "--max-elites-per-island", "2",
        "--rationale-inclusion-probability", "1")
    status = json.loads((output / "status.json").read_text())
    assert status["stage"] == "complete" and status["completed_proposals"] == 4
    selection = json.loads((output / "selection.json").read_text())
    assert selection["kind"] == "candidate" and selection["combined_score"] > .5
    assert not selection["outer_evaluated"] and selection["reference_label"] == "x_only"
    assert "x * x" in (output / "selected_policy.py").read_text()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["problem"] == SPEC and manifest["problem_settings"] == {"toy_points": 120, "toy_workers": 2}
    assert manifest["archive_dimensions"] == {"feature_count": 8} and manifest["max_source_bytes"] == 16000
    assert manifest["session_id"].startswith("toy-")
    assert {"toy_problem/problem.py", "evolve_harness/campaign/runner.py", "openevolve/prompt/sampler.py"} <= set(manifest["code_provenance"])
    # Each island drew its own start; the offline model always writes INITIAL, so island 1 shares island 0's evaluation.
    assert manifest["per_island_initialization"] is True
    assert json.loads((output / "initialization/island_0/result_1.json").read_text())["valid"]
    assert json.loads((output / "initialization/island_1/result_1.json").read_text())["duplicate_of"] == "island_0"
    assert (output / "initialization/initial_policy.py").read_text() == INITIAL
    requests = [json.loads(path.read_text())
                for path in sorted(output.glob("epoch_*/proposal_*/generations/*/request.json"))]
    # One opening request per proposal; a reply that repeats an existing program adds a regeneration.
    assert sum(len(request["messages"]) == 1 for request in requests) == 4
    first = requests[0]["messages"][0]["content"]
    assert first.count(INITIAL.strip()) == 1 and "<design_rationale>" in first
    assert "already in the population, is rejected without evaluation" in first
    assert "Archive coordinates (diversity cells, not penalties): feature_count=1" in first
    assert "Start from the raw input only." in first  # p=1 shows the parent's note
    assert requests[0]["system"].startswith("Evolve a deterministic feature program")
    # The second island starts from the same initial program, so its first reply repeats proposal 1's child.
    assert any(len(request["messages"]) == 3 for request in requests)
    sources = [json.loads(path.read_text())["code"] for path in (output / "epoch_1/population_end/programs").glob("*.json")]
    # Only the initial program, which seeds both islands, may appear twice.
    assert {code for code in sources if sources.count(code) > 1} <= {INITIAL}
    assert manifest["duplicate_regenerations"] == 1
    assert all(json.loads(p.read_text())["problem"] == SPEC for p in output.glob("epoch_*/proposal_*/context.json"))
    assert json.loads((output / "api_cost_summary.json").read_text())["cost_status"] == "not_started"
    rows = json.loads((output / "progress.json").read_text())["rows"]
    assert [row["completed_proposals"] for row in rows] == [0, 1, 2, 3, 4]
    assert rows[0]["best_sha256"] == digest(INITIAL) and rows[0]["cost_status"] == "not_started"
    report = selection["search_diagnostics"]
    seed = report["seed"]
    assert seed["code_sha256"] == digest(INITIAL) and seed["final"]["valid"]
    assert seed["finalist"] == any(row["code_sha256"] == seed["code_sha256"] for row in selection["candidates"])
    assert all(row["in_loop_score"] is not None for row in selection["candidates"])
    leader = max(selection["candidates"], key=lambda row: (row["in_loop_score"], row["code_sha256"]))
    assert report["in_loop_leader"] == {"code_sha256": leader["code_sha256"],
                                        "final_rank": selection["candidates"].index(leader) + 1}
    gain = report["gain_over_seed"]
    assert gain["final"] == pytest.approx(leader["combined_score"] - seed["final"]["combined_score"])
    assert gain["best_final"] == pytest.approx(selection["combined_score"] - seed["final"]["combined_score"])
    assert report["progress"]["from_proposal"] == 0 and 0 <= report["progress"]["best_so_far_auc"] <= 1
    # The seed is scored once more on the final seeds only when it is not already a finalist.
    phases = [json.loads(path.read_text())["phase"] for path in output.glob("evaluation_attempts/*/request.json")]
    assert phases.count("final_selection") == len(selection["candidates"]) + (not seed["finalist"])
    cli.main(["--problem", SPEC, "--output", str(output), "--assess"])
    assessment = json.loads((output / "outer_assessment.json").read_text())
    assert assessment["not_search_feedback"] and assessment["kind"] == "candidate"
    assert assessment["test_rmse"] < assessment["reference_test_rmse"]
    with pytest.raises(FileExistsError):
        cli.main(["--problem", SPEC, "--output", str(output), "--assess"])
    with pytest.raises(FileExistsError):  # never overwrite or duplicate a run directory
        run(monkeypatch, "--output", str(output), "--run")


def test_rejected_launch_leaves_no_output_directory(tmp_path, monkeypatch):
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="Parallel proposals"):
        run(monkeypatch, "--output", str(output), "--run", "--iterations", "4", "--parallel-proposals", "3")
    assert not output.exists()  # the corrected command can reuse this path


def test_final_candidate_faults_are_private_rejections_not_infrastructure_scores(tmp_path, monkeypatch):
    from evolve_harness.problem import InvalidCandidate
    from evolve_harness.storage.records import digest

    secret = "offline-secret-token"
    monkeypatch.setenv("OPENROUTER_API_KEY", secret)

    class Evaluator:
        def evaluate(self, code, seeds):
            if code == "invalid":
                raise InvalidCandidate("resource limit", stage="isolated_execution",
                                       details={"returncode": -9, "nested": {"token": secret}}, worker_output=secret)
            if code == "infrastructure":
                raise RuntimeError("server unavailable")
            return {"combined_score": .6}, {"evaluation": "valid-evidence"}

    def score(code):
        return runner.score_final_candidate(Evaluator(), digest(code), code, [100042], tmp_path)

    results = batch.ordered_map(score, ["invalid", "valid"], 2)
    assert [row["valid"] for row in results] == [False, True]
    assert results[0]["combined_score"] == 0 and secret not in json.dumps(results)
    directory = tmp_path / results[0]["failure_record"]
    assert json.loads((directory / "failure.json").read_text())["details"] == {
        "returncode": -9, "nested": {"token": "[REDACTED]"}}
    assert (directory / "worker.log").read_text() == "[REDACTED]"
    with pytest.raises(RuntimeError, match="server unavailable"):
        score("infrastructure")
    assert (tmp_path / "final_selection" / digest("infrastructure") / "failure/failure.json").exists()


def test_all_invalid_finalists_produce_no_winner_or_assessment(tmp_path, monkeypatch):
    from evolve_harness.problem import InvalidCandidate

    problem = load_problem(SPEC)
    class InvalidFinal:
        def evaluate(self, code, seeds):
            raise InvalidCandidate("final candidate exceeded its limit", stage="isolated_execution")
    monkeypatch.setattr(problem, "reference_score", None)
    monkeypatch.setattr(problem, "make_final_evaluator", lambda *args: InvalidFinal())
    output = tmp_path / "all-invalid"
    run(monkeypatch, "--output", str(output), "--run", "--epochs", "1", "--iterations-per-epoch", "2",
        "--num-islands", "2", "--population-size", "8", "--max-elites-per-island", "2")
    assert json.loads((output / "status.json").read_text())["stage"] == "complete"
    selection = json.loads((output / "selection.json").read_text())
    assert selection["kind"] == "none" and selection["combined_score"] is None
    assert selection["candidates"] and not any(row["valid"] for row in selection["candidates"])
    assert not (output / "selected_policy.py").exists()
    with pytest.raises(ValueError, match="No valid candidate"):
        runner.assess(output)
    assert not (output / "outer_assessment_started.json").exists()


def test_backbone_upgrade_is_opt_in_and_keeps_other_dependencies_pinned():
    previous = {"openevolve": "0.4.0", "numpy": "pinned"}
    current = {**previous, "openevolve": "0.4.1"}
    with pytest.raises(ValueError, match="accept-backbone-upgrade"):
        resume._backbone_upgrade(previous, current, False)
    assert resume._backbone_upgrade(previous, current, True) == {"previous": "0.4.0", "current": "0.4.1"}
    assert resume._backbone_upgrade(current, current, False) is None
    for other in ({**current, "numpy": "changed"}, {**current, "openevolve": "0.5.0"}):
        with pytest.raises(ValueError, match="versions"):
            resume._backbone_upgrade(previous, other, True)


def test_pause_then_resume_continues_one_campaign(tmp_path, monkeypatch):
    parent, child = tmp_path / "runs" / "parent", tmp_path / "runs" / "child"
    original = runner.run_batch
    profile = tmp_path / "profile.yaml"
    profile.write_text(DEFAULT_CONFIG.read_text() + "\n# private comment excluded from snapshot\n")

    async def pause_after_first(launches, *, timeout):
        profile.unlink(missing_ok=True)  # already captured; future proposals, resume and assessment must still work
        await original(launches, timeout=timeout)
        if not (parent / "pause_requested.json").exists() and not list(parent.glob("source/pause_requested.json")):
            save_json(parent / "pause_requested.json", {"reason": "offline cooperative pause"})
    monkeypatch.setattr(runner, "run_batch", pause_after_first)
    run(monkeypatch, "--output", str(parent), "--run", "--epochs", "2", "--iterations-per-epoch", "2",
        "--feedback-max-bytes", "12000", "--llm-config", str(profile))
    status = json.loads((parent / "status.json").read_text())
    assert status["stage"] == "paused" and status["completed_proposals"] == 1
    assert not (parent / "selection.json").exists()
    assert "private comment" not in (parent / PROFILE_FILE).read_text()
    with resume.continuation_lock(parent):
        mutable = [parent / name for name in ("status.json", "api_cost_summary.json", "checkpoint.json")]
        before = [p.read_bytes() for p in mutable]
        with pytest.raises(ValueError, match="continuation.*active"):
            run(monkeypatch, "--output", str(parent), "--resume-from", str(parent), "--resume-in-place", "--run")
        assert [p.read_bytes() for p in mutable] == before
    monkeypatch.setattr(runner, "run_batch", original)
    with pytest.raises(ValueError, match="retain --toy-points"):
        cli.main(["--problem", SPEC, "--toy-points", "180", "--output", str(child), "--resume-from", str(parent)])
    with pytest.raises(ValueError, match="retain --epochs"):
        run(monkeypatch, "--output", str(child), "--resume-from", str(parent), "--epochs", "3")
    with pytest.raises(ValueError, match="retain --feedback-max-bytes"):
        run(monkeypatch, "--output", str(child), "--resume-from", str(parent), "--feedback-max-bytes", "4000")
    with pytest.raises(ValueError, match="retain --duplicate-regenerations"):
        run(monkeypatch, "--output", str(child), "--resume-from", str(parent), "--duplicate-regenerations", "0")
    frozen = {str(p.relative_to(parent)): p.read_bytes() for p in parent.rglob("*") if p.is_file()}
    changed_protocol = {**json.loads((parent / "manifest.json").read_text()),
                        "execution_protocol": {"cumulative_wall_seconds": 30}}
    with pytest.raises(ValueError, match="accept-protocol-change"):
        resume.prepare(parent, changed_protocol)
    accepted = resume.prepare(parent, changed_protocol, accept_protocol_change=True)
    assert accepted["lineage"]["protocol_changes"]["execution_protocol"] == {
        "previous": None, "current": {"cumulative_wall_seconds": 30}}
    assert frozen == {str(p.relative_to(parent)): p.read_bytes() for p in parent.rglob("*") if p.is_file()}
    provenance = runner.provenance
    monkeypatch.setattr(runner, "provenance", lambda problem: {**provenance(problem), "source-drift-test.py": "changed"})
    refresh = runner.refresh_population

    def scheduled_refresh(*args, **kwargs):
        assert not kwargs.get("verify_only"), "Source drift must not trigger strict stored-fitness verification"
        return refresh(*args, **kwargs)

    monkeypatch.setattr(runner, "refresh_population", scheduled_refresh)
    run(monkeypatch, "--output", str(child), "--resume-from", str(parent), "--run")
    manifest = json.loads((child / "manifest.json").read_text())
    assert manifest["continuation"]["completed_proposals"] == 1
    assert manifest["continuation"]["changed_implementation"]["source-drift-test.py"] == {
        "previous": None, "current": "changed"}
    assert manifest["session_id"] == json.loads((parent / "manifest.json").read_text())["session_id"]
    assert manifest["feedback_max_bytes"] == 12_000
    for directory in (parent, child):
        assert all(json.loads(path.read_text())["feedback_max_bytes"] == 12_000
                   for path in directory.glob("epoch_*/proposal_*/context.json"))
    assert json.loads((child / "status.json").read_text())["stage"] == "complete"
    assert (child / "selection.json").exists() and not list((child / "initialization").glob("attempt_*"))
    assert [row["completed_proposals"] for row in json.loads((parent / "progress.json").read_text())["rows"]] == [0, 1]
    covered = json.loads((child / "selection.json").read_text())["search_diagnostics"]["progress"]
    assert covered["from_proposal"] == 1 and covered["to_proposal"] == 4
    assert frozen == {str(p.relative_to(parent)): p.read_bytes() for p in parent.rglob("*") if p.is_file()}
    resume.verify_lineage(manifest)
    snapshot = child / PROFILE_FILE
    payload = snapshot.read_bytes()
    snapshot.write_bytes(payload + b" ")
    with pytest.raises(ValueError, match="Frozen LLM configuration changed"):
        runner.assess(child)
    snapshot.write_bytes(payload)
    runner.assess(child)  # the originally supplied path no longer exists


def test_batched_campaign_keeps_per_proposal_records(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="Parallel proposals"):
        run(monkeypatch, "--output", str(tmp_path / "bad"), "--parallel-proposals", "3", "--num-islands", "2")
    output = tmp_path / "runs" / "toy"
    run(monkeypatch, "--output", str(output), "--run", "--epochs", "2", "--iterations-per-epoch", "3",
        "--num-islands", "2", "--parallel-proposals", "2", "--max-elites-per-island", "2", "--no-per-island-initialization")
    assert json.loads((output / "status.json").read_text())["completed_proposals"] == 6
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["per_island_initialization"] is False and manifest["initialization"].startswith("LM-generated from")
    assert json.loads((output / "initialization/result_1.json").read_text())["valid"]
    assert not list((output / "initialization").glob("island_*"))
    assert manifest["parallel_proposals"] == 2 and manifest["scheduling"].startswith("Batches of up to 2")
    assert sorted(p.name for p in output.glob("epoch_*/proposal_*")) == [f"proposal_{i:03d}" for i in range(1, 7)]
    assert json.loads((output / "selection.json").read_text())["kind"] == "candidate"


@pytest.mark.parametrize("explicit", [False, True])
def test_iid_parallel_draws_keep_original_scores_and_resume_without_rescoring(tmp_path, monkeypatch, explicit):
    parent, child = tmp_path / "parent", tmp_path / "child"
    batches = []
    original, initialize = runner.run_batch, runner.initialize

    async def initial_with_feedback(*args, **kwargs):
        return [replace(start, artifacts={**start.artifacts, "feedback": "Initial-draw observation facts."})
                for start in await initialize(*args, **kwargs)]

    monkeypatch.setattr(runner, "initialize", initial_with_feedback)

    def no_refresh(*args, **kwargs):
        pytest.fail("IID mode must not re-score retained programs")

    async def pause_after_batch(launches, *, timeout):
        batches.append(len(launches))
        await original(launches, timeout=timeout)
        save_json(parent / "pause_requested.json", {"reason": "offline batch pause"})

    monkeypatch.setattr(runner, "refresh_population", no_refresh)
    monkeypatch.setattr(runner, "run_batch", pause_after_batch)
    scheduling = (["--iterations", "6", "--validation-seed-interval", "1", "--rescore-on", "none"] if explicit
                  else ["--validation-mode", "iid", "--epochs", "3", "--iterations-per-epoch", "2"])
    run(monkeypatch, "--output", str(parent), "--run", *scheduling, "--num-islands", "3",
        "--parallel-proposals", "3", "--population-size", "12", "--max-elites-per-island", "2")
    assert batches == [3]  # An IID batch can cross the old two-slot budget boundary.
    assert json.loads((parent / "status.json").read_text())["completed_proposals"] == 3
    manifest = json.loads((parent / "manifest.json").read_text())
    assert manifest["proposal_seeds"] == list(range(43, 49))
    assert manifest["validation_seed_interval"] == 1 and manifest["refresh_elites_per_island"] is None
    assert manifest["evaluation_schedule"]["archive_ties"] == "incumbent"
    assert manifest["per_island_initialization"] is True
    with pytest.raises(ValueError, match="retain --per-island-initialization"):
        run(monkeypatch, "--output", str(child), "--resume-from", str(parent), "--no-per-island-initialization")
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    save_json(legacy / "manifest.json", {key: value for key, value in manifest.items() if key != "per_island_initialization"})
    parser, options = cli.build_parser(load_problem(SPEC))
    args = parser.parse_args(["--problem", SPEC, "--output", str(child), "--resume-from", str(legacy)])
    args.explicit_options, args.problem_options = set(), options
    resume.inherit_settings(args)
    assert args.per_island_initialization is False  # a campaign from before per-island starts had one shared start
    saved = resume.prepare(parent, manifest)
    before = {p.stem: json.loads(p.read_text()) for p in (saved["database"] / "programs").glob("*.json")}
    with pytest.raises(ValueError, match="retain --validation-mode|explicit schedule"):
        run(monkeypatch, "--output", str(child), "--resume-from", str(parent), "--validation-mode", "round")
    if explicit:
        with pytest.raises(ValueError, match="retain --iterations"):
            run(monkeypatch, "--output", str(child), "--resume-from", str(parent), "--iterations", "7")

    async def finish_batch(launches, *, timeout):
        batches.append(len(launches))
        await original(launches, timeout=timeout)

    monkeypatch.setattr(runner, "run_batch", finish_batch)
    run(monkeypatch, "--output", str(child), "--resume-from", str(parent), "--run")
    assert batches == [3, 3]
    assert json.loads((child / "status.json").read_text())["stage"] == "complete"
    assert json.loads((child / "manifest.json").read_text())["per_island_initialization"] is True
    assert not list((child / "initialization").glob("attempt_*"))
    contexts = sorted([*parent.glob("epoch_*/proposal_*/context.json"), *child.glob("epoch_*/proposal_*/context.json")],
                      key=lambda p: p.parent.name)
    assert [json.loads(p.read_text())["seeds"] for p in contexts] == [[seed] for seed in range(43, 49)]
    for index, path in enumerate(contexts, 1):
        assert json.loads(path.read_text())["fitness_epoch"] == index
    after = {p.stem: json.loads(p.read_text()) for p in (child / "epoch_0/population_end/programs").glob("*.json")}
    retained = before.keys() & after.keys()
    assert any(before[key]["artifacts_json"] for key in retained)
    for key in retained:
        assert before[key]["metrics"] == after[key]["metrics"]
        assert before[key]["artifacts_json"] == after[key]["artifacts_json"]
    for program in after.values():
        draw = program["metrics"]["fitness_epoch"]
        assert program["metadata"]["validation_seeds"] == [42 + draw]
        assert program["metrics"]["fitness_is_stale"] == 0
    evidence = [json.loads(p.read_text()) for root in (parent, child) for p in root.glob("evidence/*/result.json")]
    assert sorted(row["seeds"][0] for row in evidence if len(row["seeds"]) == 1) == list(range(42, 49))
    assert all(row["seeds"] == [100042, 100043, 100044] for row in evidence if len(row["seeds"]) > 1)
    request = next(child.glob("epoch_*/proposal_*/generations/*/request.json"))
    assert "assuming iid" in json.loads(request.read_text())["system"].lower()
    attempts = [json.loads(p.read_text()) for p in child.glob("evaluation_attempts/*/request.json")]
    assert sum(row["phase"] == "initialization" for row in attempts) == 1  # inherited, not rerun
    assert sum(row["phase"] == "proposal" for row in attempts) == 6
    assert not any(row["phase"] == "refresh" for row in attempts)
    assert {row["context"]["seeds"][0] for row in attempts if row["phase"] == "proposal"} == set(range(43, 49))


def test_assessment_checks_artifacts_but_records_source_drift_without_blocking(tmp_path, monkeypatch):
    problem = load_problem(SPEC)
    settings = {"toy_points": 120, "toy_workers": 2}
    save_json(tmp_path / "manifest.json", {
        "problem": SPEC, "problem_settings": settings, "problem_description": problem.describe(settings, []),
        "problem_provenance": problem.provenance(settings), "code_provenance": runner.provenance(problem),
        "llm_config": str(DEFAULT_CONFIG), "llm_config_sha256": sha256(DEFAULT_CONFIG)})
    save_json(tmp_path / "selection.json", {"kind": "reference", "manifest_sha256": sha256(tmp_path / "manifest.json")})
    manifest_path = tmp_path / "manifest.json"
    original_manifest = manifest_path.read_text()
    manifest_path.write_text(original_manifest + " ")
    with pytest.raises(ValueError, match="Frozen manifest"):
        runner.assess(tmp_path)
    assert not (tmp_path / "outer_assessment_started.json").exists()
    manifest_path.write_text(original_manifest)
    before = json.loads(original_manifest)["code_provenance"]
    after = {**before, "evolve_harness/campaign/runner.py": "changed"}
    monkeypatch.setattr(runner, "provenance", lambda problem: after)
    runner.assess(tmp_path)
    result = json.loads((tmp_path / "outer_assessment.json").read_text())
    assert result["kind"] == "reference" and result["not_search_feedback"]
    assert result["code_provenance"] == after
    assert result["changed_implementation"] == {
        "evolve_harness/campaign/runner.py": {"previous": before["evolve_harness/campaign/runner.py"], "current": "changed"}}
    started = json.loads((tmp_path / "outer_assessment_started.json").read_text())
    assert started["code_provenance"] == after and started["changed_implementation"] == result["changed_implementation"]
    with pytest.raises(FileExistsError):
        runner.assess(tmp_path)


def proposal_controller(tmp_path, evaluator_source, model, *, generations=False):
    evaluator = tmp_path / "evaluator.py"
    evaluator.write_text(evaluator_source)
    initial = tmp_path / "initial.py"
    initial.write_text(INITIAL)
    config = runner.make_config(42, problem=load_problem(SPEC))
    for item in config.llm.models + config.llm.evaluator_models:
        item.init_client = OfflineLLM
        item.name = model
    if generations:
        record_generations(config, tmp_path / "proposal" / "generations")
    controller = OpenEvolve(str(initial), str(evaluator), config, output_dir=str(tmp_path / "proposal"),
                                   population_strategy=PopulationStrategy(admit=runner.admit_evaluated),
                                   island_selector=runner.sequential_island)
    controller.database.add(Program(id="seed", code=INITIAL,
                                    metrics={"valid": 1, "combined_score": .4, "feature_count": 1}))
    controller.database.last_iteration = 1
    return controller


def test_batch_applies_results_in_proposal_order(tmp_path):
    # The first proposal's evaluation is slower; its child still enters the population first.
    slow = 'import time\n\n\ndef evaluate(path):\n    time.sleep(2)\n    return {"valid": 1.0, "combined_score": .6, "feature_count": 1.0}\n'
    fast = 'def evaluate(path):\n    return {"valid": 1.0, "combined_score": .7, "feature_count": 1.0}\n'
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    with controller_logs():
        first = proposal_controller(tmp_path / "a", slow, "offline")
        database = first.database
        get = database.get
        # Simulate the parent's post-admission lookup disappearing. Both prompts
        # still use the frozen batch-start parent; tracing must use that snapshot.
        database.get = lambda key: None if key == "seed" and any(p.parent_id == "seed" for p in database.programs.values()) else get(key)

        def second():
            controller = proposal_controller(tmp_path / "b", fast, "offline")
            controller.database = controller.evaluator.database = database
            database.last_iteration = 2
            return controller
        asyncio.run(runner.run_batch([(tmp_path / "a/proposal", lambda: first), (tmp_path / "b/proposal", second)],
                                     timeout=120))
    children = [program for program in database.programs.values() if program.id != "seed"]
    assert [program.iteration_found for program in children] == [1, 2]
    assert [program.parent_id for program in children] == ["seed", "seed"]
    traces = [json.loads(path.read_text().splitlines()[0]) for path in tmp_path.glob("*/proposal/evolution_trace.jsonl")]
    assert len(traces) == 2
    assert all(row["parent_id"] == "seed" and row["parent_metrics"]["combined_score"] == .4 for row in traces)


def test_batch_freezes_all_parents_before_an_already_completed_result(tmp_path):
    from concurrent.futures import Future
    from openevolve.config import Config, DatabaseConfig
    from openevolve.database import ProgramDatabase
    from openevolve.process_parallel import ProcessParallelController, SerializableResult

    config = Config()
    config.database = DatabaseConfig(num_islands=2, population_size=8, archive_size=4, embedding_model=None,
                                     feature_dimensions=["complexity"], feature_bins={"complexity": 2})
    database = ProgramDatabase(config.database)
    database.add(Program(id="seed", code="def f(): return 0", metrics={"valid": 1.0, "combined_score": .4}), target_island=0)
    parents, applied = [], []

    class Controller:
        def __init__(self, iteration):
            self.iteration = iteration
            self.island_selector = lambda context: (context.iteration - 1) % 2
            self.result_gate = None

        async def run(self, iterations):
            worker = ProcessParallelController(config, "unused-evaluator", database,
                         island_selector=self.island_selector, result_gate=self.result_gate,
                         result_finalizer=lambda iteration, child, artifacts: applied.append(iteration))
            worker.executor = object()  # no process/model: submit supplies a ready result
            def submit(iteration, island):
                parent = database.get_best_program()
                parents.append(parent.id)
                child = Program(id=f"child-{iteration}", code=f"def f(): return {iteration}", parent_id=parent.id,
                                metrics={"valid": 1.0, "combined_score": .4 + .1 * iteration})
                future = Future()
                future.set_result(SerializableResult(child_program_dict=child.to_dict(), parent_id=parent.id,
                                                     iteration=iteration, target_island=island))
                return future
            worker._submit_iteration = submit
            return await worker.run_evolution(self.iteration, iterations)

    asyncio.run(runner.run_batch([(tmp_path / "a", lambda: Controller(1)),
                                  (tmp_path / "b", lambda: Controller(2))], timeout=5))
    assert parents == ["seed", "seed"]
    assert applied == [1, 2]
    assert database.programs["child-2"].parent_id == "seed"


def test_worker_deadline_aborts_and_cleans_up(tmp_path):
    before = {p.pid for p in multiprocessing.active_children()}
    with controller_logs():
        controller = proposal_controller(tmp_path, 'def evaluate(path):\n    return {"valid": 1.0, "combined_score": .6, "feature_count": 1.0}\n', "offline-hang")
        with pytest.raises((RuntimeError, TimeoutError)):
            asyncio.run(batch.run_proposal(controller, tmp_path / "proposal", timeout=.2))
    assert (tmp_path / "proposal/FATAL.json").exists()
    assert (tmp_path / "proposal/controller_failure/failure.json").exists()
    assert controller.parallel_controller is None
    assert {p.pid for p in multiprocessing.active_children()} <= before


def test_dead_worker_aborts_instead_of_consuming_the_proposal(tmp_path):
    with controller_logs():
        controller = proposal_controller(tmp_path, "import os\n\n\ndef evaluate(path):\n    os._exit(1)\n", "offline")
        with pytest.raises(Exception):
            asyncio.run(batch.run_proposal(controller, tmp_path / "proposal", timeout=120))
    failure = json.loads((tmp_path / "proposal/controller_failure/failure.json").read_text())
    assert failure["exception_type"] == "BrokenProcessPool" and (tmp_path / "proposal/FATAL.json").exists()


@pytest.mark.parametrize("model,aborts", [("offline-provider-down", True), ("offline-truncated", False)])
def test_provider_failures_abort_but_unusable_replies_are_invalid_proposals(tmp_path, model, aborts):
    evaluator = 'def evaluate(path):\n    return {"valid": 1.0, "combined_score": .6, "feature_count": 1.0}\n'
    with controller_logs():
        controller = proposal_controller(tmp_path, evaluator, model, generations=True)
        proposal = batch.run_proposal(controller, tmp_path / "proposal", timeout=120)
        if aborts:
            with pytest.raises(RuntimeError, match="LLM generation failed after retries"):
                asyncio.run(proposal)
        else:
            asyncio.run(proposal)
    assert (tmp_path / "proposal/FATAL.json").exists() == aborts
    [status] = [json.loads(p.read_text()) for p in (tmp_path / "proposal/generations").glob("*/status.json")]
    assert status["state"] == "error" and status["model_output_fault"] is not aborts


@pytest.mark.parametrize("regenerations,model,generations,admitted", [
    (1, "offline", 2, True),  # asked again once; the second reply is a new program
    (1, "offline-repeat", 2, False),  # the second reply repeats the first: the proposal is spent
    (0, "offline", 1, False),  # rejected at once
    (None, "offline", 1, True),  # backend default: the copy is evaluated and admitted
])
def test_reply_reproducing_an_existing_program_is_regenerated_and_never_evaluated(tmp_path, regenerations, model,
                                                                                  generations, admitted):
    evaluator = ('from pathlib import Path\n\n\ndef evaluate(path):\n    Path(__file__).with_name("evaluated").touch()\n'
                 '    return {"valid": 1.0, "combined_score": .6, "feature_count": 2.0}\n')
    existing = INITIAL.replace("[x]", "[x, x * x]")  # the offline model's first edit of INITIAL
    with controller_logs():
        controller = proposal_controller(tmp_path, evaluator, model, generations=True)
        controller.config.duplicate_regenerations = regenerations
        # On the other island: never shown in this prompt, still part of the population.
        controller.database.add(Program(id="existing", code=existing,
                                        metrics={"valid": 1, "combined_score": .5, "feature_count": 2}), target_island=1)
        asyncio.run(batch.run_proposal(controller, tmp_path / "proposal", timeout=120))
    assert not (tmp_path / "proposal/FATAL.json").exists()  # a spent proposal, not a campaign failure
    requests = sorted((json.loads(path.read_text())["messages"]
                       for path in (tmp_path / "proposal/generations").glob("*/request.json")), key=len)
    assert [len(messages) for messages in requests] == [1, 3][:generations]
    if generations == 2:
        prompt, rejected, feedback = requests[1]
        assert prompt == requests[0][0] and rejected["role"] == "assistant" and "x * x" in rejected["content"]
        assert feedback["role"] == "user" and "rejected without evaluation" in feedback["content"]
    children = [program for program in controller.database.programs.values() if program.id not in ("seed", "existing")]
    assert len(children) == admitted and (tmp_path / "evaluated").exists() == admitted
    if admitted:
        assert (children[0].code == existing) == (regenerations is None)
    log = "".join(path.read_text() for path in (tmp_path / "proposal/logs").glob("*.log"))
    # The worker logs a correction request at INFO even when the next reply succeeds.
    assert ("requesting correction" in log) == (generations == 2)
    assert any("WARNING" in line and "Generated code reproduces a program already in the population" in line
               for line in log.splitlines()) == (not admitted)


def test_campaign_signal_pause_does_not_return_a_completed_proposal(tmp_path):
    before = {p.pid for p in multiprocessing.active_children()}
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    with controller_logs():
        controller = proposal_controller(tmp_path, 'def evaluate(path): return {"valid": 1, "combined_score": .6, "feature_count": 1}\n', "offline-hang")

        async def interrupt():
            asyncio.get_running_loop().call_later(.3, os.kill, os.getpid(), signal.SIGINT)
            await batch.run_proposal(controller, tmp_path / "proposal", timeout=10)
        with pytest.raises(batch.PauseRequested):
            asyncio.run(interrupt())
    assert (tmp_path / "proposal/PAUSED.json").exists() and not (tmp_path / "proposal/FATAL.json").exists()
    assert controller.parallel_controller is None
    assert {p.pid for p in multiprocessing.active_children()} <= before
    assert {sig: signal.getsignal(sig) for sig in handlers} == handlers


def test_each_island_starts_from_its_own_draw_and_a_new_run_can_reuse_them(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(OfflineDrawsLLM, "draws", 0)
    monkeypatch.setattr(runner, "load_llm_config", partial(offline_config, client=OfflineDrawsLLM))
    output, rerun = tmp_path / "per-island", tmp_path / "rerun"
    common = ["--problem", SPEC, *TOY, "--validation-seed-interval", "1", "--rescore-on", "none", "--num-islands", "3",
              "--population-size", "12", "--max-elites-per-island", "2"]
    cli.main([*common, "--output", str(output), "--run", "--iterations", "3", "--parallel-proposals", "3"])
    assert OfflineDrawsLLM.draws == 3
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["per_island_initialization"] is True and "the first alone" in manifest["initialization"]
    names = [f"island_{index}" for index in range(3)]
    starts = [(output / "initialization" / name / "initial_policy.py").read_text() for name in names]
    assert starts[0] == INITIAL and len(set(starts)) == 3  # island 0's request went first
    scores = [json.loads((output / "initialization" / name / "result_1.json").read_text())["metrics"]["combined_score"]
              for name in names]
    best = max(zip(scores, map(digest, starts), starts))[2]
    assert (output / "initialization/initial_policy.py").read_text() == best
    # Before the first proposal, each start sits on its own island.
    first = min((output / "checkpoints").iterdir())
    placed = {(program["code"], program["metadata"]["island"])
              for program in (json.loads(path.read_text()) for path in (first / "database/programs").glob("*.json"))}
    assert placed == {(code, island) for island, code in enumerate(starts)}
    # Search diagnostics measure gain over the best start.
    assert progress.rows(output)[0]["best_sha256"] == digest(best)
    assert json.loads((output / "selection.json").read_text())["search_diagnostics"]["seed"]["code_sha256"] == digest(best)

    cli.main([*common, "--output", str(rerun), "--run", "--iterations", "1", "--initial-from", str(output / "initialization")])
    assert OfflineDrawsLLM.draws == 3  # re-scored, no first-program requests
    assert [(rerun / "initialization" / name / "initial_policy.py").read_text() for name in names] == starts
    assert all((rerun / "initialization" / name / "result_reused.json").exists() for name in names)
    assert "per-island initialization" in json.loads((rerun / "manifest.json").read_text())["initialization"]

    flat = tmp_path / "flat"
    shutil.copytree(output / "initialization" / "island_0", flat)
    common.extend(["--iterations", "1"])  # dry runs from here on
    with pytest.raises(ValueError, match="needs per-island starts"):
        cli.main([*common, "--output", str(tmp_path / "a"), "--initial-from", str(flat)])
    with pytest.raises(ValueError, match="holds per-island starts"):
        cli.main([*common, "--output", str(tmp_path / "b"), "--initial-from", str(output / "initialization"),
                     "--no-per-island-initialization"])
    capsys.readouterr()  # drop the campaigns' own output
    cli.main([*common, "--output", str(tmp_path / "c"), "--initial-from", str(flat), "--no-per-island-initialization"])
    assert json.loads(capsys.readouterr().out)["per_island_initialization"] is False
    with pytest.raises(SystemExit):
        cli.main([*common, "--output", str(tmp_path / "d"), "--initial-from", str(flat),
                     "--no-per-island-initialization", "--initialization-requests", "sequential"])
    assert not any((tmp_path / name).exists() for name in "abcd")


def test_an_island_without_a_valid_start_copies_the_best_program_when_first_sampled(tmp_path, monkeypatch):
    monkeypatch.setattr(OfflineDrawsLLM, "draws", 0)
    monkeypatch.setattr(OfflineDrawsLLM, "invalid", (1,))  # the second draw writes no program
    monkeypatch.setattr(runner, "load_llm_config", partial(offline_config, client=OfflineDrawsLLM))
    output, rerun = tmp_path / "gap", tmp_path / "rerun"
    common = ["--problem", SPEC, *TOY, "--validation-seed-interval", "1", "--rescore-on", "none", "--num-islands", "3",
              "--population-size", "12", "--max-elites-per-island", "2", "--initialization-attempts", "1"]
    cli.main([*common, "--output", str(output), "--run", "--iterations", "3", "--parallel-proposals", "3"])
    assert json.loads((output / "status.json").read_text())["stage"] == "complete"
    names = [f"island_{index}" for index in range(3)]
    [empty] = [index for index, name in enumerate(names)
               if not (output / "initialization" / name / "initial_policy.py").exists()]
    result = json.loads((output / "initialization" / names[empty] / "result_1.json").read_text())
    assert not result["valid"] and result["metrics"]["combined_score"] == 0

    def islands(checkpoint):
        return {json.loads(path.read_text())["metadata"]["island"] for path in (checkpoint / "database/programs").glob("*.json")}

    checkpoints = sorted((output / "checkpoints").iterdir())
    assert islands(checkpoints[0]) == set(range(3)) - {empty}  # nothing enters an island without a start
    assert empty in islands(checkpoints[-1])  # it took a copy of the best program for its first proposal

    cli.main([*common, "--output", str(rerun), "--run", "--iterations", "1", "--initial-from", str(output / "initialization")])
    assert OfflineDrawsLLM.draws == 3  # re-scored, no first-program requests
    assert not (rerun / "initialization" / names[empty] / "initial_policy.py").exists()
    assert not json.loads((rerun / "initialization" / names[empty] / "result_reused.json").read_text())["valid"]
    assert json.loads((rerun / "status.json").read_text())["stage"] == "complete"
