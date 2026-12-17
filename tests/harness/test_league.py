"""League membership rules and a two-player campaign: real workers and sandbox, offline LLM."""
from functools import partial
import json

from openevolve.database import Program

from evolve_harness.campaign import cli, runner
from evolve_harness.storage import resume
from evolve_harness.league import League, LeagueSettings
from evolve_harness.storage.records import digest, save_json, sha256
from harness_offline import LEAGUE_SPEC, OfflineLeagueLLM, offline_config

BOOTSTRAP = ["def move(history):\n    return 0\n"]


def program(index, score, *, island=0, eligible=1.0):
    return Program(id=f"p{index}", code=f"def move(history):\n    return {index} % 3\n",
                   metrics={"combined_score": score, "valid": 1.0, "opponent_eligible": eligible},
                   metadata={"island": island})


def test_champions_ignore_islands_and_leagues_draw_older_champions_and_population():
    league = League(LeagueSettings(), BOOTSTRAP)
    assert [entry["slot"] for entry in league.freeze(0, (), 42)["entries"]] == ["bootstrap"]
    rounds = [[program(10 * r + i, (i + 1) / 10, island=i % 2) for i in range(4)] for r in range(4)]
    for index, programs in enumerate(rounds):
        league.crown(index, programs)
        league.crown(index, programs)  # repeat calls do not re-crown
    # The top two per round win, from whichever island.
    assert set(league.champions) == {digest(p.code) for programs in rounds for p in programs[2:]}
    population = [program(100 + i, .5) for i in range(5)] + [program(200, .9, eligible=0.0), rounds[3][3]]
    snapshot = league.freeze(4, population, 46)
    assert [entry["slot"] for entry in snapshot["entries"]] == (
        ["recent_champion"] * 4 + ["older_champion"] * 2 + ["population"] * 2)
    assert [entry["source_sha256"] for entry in snapshot["entries"][:4]] == [
        digest(p.code) for p in (rounds[3][3], rounds[3][2], rounds[2][3], rounds[2][2])]
    older = {digest(p.code) for programs in rounds[:2] for p in programs[2:]}
    assert {entry["source_sha256"] for entry in snapshot["entries"][4:6]} <= older
    # Population draws exclude league members and ineligible programs.
    assert {entry["source_sha256"] for entry in snapshot["entries"][6:]} <= {digest(p.code) for p in population[:5]}
    assert league.freeze(4, (), 0) == snapshot  # frozen once
    restored = League(LeagueSettings(), BOOTSTRAP, json.loads(json.dumps(league.state())))
    del restored.snapshots["4"]
    assert restored.freeze(4, list(reversed(population)), 46) == snapshot  # seeded and order-free


def test_ineligible_champions_are_backfilled_and_stale_copies_cannot_revive_them():
    settings = LeagueSettings(recent_champions=1, older_champions=1, population_draws=1, champions_per_round=1)
    league = League(settings, BOOTSTRAP)
    champions = [program(index, .9) for index in range(4)]
    for index, candidate in enumerate(champions):
        candidate.metrics["evaluation_iteration"] = index
        league.crown(index, [candidate])
    draw = program(100, .5)
    old = json.loads(json.dumps(league.freeze(4, [*champions, draw], 46)))
    stale = Program(id="stale-copy", code=champions[3].code, metrics=champions[3].metrics.copy())
    for candidate in (champions[1], champions[3]):
        candidate.metrics["opponent_eligible"] = 0.0
    league.observe([champions[1], champions[3]], iteration=10)  # before eviction
    population = [champions[0], champions[2], stale, draw]
    snapshot = league.freeze(5, population, 47)
    assert [(row["slot"], row["source_sha256"]) for row in snapshot["entries"]] == [
        ("recent_champion", digest(champions[2].code)), ("older_champion", digest(champions[0].code)),
        ("population", digest(draw.code))]
    assert league.freeze(4, (), 0) == old  # previously frozen membership never changes
    restored = League(settings, BOOTSTRAP, json.loads(json.dumps(league.state())))
    restored.crown(6, [stale])
    assert not any(round_index == 6 for entries in restored.champions.values() for round_index, _ in entries)
    next_pool = restored.freeze(6, population, 48)
    assert {row["source_sha256"] for row in next_pool["entries"]} == {digest(p.code) for p in (champions[0], champions[2], draw)}
    stale.metrics["evaluation_iteration"] = 11  # a genuinely newer clean observation may restore eligibility
    assert restored.freeze(7, population, 49)["entries"][0]["source_sha256"] == digest(stale.code)
    fallback = League(settings, [champions[3].code, BOOTSTRAP[0]])
    fallback.observe([champions[3]], iteration=10)
    assert fallback.freeze(0, [], 42)["entries"] == [{"slot": "bootstrap", "source_sha256": digest(BOOTSTRAP[0])}]


def run(monkeypatch, *argv):
    monkeypatch.setattr(runner, "load_llm_config", partial(offline_config, client=OfflineLeagueLLM))
    cli.main(["--problem", LEAGUE_SPEC, *argv])


def test_league_campaign_freezes_each_round_resumes_and_selects_on_the_final_league(tmp_path, monkeypatch):
    parent, child = tmp_path / "runs" / "parent", tmp_path / "runs" / "child"
    original = runner.run_batch

    async def pause_after_third(launches, *, timeout):
        await original(launches, timeout=timeout)
        if any(directory.name == "proposal_003" for directory, _ in launches):
            save_json(parent / "pause_requested.json", {"reason": "offline cooperative pause"})
    monkeypatch.setattr(runner, "run_batch", pause_after_third)
    run(monkeypatch, "--output", str(parent), "--run", "--epochs", "3", "--iterations-per-epoch", "2",
        "--num-islands", "2", "--population-size", "8", "--max-elites-per-island", "2")
    assert json.loads((parent / "status.json").read_text())["stage"] == "paused"
    manifest = json.loads((parent / "manifest.json").read_text())
    assert {key: manifest["league"][key] for key in ("recent_champions", "older_champions", "population_draws",
                                                     "champions_per_round")} == {
        "recent_champions": 4, "older_champions": 2, "population_draws": 2, "champions_per_round": 2}
    first = json.loads((parent / "league/round_000.json").read_text())
    assert {entry["slot"] for entry in first["entries"]} == {"bootstrap"}
    monkeypatch.setattr(runner, "run_batch", original)
    run(monkeypatch, "--output", str(child), "--resume-from", str(parent), "--run")

    # The resumed round keeps its frozen league; later rounds play crowned champions.
    assert (child / "league/round_001.json").read_bytes() == (parent / "league/round_001.json").read_bytes()
    second = json.loads((child / "league/round_001.json").read_text())
    assert "recent_champion" in {entry["slot"] for entry in second["entries"]}
    assert {entry["source_sha256"] for entry in second["entries"]} == {item["source_sha256"] for item in second["opponents"]}
    for run_directory in (parent, child):
        for context_path in run_directory.glob("epoch_*/proposal_*/context.json"):
            context = json.loads(context_path.read_text())
            epoch = int(context_path.parts[-3].split("_")[1])
            assert context["league"]["file"] == str(run_directory / f"league/round_{epoch:03d}.json")
            assert context["league"]["sha256"] == sha256(context["league"]["file"])
    selection = json.loads((child / "selection.json").read_text())
    assert selection["kind"] == "candidate" and selection["league"]["file"] == "league/final.json"
    assert sha256(child / "league/final.json") == selection["league"]["sha256"]
    resume.verify_lineage(json.loads((child / "manifest.json").read_text()))
    cli.main(["--problem", LEAGUE_SPEC, "--output", str(child), "--assess"])
    assert json.loads((child / "outer_assessment.json").read_text())["valid"]


def test_fresh_validation_draws_rescore_only_on_independent_league_updates(tmp_path, monkeypatch):
    parent, child = tmp_path / "parent", tmp_path / "child"
    batches, refreshes = [], []
    original_batch, original_refresh = runner.run_batch, runner.refresh_population

    async def pause_at_boundary(launches, *, timeout):
        batches.append(len(launches))
        await original_batch(launches, timeout=timeout)

    def refreshed(*args, **kwargs):
        refreshes.append(kwargs["evaluation_context"])
        result = original_refresh(*args, **kwargs)
        save_json(parent / "pause_requested.json", {"reason": "after prepared league refresh, before proposal 4"})
        return result

    monkeypatch.setattr(runner, "run_batch", pause_at_boundary)
    monkeypatch.setattr(runner, "refresh_population", refreshed)
    run(monkeypatch, "--output", str(parent), "--run", "--iterations", "5",
        "--validation-seed-interval", "1", "--league-refresh-interval", "3", "--rescore-on", "league",
        "--num-islands", "2", "--parallel-proposals", "2", "--population-size", "8",
        "--max-elites-per-island", "1")
    assert batches == [2, 1] and len(refreshes) == 1
    assert json.loads((parent / "status.json").read_text())["completed_proposals"] == 3
    assert not list((parent / "epoch_0/proposal_004").glob("generations/*/request.json"))
    monkeypatch.setattr(runner, "run_batch", original_batch)
    run(monkeypatch, "--output", str(child), "--resume-from", str(parent), "--run")
    assert len(refreshes) == 1 and refreshes[0]["seeds"] == [46] and refreshes[0]["league_key"] == "1"
    contexts = sorted([*parent.glob("epoch_*/proposal_*/context.json"), *child.glob("epoch_*/proposal_*/context.json")],
                      key=lambda path: path.parent.name)
    conditions = [json.loads(path.read_text())["evaluation_context"] for path in contexts
                  if list(path.parent.glob("generations/*/request.json"))]
    assert [row["seeds"] for row in conditions] == [[seed] for seed in range(43, 48)]
    assert [row["league_key"] for row in conditions] == ["0", "0", "0", "1", "1"]
    assert len({row["league_snapshot_id"] for row in conditions[:3]}) == 1
    assert conditions[3]["league_snapshot_id"] == conditions[4]["league_snapshot_id"] != conditions[0]["league_snapshot_id"]
    requests = [json.loads(path.read_text()) for path in child.glob("evaluation_attempts/*/request.json")]
    assert {row["context"]["seeds"][0] for row in requests if row["phase"] == "proposal"} == set(range(43, 48))
    assert all(row["context"]["league_key"] == "1" for row in requests if row["phase"] == "refresh")
    assert all(row["context"]["league_key"] == "final" and row["context"]["seeds"] == [100042, 100043, 100044]
               for row in requests if row["phase"] == "final_selection")
    assert json.loads((child / "status.json").read_text())["stage"] == "complete"
    resume.verify_lineage(json.loads((child / "manifest.json").read_text()))
