"""LM-created initialization, per-island and shared starts; no hosted LM, evaluator infrastructure is faked."""
import asyncio
import json
import threading
import time
from types import SimpleNamespace

import pytest

from openevolve.config import DatabaseConfig
from openevolve.database import Program, ProgramDatabase

from evolve_harness.campaign import initialization
from evolve_harness.campaign.runner import refresh_population
from evolve_harness.problem import InvalidCandidate, load_problem
from evolve_harness.storage.records import digest
from harness_offline import INITIAL, SPEC

PROBLEM = load_problem(SPEC)


@pytest.mark.parametrize("response", ["", "not code", "```python\nx = 1\n```",
    "```python\ndef broken(\n```", "```python\nx=1\n```\n```python\nx=2\n```"])
def test_invalid_module_response(response):
    with pytest.raises(InvalidCandidate):
        initialization.parse_module(response, entrypoint=PROBLEM.entrypoint, max_bytes=PROBLEM.max_source_bytes)


def setup_ensemble(monkeypatch, responses):
    calls, closed = [], []

    class Ensemble:
        last_usage = {"total_tokens": 10}
        models = [SimpleNamespace(client=SimpleNamespace(close=lambda: closed.append(True)))]
        def __init__(self, models):
            self.responses = iter(responses)
        async def generate_with_context(self, system_message, messages):
            calls.append([dict(m) for m in messages])
            return next(self.responses)

    monkeypatch.setattr(initialization, "LLMEnsemble", Ensemble)
    config = SimpleNamespace(llm=SimpleNamespace(models=[]), prompt=SimpleNamespace(system_message="API contract"))
    return config, calls, closed


def test_repairs_failed_first_attempt_and_accepts_below_reference_score(tmp_path, monkeypatch):
    config, calls, closed = setup_ensemble(monkeypatch, [
        f"<design_rationale>Initial design hypothesis.</design_rationale>\n```python\n{INITIAL}# invalid version\n```",
        f"<design_rationale>Revised hypothesis.</design_rationale>\n```python\n{INITIAL}```",
    ])
    evaluated = []
    class Evaluator:
        def evaluate(self, code, seeds):
            evaluated.append(code)
            if "invalid version" in code:
                raise InvalidCandidate("Invalid feature vector")
            return {"combined_score": 0.3, "feature_count": 1}, {"evaluation": "private", "feedback": "facts"}

    [start] = asyncio.run(initialization.initialize(config, Evaluator(), [tmp_path / "init"], [42], problem=PROBLEM))
    code, metrics, metadata, artifacts = start.code, start.metrics, start.metadata, start.artifacts
    assert code == INITIAL and metrics["combined_score"] == 0.3 and artifacts == {"feedback": "facts"}
    assert metadata == {"design_rationale": "Revised hypothesis."}
    assert "<design_rationale>" in calls[0][0]["content"] and "def features(x)" in calls[0][0]["content"]
    assert json.loads((tmp_path / "init/result_2.json").read_text())["design_rationale"] == metadata["design_rationale"]
    assert len(evaluated) == 2 and len(calls) == 2 and closed == [True]
    assert "Invalid feature program: Invalid feature vector" in calls[1][-1]["content"]
    assert (tmp_path / "init/initial_policy.py").read_text() == code
    assert json.loads((tmp_path / "init/result_1.json").read_text()) == {
        "valid": False, "reason": "Invalid feature vector", "design_rationale": "Initial design hypothesis.",
        "metrics": {"valid": 0.0, "combined_score": 0.0}}


def test_large_feedback_survives_initialization_reuse_and_refresh(tmp_path, monkeypatch):
    feedback = "Measured validation facts. " * 300  # Deliberately above the former 4 KB cap.
    config, calls, _ = setup_ensemble(monkeypatch, [f"```python\n{INITIAL}```"])
    class Evaluator:
        def evaluate(self, code, seeds):
            return {"combined_score": .3, "feature_count": 1}, {"feedback": feedback}
    [first] = asyncio.run(initialization.initialize(config, Evaluator(), [tmp_path / "first"], [42],
                                                    problem=PROBLEM, feedback_max_bytes=12_000))
    assert first.artifacts == {"feedback": feedback}
    monkeypatch.setattr(initialization, "LLMEnsemble", None)
    [reused] = asyncio.run(initialization.reuse([tmp_path / "first"], Evaluator(), [tmp_path / "reused"], [42],
                                                feedback_max_bytes=12_000))
    assert reused.artifacts == first.artifacts and len(calls) == 1
    database = ProgramDatabase(DatabaseConfig(feature_dimensions=["feature_count"]))
    database.add(Program(id="source", code=INITIAL, metrics=first.metrics, artifacts_json=json.dumps(first.artifacts)))
    refresh_population(database, Evaluator(), [43], feedback_max_bytes=12_000)
    assert database.get_artifacts("source") == {"feedback": feedback}


def test_initialization_budget_exhausted_without_fallback(tmp_path, monkeypatch):
    config, calls, closed = setup_ensemble(monkeypatch, ["invalid", "invalid"])
    with pytest.raises(RuntimeError, match="evolution was not started"):
        asyncio.run(initialization.initialize(config, None, [tmp_path / "init"], [42], problem=PROBLEM, max_attempts=2))
    assert len(calls) == 2 and closed == [True]
    assert not (tmp_path / "init/initial_policy.py").exists()


def test_infrastructure_error_not_treated_as_candidate_failure(tmp_path, monkeypatch):
    config, calls, closed = setup_ensemble(monkeypatch, [f"```python\n{INITIAL}```"])
    class Evaluator:
        def evaluate(self, *args):
            raise RuntimeError("model unavailable")
    with pytest.raises(RuntimeError, match="model unavailable"):
        asyncio.run(initialization.initialize(config, Evaluator(), [tmp_path / "init"], [42], problem=PROBLEM))
    assert len(calls) == 1 and closed == [True]
    assert not (tmp_path / "init/initial_policy.py").exists()


def test_reuse_rescores_shared_start_without_inference(tmp_path, monkeypatch):
    monkeypatch.setattr(initialization, "LLMEnsemble", None)  # any inference attempt fails
    source = tmp_path / "source"
    source.mkdir()
    (source / "initial_policy.py").write_text(INITIAL)
    (source / "result_1.json").write_text(json.dumps({"valid": False, "design_rationale": "Rejected."}))
    (source / "result_2.json").write_text(json.dumps({
        "valid": True, "code_sha256": digest(INITIAL),
        "metrics": {"combined_score": 0.3}, "design_rationale": "Shared hypothesis."}))
    class Evaluator:
        def evaluate(self, code, seeds):
            assert code == INITIAL and seeds == [42]
            return {"combined_score": 0.3, "feature_count": 1}, {"evaluation": "private"}

    [start] = asyncio.run(initialization.reuse([source], Evaluator(), [tmp_path / "init"], [42]))
    code, metrics, metadata, artifacts = start.code, start.metrics, start.metadata, start.artifacts
    assert code == INITIAL and metrics["combined_score"] == 0.3 and artifacts == {}
    assert metadata == {"design_rationale": "Shared hypothesis."}
    saved = json.loads((tmp_path / "init/result_reused.json").read_text())
    assert saved["reused_from"] == str(source.resolve()) and saved["source_metrics"] == {"combined_score": 0.3}
    assert (tmp_path / "init/initial_policy.py").read_text() == INITIAL
    (source / "initial_policy.py").write_text(INITIAL + "# edited\n")
    with pytest.raises(ValueError, match="exactly one valid result"):
        asyncio.run(initialization.reuse([source], Evaluator(), [tmp_path / "other"], [42]))


def program(terms):
    return INITIAL.replace("terms = [x]", f"terms = [{terms}]")


def reply(code):
    return f"<design_rationale>Draw.</design_rationale>\n```python\n{code}```"


def island_ensembles(monkeypatch, script, log):
    """One fake ensemble per start, in start order; script[i] lists island i's replies or async callables."""
    created = []

    class Ensemble:
        last_usage = None
        models = []

        def __init__(self, models):
            self.island, self.replies = len(created), iter(script[len(created)])
            created.append(self)

        async def generate_with_context(self, system_message, messages):
            log.append(("request", self.island, [dict(m) for m in messages]))
            response = next(self.replies)
            if callable(response):
                response = await response()
            log.append(("reply", self.island))
            return response

    monkeypatch.setattr(initialization, "LLMEnsemble", Ensemble)
    return SimpleNamespace(llm=SimpleNamespace(models=[]), prompt=SimpleNamespace(system_message="API contract"))


class Accept:
    def evaluate(self, code, seeds):
        return {"combined_score": .3}, {}


def delayed(response):
    async def wait():
        await asyncio.sleep(.01)  # other islands could send requests meanwhile
        return response
    return wait


def test_warm_first_sends_one_request_then_the_other_islands_draw_together(tmp_path, monkeypatch):
    log, evaluated = [], []
    first, second = program("x"), program("x, abs(x)")
    ready = {1: asyncio.Event(), 2: asyncio.Event()}

    def together(island, response):
        async def meet():
            ready[island].set()
            await asyncio.wait_for(ready[3 - island].wait(), 5)  # both requests are in flight at once
            return response
        return meet

    config = island_ensembles(monkeypatch, [[delayed(reply(first))], [together(1, "not code"), reply(second)],
                                            [together(2, reply(first))]], log)

    class Evaluator:
        def evaluate(self, code, seeds):
            evaluated.append(code)
            return {"combined_score": .3}, {"feedback": "facts"}

    directories = [tmp_path / f"island_{index}" for index in range(3)]
    starts = asyncio.run(initialization.initialize(config, Evaluator(), directories, [42], problem=PROBLEM, workers=3))
    assert [start.code for start in starts] == [first, second, first]
    assert sorted(evaluated) == sorted([first, second])  # the repeated draw shares island 0's evaluation
    assert [entry[:2] for entry in log[:2]] == [("request", 0), ("reply", 0)]  # the lone request warms the cache
    opening = {}
    for kind, island, *messages in log:
        if kind == "request":
            opening.setdefault(island, messages[0])
    assert opening[0] == opening[1] == opening[2] == [{"role": "user", "content": initialization.initial_request(PROBLEM)}]
    results = {path.relative_to(tmp_path).as_posix(): json.loads(path.read_text()) for path in tmp_path.glob("*/result_*.json")}
    assert results["island_2/result_1.json"]["duplicate_of"] == "island_0"
    assert "duplicate_of" not in results["island_0/result_1.json"]
    assert not results["island_1/result_1.json"]["valid"] and results["island_1/result_2.json"]["valid"]
    assert [(directory / "initial_policy.py").read_text() for directory in directories] == [first, second, first]


@pytest.mark.parametrize("workers", [1, 2])
def test_start_evaluations_overlap_up_to_the_worker_bound(tmp_path, monkeypatch, workers):
    config = island_ensembles(monkeypatch, [[reply(program("x"))], [reply(program("x, abs(x)"))]], [])
    active, peak, lock = [0], [0], threading.Lock()
    both = threading.Barrier(2, timeout=5)

    class Evaluator:
        def evaluate(self, code, seeds):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            if workers == 2:
                both.wait()  # breaks unless the two evaluations run at once
            else:
                time.sleep(.05)
            with lock:
                active[0] -= 1
            return {"combined_score": .3}, {}

    asyncio.run(initialization.initialize(config, Evaluator(), [tmp_path / "island_0", tmp_path / "island_1"], [42],
                                          problem=PROBLEM, workers=workers))
    assert peak[0] == workers


def test_sequential_requests_never_overlap(tmp_path, monkeypatch):
    log, active, peak = [], [0], [0]

    def slow(response):
        async def wait():
            active[0] += 1
            peak[0] = max(peak[0], active[0])
            await asyncio.sleep(.01)
            active[0] -= 1
            return response
        return wait

    codes = [program("x"), program("x, abs(x)"), program("x, x * x")]
    config = island_ensembles(monkeypatch, [[slow(reply(code))] for code in codes], log)
    starts = asyncio.run(initialization.initialize(config, Accept(), [tmp_path / f"island_{index}" for index in range(3)],
                                                   [42], problem=PROBLEM, workers=3, requests="sequential"))
    assert [start.code for start in starts] == codes and peak[0] == 1
    assert [island for kind, island, *_ in log if kind == "request"] == [0, 1, 2]


def test_an_island_out_of_attempts_gets_no_start_while_the_others_continue(tmp_path, monkeypatch):
    first = program("x")
    config = island_ensembles(monkeypatch, [[delayed(reply(first))], ["not code", "not code"]], [])
    starts = asyncio.run(initialization.initialize(config, Accept(), [tmp_path / "island_0", tmp_path / "island_1"], [42],
                                                   problem=PROBLEM, max_attempts=2))
    assert starts[0].code == first and starts[1] is None
    failed = [json.loads((tmp_path / f"island_1/result_{attempt}.json").read_text()) for attempt in (1, 2)]
    assert all(not result["valid"] and result["metrics"]["combined_score"] == 0 for result in failed)
    assert not (tmp_path / "island_1/initial_policy.py").exists()
    # Only when every start fails is evolution not started.
    config = island_ensembles(monkeypatch, [["not code"], ["not code"]], [])
    with pytest.raises(RuntimeError, match="for any start after 1 attempts; evolution was not started"):
        asyncio.run(initialization.initialize(config, None, [tmp_path / "all/island_0", tmp_path / "all/island_1"], [42],
                                              problem=PROBLEM, max_attempts=1))


def test_an_infrastructure_failure_cancels_the_other_islands(tmp_path, monkeypatch):
    cancelled = []

    async def hang():
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    async def provider_down():
        raise RuntimeError("provider down")

    config = island_ensembles(monkeypatch, [["not code", hang], [provider_down]], [])
    with pytest.raises(RuntimeError, match="provider down"):
        asyncio.run(initialization.initialize(config, None, [tmp_path / "island_0", tmp_path / "island_1"], [42],
                                              problem=PROBLEM))
    assert cancelled == [True] and not list(tmp_path.glob("*/initial_policy.py"))


def test_initialization_failure_drains_started_evaluations_before_return(tmp_path, monkeypatch):
    started, disposed, release = threading.Event(), threading.Event(), threading.Event()
    class Evaluator:
        def evaluate(self, code, seeds):
            assert code == INITIAL  # the queued evaluation must be cancelled
            started.set()
            assert release.wait(5)
            disposed.set()
            return {"combined_score": .3}, {}

    async def fail():
        assert await asyncio.to_thread(started.wait, 5)
        threading.Timer(.1, release.set).start()
        raise RuntimeError("provider down")

    config = island_ensembles(monkeypatch, [[reply(INITIAL)], [reply(program("x, abs(x)"))], [fail]], [])
    async def check():
        with pytest.raises(RuntimeError, match="provider down"):
            await initialization.initialize(config, Evaluator(), [tmp_path / str(i) for i in range(3)], [42],
                                            problem=PROBLEM, workers=1)
        assert disposed.is_set()  # check before asyncio.run shuts down its own executor
    asyncio.run(check())


def test_reuse_of_per_island_starts_scores_identical_sources_once(tmp_path, monkeypatch):
    monkeypatch.setattr(initialization, "LLMEnsemble", None)  # any inference attempt fails
    first, second = program("x"), program("x, abs(x)")
    names = [f"island_{index}" for index in range(3)]
    for name, code in zip(names, [first, first, second]):
        (tmp_path / "source" / name).mkdir(parents=True)
        (tmp_path / "source" / name / "initial_policy.py").write_text(code)
        (tmp_path / "source" / name / "result_1.json").write_text(json.dumps({
            "valid": True, "code_sha256": digest(code), "metrics": {"combined_score": .3}, "design_rationale": f"Note {name}."}))
    evaluated = []

    class Evaluator:
        def evaluate(self, code, seeds):
            evaluated.append(code)
            return {"combined_score": .3, "feature_count": 1}, {}

    starts = asyncio.run(initialization.reuse([tmp_path / "source" / name for name in names], Evaluator(),
                                              [tmp_path / "run" / name for name in names], [42], workers=2))
    assert [start.code for start in starts] == [first, first, second] and sorted(evaluated) == sorted([first, second])
    assert [start.metadata["design_rationale"] for start in starts] == [f"Note {name}." for name in names]
    assert json.loads((tmp_path / "run/island_1/result_reused.json").read_text())["duplicate_of"] == "island_0"
    # A start that failed in the source run stays empty when reused.
    (tmp_path / "source/island_2/initial_policy.py").unlink()
    (tmp_path / "source/island_2/result_1.json").write_text(json.dumps({"valid": False, "reason": "Invalid"}))
    starts = asyncio.run(initialization.reuse([tmp_path / "source" / name for name in names], Evaluator(),
                                              [tmp_path / "again" / name for name in names], [42]))
    assert [start.code for start in starts[:2]] == [first, first] and starts[2] is None
    assert not json.loads((tmp_path / "again/island_2/result_reused.json").read_text())["valid"]
