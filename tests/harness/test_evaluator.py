"""The OpenEvolve callback: candidate faults score zero, infrastructure faults abort."""
import json
from types import SimpleNamespace

import pytest

from evolve_harness.campaign.runner import admit_evaluated, admit_valid
from evolve_harness.evaluation import callback as evaluator
from evolve_harness.storage.attempts import EvaluatorContractError
from evolve_harness.problem import load_problem
from evolve_harness.prompting.compact import FEEDBACK_MAX_BYTES
from harness_offline import SPEC

SETTINGS = {"toy_points": 120, "toy_workers": 2}


def context(tmp_path, monkeypatch, instance=None):
    path = tmp_path / "context.json"
    path.write_text(json.dumps({"problem": SPEC, "settings": SETTINGS, "seeds": [42],
                                "provenance": load_problem(SPEC).provenance(SETTINGS),
                                "evidence": str(tmp_path / "evidence")}))
    monkeypatch.setenv(evaluator.CONTEXT_ENV, str(path))
    monkeypatch.setattr(evaluator, "_CONTEXT", path if instance else None)
    monkeypatch.setattr(evaluator, "_EVALUATOR", instance)
    return tmp_path / "policy.py"


@pytest.mark.parametrize("code", [
    "def broken(",
    "def features(x): raise RuntimeError('bad implementation')",
    "def features(x): return ['bad'], [float('nan')]",
    "def features(x): return ['a'], [1, 2]",
])
def test_failed_candidate_is_scored_zero_and_ineligible(tmp_path, monkeypatch, code):
    program = context(tmp_path, monkeypatch)
    program.write_text(code)
    result = evaluator.evaluate(program)
    assert result.metrics == {"valid": 0.0, "combined_score": 0.0}
    assert not admit_valid(None, SimpleNamespace(metrics=result.metrics), 0)
    assert admit_evaluated(None, SimpleNamespace(metrics=result.metrics), 0) is False
    assert not (tmp_path / "FATAL.json").exists()
    assert result.artifacts["validity"] and "bad implementation" not in str(result.artifacts)


def test_only_public_failure_fields_leave_the_evaluator(tmp_path, monkeypatch, caplog):
    from evolve_harness.problem import InvalidCandidate
    class Instance:
        public_stage = None
        def evaluate(self, code, seeds):
            raise InvalidCandidate('Bad candidate: ' + secret, stage='private_internal_stage',
                                   details={'private': 'hidden'}, worker_output='private stdout', public_stage=self.public_stage)
    secret = 'known-test-credential'
    monkeypatch.setenv('OPENAI_API_KEY', 'test')  # substring of the longer credential
    monkeypatch.setenv('OR_KEY', secret)
    instance = Instance()
    program = context(tmp_path, monkeypatch, instance)
    path = tmp_path / 'context.json'
    path.write_text(json.dumps({**json.loads(path.read_text()), 'attach_failed_offspring': True}))
    program.write_text('some candidate')
    for value, expected in [(None, 'evaluation'), ('fit', 'fit'), ('/private/path', 'evaluation')]:
        instance.public_stage = value
        assert evaluator.evaluate(program).artifacts == {'validity': 'Bad candidate: [REDACTED]', 'validity_stage': expected}
    assert secret not in caplog.text and 'Bad candidate: [REDACTED]' in caplog.text


def test_sibling_observation_requires_explicit_publication(tmp_path, monkeypatch):
    class Instance:
        def evaluate(self, source, seeds):
            return {'combined_score': 0}, details
    program = context(tmp_path, monkeypatch, Instance())
    program.write_text('fixture')
    path = tmp_path/'context.json'
    details = {'feedback': 'ordinary', 'private': 'do not publish', 'sibling_feedback': 'observation'}
    for enabled, value in [(False, 'observation'), (True, None), (True, '  '), (True, {'private': 1}), (True, 'observation')]:
        path.write_text(json.dumps({**json.loads(path.read_text()), 'attach_sibling_feedback': enabled}))
        details['sibling_feedback'] = value
        result = evaluator.evaluate(program)
        assert result.artifacts['feedback'] == 'ordinary' and 'private' not in result.artifacts
        assert result.artifacts.get('sibling_feedback') == ('observation' if enabled and value == 'observation' else None)


def test_valid_candidate_carries_round_tags(tmp_path, monkeypatch):
    program = context(tmp_path, monkeypatch)
    settings = json.loads((tmp_path / "context.json").read_text())
    (tmp_path / "context.json").write_text(json.dumps({**settings, "fitness_epoch": 3}))
    program.write_text("def features(x):\n    return ['x', 'x2'], [x, x * x]\n")
    metrics = evaluator.evaluate(program).metrics
    assert metrics["valid"] == 1.0 and metrics["combined_score"] > .5 and metrics["feature_count"] == 2
    assert (metrics["fitness_epoch"], metrics["fitness_is_stale"]) == (3, 0.0)


@pytest.mark.parametrize("budget", [FEEDBACK_MAX_BYTES, None])
def test_valid_candidate_problem_feedback_becomes_a_bounded_artifact(tmp_path, monkeypatch, budget):
    feedback = "λ" * 6_001  # 12,002 UTF-8 bytes
    class Instance:
        def evaluate(self, code, seeds):
            return {"combined_score": .4, "feature_count": 1}, {"evaluation": "key", "feedback": feedback}
    def factory(problem, *args, **kwargs):
        assert problem.feedback_max_bytes == budget
        return Instance()
    monkeypatch.setattr(type(load_problem(SPEC)), "make_evaluator", factory)
    program = context(tmp_path, monkeypatch)
    path = tmp_path / "context.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "feedback_max_bytes": budget}))
    program.write_text("def features(x):\n    return ['x'], [x]\n")
    result = evaluator.evaluate(program)
    assert result.metrics["valid"] == 1.0 and set(result.artifacts) == {"feedback", "evaluation_attempt"}
    assert budget is None or len(result.artifacts["feedback"].encode()) <= budget
    assert load_problem(SPEC).feedback_max_bytes == FEEDBACK_MAX_BYTES  # Run binding does not mutate the singleton.
    if budget is None:
        assert result.artifacts["feedback"] == feedback
    else:
        assert result.artifacts["feedback"].startswith("λ") and result.artifacts["feedback"] != feedback
    attempt = tmp_path / "evaluation_attempts" / result.artifacts["evaluation_attempt"]
    saved = json.loads((attempt / "outcome.json").read_text())
    assert saved["result"]["details"]["feedback"] == feedback  # private record is not the prompt excerpt


@pytest.mark.parametrize("metrics", [
    {"error": 0.0, "timeout": True}, {"error": 0.0}, {},
    {"valid": 1.0, "combined_score": float("nan")},
])
def test_upstream_failure_fallbacks_are_fatal_not_candidate_rejections(metrics):
    with pytest.raises(RuntimeError, match="Trusted evaluator"):
        admit_evaluated(None, SimpleNamespace(metrics=metrics), 0)
    assert admit_evaluated(None, SimpleNamespace(metrics={"valid": 1.0, "combined_score": .45}), 0) is True


def test_infrastructure_error_aborts_instead_of_zero_fitness(tmp_path, monkeypatch):
    calls = []
    class Broken:
        def evaluate(self, source, seeds):
            calls.append((source, tuple(seeds)))
            raise RuntimeError("GPU unavailable")
    program = context(tmp_path, monkeypatch, Broken())
    program.write_text("irrelevant")
    with pytest.raises(RuntimeError, match="GPU unavailable"):
        evaluator.evaluate(program)
    assert calls == [("irrelevant", (42,))] * 3
    assert len(list((tmp_path / "evaluation_attempts").glob("*/outcome.json"))) == 3
    assert (tmp_path / "FATAL.json").exists()
    failure = json.loads((tmp_path / "infrastructure_failure/failure.json").read_text())
    assert failure["exception_type"] == "RuntimeError" and failure["reason"] == "GPU unavailable"


def test_infrastructure_retries_same_code_and_seeds_then_recovers(tmp_path, monkeypatch):
    calls = []
    class Transient:
        def evaluate(self, code, seeds):
            calls.append((code, tuple(seeds)))
            assert not (tmp_path / 'FATAL.json').exists()
            if len(calls) < 3:
                raise ConnectionError('temporary transport failure')
            return {'combined_score': .4}, {'evaluation': 'successful-invocation'}
    program = context(tmp_path, monkeypatch, Transient())
    program.write_text('same candidate')
    result = evaluator.evaluate(program)
    assert result.metrics['combined_score'] == .4 and result.metrics['valid'] == 1
    assert calls == [('same candidate', (42,))] * 3
    requests = [json.loads(p.read_text()) for p in (tmp_path / 'evaluation_attempts').glob('*/request.json')]
    requests.sort(key=lambda r: r['context']['infrastructure_attempt'])
    assert [r['context']['infrastructure_max_attempts'] for r in requests] == [3, 3, 3]
    assert [r['context']['retry_of'] for r in requests] == [None, requests[0]['attempt_id'], requests[1]['attempt_id']]
    assert not (tmp_path / 'FATAL.json').exists()


@pytest.mark.parametrize("score", [1.5, -0.2, float("nan"), None])
def test_score_contract_violation_aborts_without_retry(tmp_path, monkeypatch, score):
    calls = []
    class Broken:
        def evaluate(self, code, seeds):
            calls.append(code)
            return {"combined_score": score}, {}
    program = context(tmp_path, monkeypatch, Broken())
    program.write_text("irrelevant")
    with pytest.raises(EvaluatorContractError, match="score contract"):
        evaluator.evaluate(program)
    assert calls == ["irrelevant"]  # a deterministic problem bug, not a transient failure
    outcome, = (tmp_path / "evaluation_attempts").glob("*/outcome.json")
    assert json.loads(outcome.read_text())["status"] == "contract_violation"
    assert (tmp_path / "FATAL.json").exists()


def test_valid_zero_score_is_admitted_not_fatal(tmp_path, monkeypatch):
    class Worst:
        def evaluate(self, code, seeds):
            return {"combined_score": 0.0}, {}
    program = context(tmp_path, monkeypatch, Worst())
    program.write_text("irrelevant")
    metrics = evaluator.evaluate(program).metrics
    assert metrics["valid"] == 1.0 and metrics["combined_score"] == 0.0
    assert admit_evaluated(None, SimpleNamespace(metrics=metrics), 0) is True
    assert not (tmp_path / "FATAL.json").exists()


def test_problem_data_drift_is_fatal(tmp_path, monkeypatch):
    program = context(tmp_path, monkeypatch)
    settings = json.loads((tmp_path / "context.json").read_text())
    (tmp_path / "context.json").write_text(json.dumps({**settings, "provenance": {"data_sha256": "old"}}))
    program.write_text("def features(x):\n    return ['x'], [x]\n")
    with pytest.raises(RuntimeError, match="changed during search"):
        evaluator.evaluate(program)
    assert (tmp_path / "FATAL.json").exists()
