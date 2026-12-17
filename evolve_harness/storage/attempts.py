"""Immutable per-invocation records, separate from problem-owned evidence/caches.

A request without an outcome means the invocation was interrupted or is still running.
These private records never become prompt feedback. No evaluator signature changes.
"""
from pathlib import Path
import json
import math
import tempfile

from evolve_harness.problem import InvalidCandidate
from .records import digest, private_text, record_failure, save_json, timestamp


class EvaluatorContractError(RuntimeError):
    """A trusted evaluator returned a score outside its contract: a deterministic problem bug.

    Never retried and never a candidate rejection; the campaign stops.
    """


def score_violation(metrics):
    """Why metrics break the score contract, or None. 0 is a valid worst score; ``valid`` marks invalidity."""
    score = metrics.get("combined_score")
    if isinstance(score, (int, float)) and math.isfinite(score) and 0 <= score <= 1:
        return None
    return f"combined_score must be a finite number in [0, 1], got {score!r:.80}"


def record_call(root, *, phase, code, context, call):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="attempt-", dir=root))
    attempt_id = directory.name
    source = private_text(code) if code is not None else None
    if source is not None:
        (directory / "source.py").write_text(source)
    save_json(directory / "request.json", {
        "attempt_id": attempt_id, "phase": phase, "started_at": timestamp(),
        "code_sha256": digest(code) if code is not None else None,
        "source_redacted": source != code,
        "context": json.loads(private_text(json.dumps(context))),
    })
    try:
        result = call()
        # Capture returned facts now: a later identical call may replace problem-owned evidence.
        payload = json.loads(private_text(json.dumps(result, allow_nan=False)))
        save_json(directory / "outcome.json", {"attempt_id": attempt_id, "status": "complete",
                                                "finished_at": timestamp(), "result": payload})
    except BaseException as error:
        failure = record_failure(directory / "failure", error)
        save_json(directory / "outcome.json", {
            "attempt_id": attempt_id, "status": "invalid_candidate" if isinstance(error, InvalidCandidate)
            else "contract_violation" if isinstance(error, EvaluatorContractError)
            else "infrastructure_error" if isinstance(error, Exception) else "interrupted",
            "finished_at": timestamp(), "exception_type": failure["exception_type"],
        })
        error.evaluation_attempt = attempt_id
        raise
    return result, attempt_id


DEFAULT_INFRASTRUCTURE_ATTEMPTS = 3  # Total invocations, including the initial attempt.


def infrastructure_attempts(value):
    if type(value) is not int or value < 1:
        raise ValueError("Infrastructure attempts must be a positive integer (total attempts, not retries)")
    return value


def retry_call(root, *, phase, code, context, call, max_attempts=DEFAULT_INFRASTRUCTURE_ATTEMPTS):
    """Retry only unscored evaluator failures; retain each invocation, never repair code.

    The problem must finish disposing of its workers before returning/raising.
    Candidate invalidity, score-contract violations and cancellation are not infrastructure retries.
    """
    max_attempts = infrastructure_attempts(max_attempts)
    attempts = []
    for index in range(1, max_attempts + 1):
        conditions = {**context, "infrastructure_attempt": index, "infrastructure_max_attempts": max_attempts,
                      "retry_of": attempts[-1] if attempts else None}
        try:
            result, attempt_id = record_call(root, phase=phase, code=code, context=conditions, call=call)
        except (InvalidCandidate, EvaluatorContractError):
            raise
        except Exception as error:
            attempts.append(getattr(error, "evaluation_attempt", None))
            if index == max_attempts:
                error.evaluation_attempts = attempts
                error.details = {**getattr(error, "details", {}), "evaluation_attempts": attempts,
                                 "infrastructure_attempts_exhausted": max_attempts}
                raise
        else:
            attempts.append(attempt_id)
            return result, attempts


class RecordedEvaluator:
    """Bind conditions; retry infrastructure failures with independent immutable records."""
    def __init__(self, evaluator, directory, phase, context, *, max_attempts=DEFAULT_INFRASTRUCTURE_ATTEMPTS):
        self.evaluator, self.directory, self.phase = evaluator, Path(directory), phase
        self.context = json.loads(json.dumps(context))
        self.max_attempts = infrastructure_attempts(max_attempts)

    def evaluate(self, code, seeds):
        seeds = tuple(seeds)
        context = {**self.context, "seeds": list(seeds)}

        def call():
            metrics, details = self.evaluator.evaluate(code, seeds)
            if details is not None and not isinstance(details, dict):
                raise RuntimeError("Trusted evaluator returned malformed details")
            if {"error", "timeout"} & metrics.keys():
                raise RuntimeError("Trusted evaluator returned a timeout or error")
            violation = score_violation(metrics)
            if violation is not None:
                raise EvaluatorContractError(f"Trusted evaluator broke the score contract: {violation}")
            return {"metrics": metrics, "details": details}

        result, attempts = retry_call(self.directory, phase=self.phase, code=code, context=context,
                                      call=call, max_attempts=self.max_attempts)
        attempt_id = attempts[-1]
        metrics = result["metrics"]
        if "sample_index" in context:
            metrics = {**metrics, "fitness_epoch": context["sample_index"], "fitness_is_stale": 0.0,
                       "evaluation_iteration": context["proposal_index"]}
        return metrics, {**(result["details"] or {}), "evaluation_attempt": attempt_id,
                         "evaluation_attempts": attempts}

    def __getattr__(self, name):
        if name == "evaluator":
            raise AttributeError(name)
        return getattr(self.evaluator, name)
