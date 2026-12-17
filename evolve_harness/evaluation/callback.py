"""OpenEvolve callback: rebuild the problem's trusted evaluator inside each worker.

The runner writes one JSON context per proposal and points CONTEXT_ENV at it;
spawned workers inherit the environment and import the problem by its spec.
"""
from __future__ import annotations

from copy import copy
import json
import logging
import os
from pathlib import Path

from openevolve.evaluation_result import EvaluationResult

from evolve_harness.problem import InvalidCandidate, load_problem
from evolve_harness.prompting.compact import LEGACY_FEEDBACK_BYTES, feedback_artifacts, feedback_limit
from evolve_harness.prompting.offspring_notes import public_stage
from evolve_harness.storage.attempts import DEFAULT_INFRASTRUCTURE_ATTEMPTS, RecordedEvaluator
from evolve_harness.storage.records import digest, private_text, record_failure, save_json, sha256

CONTEXT_ENV = "EVOLVE_HARNESS_CONTEXT"
INVALID_SCORE = 0.0
_EVALUATOR = None
_CONTEXT = None
logger = logging.getLogger(__name__)


def league_opponents(reference):
    """The round's frozen league, verified against the hash the runner recorded."""
    path = Path(reference["file"])
    if sha256(path) != reference["sha256"]:
        raise RuntimeError("League snapshot changed during search")
    opponents = json.loads(path.read_text())["opponents"]
    if not opponents or any(digest(item["code"]) != item["source_sha256"] for item in opponents):
        raise RuntimeError("Invalid league snapshot")
    return opponents


def evaluate(program_path):
    global _EVALUATOR, _CONTEXT
    context = Path(os.environ[CONTEXT_ENV])
    settings = json.loads(context.read_text())
    try:
        feedback_max_bytes = feedback_limit(settings.get("feedback_max_bytes", LEGACY_FEEDBACK_BYTES))
        code = Path(program_path).read_text()
        class BoundEvaluator:
            def evaluate(self, source, seeds):
                global _EVALUATOR, _CONTEXT
                problem = copy(load_problem(settings["problem"]))
                problem.feedback_max_bytes = feedback_max_bytes
                problem.max_source_bytes = settings.get("max_source_bytes", problem.max_source_bytes)
                if _EVALUATOR is None or _CONTEXT != context:
                    if problem.provenance(settings["settings"]) != settings["provenance"]:
                        raise RuntimeError("Problem data/environment changed during search")
                    if problem.execution_protocol(settings["settings"]) != settings.get("execution_protocol", {}):
                        raise RuntimeError("Problem execution protocol changed during search")
                    _EVALUATOR = problem.make_evaluator(settings["settings"], Path(settings["evidence"]),
                                                        attempts=context.parent / "evaluations")
                    _CONTEXT = context
                if "rating" in settings:
                    from evolve_harness.league.scoring import worker_entry
                    if "league" in settings:
                        frozen = league_opponents(settings["league"])
                        if [item["source_sha256"] for item in frozen] != settings["rating"]["opponents"]:
                            raise RuntimeError("Rating opponents differ from the frozen league")
                    entry = worker_entry(_EVALUATOR, problem, settings["settings"],
                                         settings["rating"], settings["evaluation_context"])
                    return entry.evaluate(source, seeds)
                opponents = league_opponents(settings["league"]) if "league" in settings else None
                return (_EVALUATOR.evaluate(source, seeds, opponents) if opponents is not None
                        else _EVALUATOR.evaluate(source, seeds))
        conditions = settings.get("evaluation_context", {"seeds": settings["seeds"]})
        recorded = RecordedEvaluator(BoundEvaluator(), settings.get("evaluation_attempts", context.parent / "evaluation_attempts"),
                                     "proposal", {**conditions, "problem": settings["problem"]},
                                     max_attempts=settings.get("infrastructure_attempts", DEFAULT_INFRASTRUCTURE_ATTEMPTS))
        metrics, details = recorded.evaluate(code, settings["seeds"])
        currency = ({"fitness_epoch": settings["fitness_epoch"], "fitness_is_stale": 0.0}
                    if "fitness_epoch" in settings else {})
        artifacts = feedback_artifacts(details, max_bytes=feedback_max_bytes)
        # Explicit wider audience, independent of ordinary feedback. The coordinator consumes this
        # transient artifact before population admission; no private outcomes are opened to obtain it.
        observation = details.get('sibling_feedback') if settings.get('attach_sibling_feedback') else None
        if metrics.get('valid', 1.0) == 1.0 and isinstance(observation, str) and observation.strip():
            artifacts['sibling_feedback'] = private_text(observation)
        return EvaluationResult(metrics={**metrics, "valid": 1.0, **currency},
                                artifacts={**artifacts,
                                           "evaluation_attempt": details["evaluation_attempt"]})
    except InvalidCandidate as exc:
        reason = private_text(str(exc))
        logger.warning("Invalid candidate: %s; private records: %s", reason, context.parent / "evaluations")
        return EvaluationResult(metrics={"valid": 0.0, "combined_score": INVALID_SCORE},
                                artifacts={"validity": reason,
                                           **({"validity_stage": public_stage(getattr(exc, 'public_stage', None))}
                                              if settings.get('attach_failed_offspring') else {})})
    except Exception as error:
        # OpenEvolve catches evaluator exceptions; persist private details and a
        # durable fatal marker before it can turn an infrastructure fault into 0.
        record_failure(context.parent / "infrastructure_failure", error)
        save_json(context.parent / "FATAL.json", {"error": "Trusted evaluator failed; abort this campaign",
                                               "exception_type": type(error).__name__})
        raise
