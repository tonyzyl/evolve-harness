"""Generate the first parents from the problem's API contract, without a seed program."""
from __future__ import annotations

import ast
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re

from openevolve.llm.ensemble import LLMEnsemble

from evolve_harness.evaluation.callback import INVALID_SCORE
from evolve_harness.problem import InvalidCandidate
from evolve_harness.prompting.compact import FEEDBACK_MAX_BYTES, feedback_artifacts
from evolve_harness.prompting.rationale import RATIONALE_REQUEST, bounded_rationale, extract_rationale
from evolve_harness.storage.records import digest, save_json

logger = logging.getLogger(__name__)

# warm-first: the first request goes alone so the others can reuse the provider's cached prompt prefix.
REQUEST_ORDERS = ("warm-first", "sequential")


@dataclass(frozen=True)
class Start:
    """An accepted starting program; ``details`` is the evaluator's return, including any rating games."""
    code: str
    metrics: dict
    metadata: dict
    artifacts: dict
    details: dict


class _Scores:
    """Evaluate each distinct source once, at most ``workers`` at a time; identical sources share the outcome."""
    def __init__(self, evaluator, seeds, workers):
        self.evaluator, self.seeds = evaluator, seeds
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.tasks, self.owners = {}, {}

    async def score(self, code, owner):
        """(metrics, details) and, when another start's evaluation is shared, that start's name.

        Every start sharing a source receives its exception, including ``InvalidCandidate``.
        """
        if code not in self.tasks:
            self.tasks[code] = asyncio.get_running_loop().run_in_executor(self.pool, self.evaluator.evaluate, code, self.seeds)
            self.owners[code] = owner
        return await self.tasks[code], (None if self.owners[code] == owner else self.owners[code])


async def _together(coroutines, scores):
    """Await every start; the first failure cancels the rest, shared evaluations included, and propagates unchanged."""
    tasks = [asyncio.ensure_future(coroutine) for coroutine in coroutines]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        pending = [*tasks, *scores.tasks.values()]
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        raise
    finally:
        # Cancelling an asyncio Future cannot stop an already running evaluator.
        # Wait for disposal/evidence writes before the caller releases run ownership.
        scores.pool.shutdown(wait=True, cancel_futures=True)


def initial_request(problem):
    return problem.initial_request().rstrip("\n") + "\n\n" + RATIONALE_REQUEST


def parse_module(response, *, entrypoint, max_bytes):
    # Fences, prose and the rationale are not part of the submitted program.
    if not isinstance(response, str):
        raise InvalidCandidate("Initialization response is absent")
    blocks = re.findall(r"```python\s*\n(.*?)```", response, flags=re.DOTALL)
    if len(blocks) != 1:
        raise InvalidCandidate("Return exactly one complete Python fenced block")
    code = blocks[0].strip() + "\n"
    if max_bytes is not None and len(code.encode()) > max_bytes:
        raise InvalidCandidate(f"Program exceeds the {max_bytes}-byte source limit")
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        raise InvalidCandidate("The generated module is not valid Python syntax") from None
    name = entrypoint.split("(", 1)[0]
    if not any(isinstance(node, ast.FunctionDef) and node.name == name for node in tree.body):
        raise InvalidCandidate(f"Define a top-level {entrypoint} function")
    # Parsing is not a sandbox: execution happens only inside the evaluator's boundary.
    return code


async def initialize(config, evaluator, directories, seeds, *, problem, max_attempts=3, feedback_max_bytes=None,
                     workers=1, requests="warm-first"):
    """One start per directory: the first valid program of its own conversation, even below reference fitness.

    Every conversation opens with the same request, so starts differ only by the model's sampling. With
    ``warm-first`` the first request goes alone and the other conversations start when its reply arrives;
    ``sequential`` sends one request at a time. Each reply is evaluated as soon as it arrives, up to ``workers``
    at a time, and identical sources are evaluated once. Repairs are bounded per start. A start still invalid
    after ``max_attempts`` replies is ``None``: its attempts stay recorded with score 0 and the other starts
    continue; only when every start fails is evolution not started. No invalid program is inserted into
    OpenEvolve. Model or evaluator infrastructure errors propagate and cancel the other starts; only candidate
    validity failures are repaired.
    """
    if max_attempts < 1:
        raise ValueError("Initialization attempts must be positive")
    if requests not in REQUEST_ORDERS:
        raise ValueError(f"Initialization requests must be one of {', '.join(REQUEST_ORDERS)}")
    directories = [Path(directory) for directory in directories]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=False)
    request = initial_request(problem)
    noun = problem.candidate_noun
    feedback_limit = problem.feedback_max_bytes if feedback_max_bytes is None else feedback_max_bytes
    scores = _Scores(evaluator, seeds, workers)
    warm, queue = asyncio.Event(), asyncio.Lock()

    async def generate(ensemble, messages, index):
        if requests == "sequential":
            async with queue:
                return await ensemble.generate_with_context(system_message=config.prompt.system_message, messages=messages)
        if index:
            await warm.wait()
        response = await ensemble.generate_with_context(system_message=config.prompt.system_message, messages=messages)
        warm.set()
        return response

    async def start(index, directory):
        ensemble = LLMEnsemble(config.llm.models)  # one per start: concurrent calls never share usage records
        messages = [{"role": "user", "content": request}]
        try:
            for attempt in range(1, max_attempts + 1):
                response = await generate(ensemble, messages, index)
                # This transcript contains only the API contract, LM code and coarse
                # validity feedback: no data rows, predictions, IDs or labels.
                save_json(directory / f"attempt_{attempt}.json", {
                    "messages": messages, "response": response,
                    "usage": ensemble.last_usage,
                })
                rationale = extract_rationale(response)
                try:
                    code = parse_module(response, entrypoint=problem.entrypoint, max_bytes=problem.max_source_bytes)
                    (metrics, details), owner = await scores.score(code, directory.name)
                except InvalidCandidate as error:
                    reason = str(error)
                    save_json(directory / f"result_{attempt}.json", {
                        "valid": False, "reason": reason, "design_rationale": rationale,
                        **({"evaluation_attempt": error.evaluation_attempt} if hasattr(error, "evaluation_attempt") else {}),
                        "metrics": {"valid": 0.0, "combined_score": INVALID_SCORE},
                    })
                    messages.extend([
                        {"role": "assistant", "content": response},
                        {"role": "user", "content": f"Invalid {noun}: {reason}. Score: 0; ineligible as a parent. Repair it and return a fresh design rationale followed by the complete module."},
                    ])
                    continue
                save_json(directory / f"result_{attempt}.json", {
                    "valid": True, "metrics": metrics, "evaluation": details.get("evaluation"),
                    "evaluation_attempt": details.get("evaluation_attempt"),
                    "code_sha256": digest(code), "design_rationale": rationale,
                    **({"duplicate_of": owner} if owner is not None else {}),
                })
                (directory / "initial_policy.py").write_text(code)
                return Start(code, metrics, {"design_rationale": rationale},
                             feedback_artifacts(details, max_bytes=feedback_limit), details)
        finally:
            for model in ensemble.models:
                client = getattr(model, "client", None)
                if client is not None:
                    client.close()
        logger.warning("No valid initial %s in %s after %d attempts; that start is left empty", noun, directory, max_attempts)
        return None

    starts = await _together([start(index, directory) for index, directory in enumerate(directories)], scores)
    if all(start is None for start in starts):
        where = " for any start" if len(directories) > 1 else ""
        raise RuntimeError(f"No valid initial {noun}{where} after {max_attempts} attempts; evolution was not started")
    return starts


async def reuse(sources, evaluator, directories, seeds, *, feedback_max_bytes=FEEDBACK_MAX_BYTES, workers=1):
    """Re-score prior valid starts without inference, keeping their notes; identical sources are scored once.

    Lets independent arms share their starts; the source directories are only read. A source start that
    produced no valid program stays empty (``None``) here too.
    """
    sources, directories = [Path(source) for source in sources], [Path(directory) for directory in directories]
    if len(sources) != len(directories):
        raise ValueError("Each reused start needs exactly one target directory")
    accepted = []
    for source in sources:
        if len(sources) > 1 and not (source / "initial_policy.py").exists():
            accepted.append(None)  # that start failed in the source run
            continue
        code = (source / "initial_policy.py").read_text()
        results = [result for path in sorted(source.glob("result_*.json"))
                   if (result := json.loads(path.read_text())).get("valid") and result.get("code_sha256") == digest(code)]
        if len(results) != 1:
            raise ValueError("Source initialization must contain exactly one valid result for its policy")
        accepted.append((code, results[0]))
    if all(item is None for item in accepted):
        raise ValueError("Source initialization holds no valid start")
    scores = _Scores(evaluator, seeds, workers)

    async def start(source, directory, item):
        if item is None:
            directory.mkdir(parents=True, exist_ok=False)
            save_json(directory / "result_reused.json", {
                "valid": False, "reason": "The source start has no valid program", "reused_from": str(source.resolve()),
                "metrics": {"valid": 0.0, "combined_score": INVALID_SCORE},
            })
            return None
        code, result = item
        rationale = bounded_rationale(result.get("design_rationale"))
        (metrics, details), owner = await scores.score(code, directory.name)
        directory.mkdir(parents=True, exist_ok=False)
        save_json(directory / "result_reused.json", {
            "valid": True, "metrics": metrics, "evaluation": details.get("evaluation"),
            "evaluation_attempt": details.get("evaluation_attempt"),
            "code_sha256": digest(code), "design_rationale": rationale,
            "reused_from": str(source.resolve()), "source_metrics": result["metrics"],
            **({"duplicate_of": owner} if owner is not None else {}),
        })
        (directory / "initial_policy.py").write_text(code)
        return Start(code, metrics, {"design_rationale": rationale},
                     feedback_artifacts(details, max_bytes=feedback_max_bytes), details)

    return await _together([start(source, directory, item)
                            for source, directory, item in zip(sources, directories, accepted)], scores)
