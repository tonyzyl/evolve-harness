"""Order proposal commits, bound concurrency, and dispose of interrupted work."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import signal

from openevolve import EvolutionFailedError
from openevolve.controller import AllCandidatesRejected, AllProposalsSpent

from evolve_harness.storage.records import record_failure, save_json


class PauseRequested(Exception):
    """Stop the outer campaign without consuming an uncommitted proposal."""


def generation_failures(directory, *, authoring_timeout=False):
    """Preserve genuine provider errors. A confirmed authoring timeout may cancel an in-flight request."""
    statuses = (json.loads(path.read_text()) for path in sorted(Path(directory).glob("generations/*/status.json")))
    return [status["exception_type"] for status in statuses
            if (status['state'] == 'cancelled' and not authoring_timeout) or
               (status['state'] == 'error' and not status.get('model_output_fault'))]


def _check_proposal_failures(directory, *, authoring_timeout=False):
    if (directory / "FATAL.json").exists():
        raise RuntimeError("Trusted evaluator failed; no winner will be published")
    failed = generation_failures(directory, authoring_timeout=authoring_timeout)
    if failed:
        raise RuntimeError(f"LLM generation failed after retries ({', '.join(failed)}); no winner will be published")


async def _run_one(controller, directory):
    try:
        await controller.run(iterations=1)
    except AllCandidatesRejected:
        # A spent proposal, not a failed campaign. Still check the private journals.
        pass
    except AllProposalsSpent:
        # One iteration per controller. The authoring clock (not the provider) can cancel its pending request.
        _check_proposal_failures(directory, authoring_timeout=True)
        return
    except EvolutionFailedError:
        _check_proposal_failures(directory)
        raise  # Unknown or unjournaled failures are fatal too.
    _check_proposal_failures(directory)


async def run_batch(launches, *, timeout):
    """Run one-proposal controllers concurrently; apply their results in launch order.

    ``launches`` lists ``(directory, launch)`` pairs; ``launch()`` returns a controller
    that has not started. Each controller chooses its island and parent, and its
    workers capture the environment, before the next is launched, so every parent
    comes from the population as it stood when the batch began. Every result
    waits for all batch parents to be selected, then for the preceding proposal
    to finish successfully. Even an immediately ready first result cannot change
    another proposal's parent; population history ignores completion order. Campaign-level
    signals, the deadline and any failure stop the whole batch; nothing in it is
    committed.
    """
    directories = [Path(directory) for directory, _ in launches]
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    interrupted = False
    tasks = []
    parents_ready = asyncio.Event()
    def pause(signum, frame):
        nonlocal interrupted
        interrupted = True
        for task in tasks:
            task.cancel()
    try:
        for directory, launch in launches:
            controller = launch()
            if controller.island_selector is None:
                raise ValueError("Batched proposals need an island selector")
            chosen = []
            def select(context, choose=controller.island_selector, chosen=chosen):
                chosen.append(context.iteration)
                return choose(context)
            controller.island_selector = select
            async def gate(iteration, ahead=tasks[-1] if tasks else None, original=controller.result_gate):
                # Even an immediately completed first future must not alter the
                # population until every parent in this batch has been selected.
                await parents_ready.wait()
                if ahead is not None:
                    await asyncio.shield(ahead)
                if original is not None:
                    await original(iteration)
            controller.result_gate = gate
            tasks.append(asyncio.create_task(_run_one(controller, Path(directory))))
            # Upstream registers its signal handlers, starts its workers and chooses the
            # parent before its first await; the batch relies on that, so verify it.
            await asyncio.sleep(0)
            if not chosen:
                if tasks[-1].done():
                    tasks[-1].result()
                raise RuntimeError("Controller yielded before choosing its parent")
        # Replace upstream's handlers with cancellation of the whole batch, so the
        # outer loop cannot mistake graceful shutdown for completed iterations.
        for sig in previous:
            signal.signal(sig, pause)
        parents_ready.set()
        done, pending = await asyncio.wait(tasks, timeout=timeout, return_when=asyncio.FIRST_EXCEPTION)
        if interrupted:
            raise PauseRequested("Campaign signal interrupted the uncommitted proposal")
        for task in tasks:
            if task in done:
                if task.cancelled():
                    raise RuntimeError("A proposal controller was cancelled")
                if task.exception() is not None:
                    raise task.exception()
        if pending:
            raise TimeoutError(f"Proposal batch exceeded its {timeout} s deadline")
    except PauseRequested:
        for directory in directories:
            save_json(directory / "PAUSED.json", {"reason": "User signal; retry from committed checkpoint"})
        raise
    except BaseException as error:
        for directory in directories:
            record_failure(directory / "controller_failure", error)
            if not (directory / "FATAL.json").exists():
                save_json(directory / "FATAL.json", {
                    "error": "Proposal aborted; no winner will be published",
                    "exception_type": type(error).__name__, "deadline_seconds": timeout,
                })
        raise
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


async def run_proposal(controller, directory, *, timeout):
    """One proposal: a batch of one."""
    await run_batch([(directory, lambda: controller)], timeout=timeout)


def ordered_map(function, items, workers, *, progress=None):
    """function(item) for each item, up to ``workers`` at a time; results in item order."""
    if workers == 1:
        results = []
        for item in items:
            results.append(function(item))
            if progress is not None:
                progress(len(results))
        return results
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(function, item) for item in items]
        try:
            for done, future in enumerate(as_completed(futures), 1):
                future.result()
                if progress is not None:
                    progress(done)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
        return [future.result() for future in futures]
