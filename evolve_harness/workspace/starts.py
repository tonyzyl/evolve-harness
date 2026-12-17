"""Independent tool-authored island founders drawn from one supplied workspace baseline."""
from __future__ import annotations

import asyncio
from copy import deepcopy
from pathlib import Path

from openevolve.llm.base import ModelOutputError
from openevolve.llm.ensemble import LLMEnsemble

from evolve_harness.campaign.initialization import Start, _Scores, _together
from evolve_harness.problem import InvalidCandidate
from evolve_harness.prompting.compact import feedback_artifacts
from evolve_harness.storage.journal import record_generations
from evolve_harness.storage.records import digest, save_json
from evolve_harness.workspace import WorkspaceRejected, WorkspaceSession, check_adapters, workspace_source_id
from evolve_harness.workspace.service import ServiceTimeout


async def author_start(config, workspace, *, parent, metrics, artifacts, limit, directory, reserved, draw,
                       first_reply=None, repair=None):
    """One bounded conversation, no evaluator or scheduler. Each attempt has private, separate journals."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    check_adapters(config)
    recorded = record_generations(deepcopy(config), directory / 'generations')
    ensemble = LLMEnsemble(recorded.llm.models)
    ensemble.reseed(draw)  # only affects providers/models with an explicitly configured seed
    turn = ensemble.conversation()
    session = WorkspaceSession(workspace, limit, directory)
    prompt = session.prompt(config.prompt.system_message, parent, metrics, artifacts)
    target = 'editable source files themselves, not just the submit arguments.'
    if workspace.legacy_submission:
        from evolve_harness.ml.submission import FROZEN_FOUNDER_TARGET
        target = FROZEN_FOUNDER_TARGET
    prompt['system'] += ('\n\nInitialize one island from the supplied baseline. Make a purposeful change to the '
                         f'{target} Prefer a focused, runnable first '
                         'variant. Inspect what you need, edit, and submit the changed workspace. '
                         'An accepted submit ends the attempt immediately. Other islands draw independently from this same baseline.')
    if repair:
        prompt['user'] += '\nPrevious initialization attempt was rejected: ' + repair

    async def generate(system, messages, **kwargs):
        reply = await turn(system, messages, **kwargs)
        if first_reply is not None:
            first_reply.set()
        return reply

    code = await session.run(generate, prompt, parent, reserved_sources=reserved)
    (directory / 'workspace.json').write_text(code)
    return code


async def initialize_workspaces(config, workspace, *, parent, metrics, artifacts, limit, evaluator, directories,
                                seeds, max_attempts, requests, workers, feedback_max_bytes):
    """Reject baseline copies and cross-island duplicate source trees *before* scoring. Never clone a failed start."""
    reserved = {workspace_source_id(workspace.files)}
    scores = _Scores(evaluator, seeds, workers)
    warm, queue = asyncio.Event(), asyncio.Lock()

    async def start(index, directory):
        directory = Path(directory)
        repair = None
        for attempt in range(1, max_attempts + 1):
            async def author():
                return await author_start(config, workspace, parent=parent, metrics=metrics, artifacts=artifacts,
                                          limit=limit, directory=directory / f'attempt_{attempt}', reserved=reserved,
                                          draw=-(1 + index * max_attempts + attempt - 1),
                                          first_reply=warm if index == 0 else None, repair=repair)
            try:
                try:
                    if requests == 'sequential':
                        async with queue:
                            code = await author()
                    else:
                        if index:
                            await warm.wait()
                        code = await author()
                except ServiceTimeout as error:
                    # No submitted child and no malformed reply to repair. Never catch evaluator timeouts here.
                    repair = None
                    save_json(directory / f'result_{attempt}.json', {'outcome': error.kind, 'reason': str(error)})
                    continue
                (scored, details), _ = await scores.score(code, directory.name)
            except (InvalidCandidate, WorkspaceRejected, ModelOutputError) as error:
                repair = str(error)
                save_json(directory / f'result_{attempt}.json', {'valid': False, 'reason': repair})
                continue
            (directory / 'initial_workspace.json').write_text(code)
            metadata = {'supplied_parent_sha256': digest(parent)}
            save_json(directory / f'result_{attempt}.json', {'valid': True, 'metrics': scored,
                      'code_sha256': digest(code), 'evaluation_attempt': details.get('evaluation_attempt'), **metadata})
            return Start(code, scored, metadata, feedback_artifacts(details, max_bytes=feedback_max_bytes), details)
        raise RuntimeError(f'No distinct valid workspace for island {index} after {max_attempts} attempts')

    return await _together([start(i, directory) for i, directory in enumerate(directories)], scores)
