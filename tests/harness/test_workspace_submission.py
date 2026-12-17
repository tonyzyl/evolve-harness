"""Submission is a problem contract, not an ML-specific tool protocol."""
import asyncio
from dataclasses import replace
from functools import partial
import json
from types import SimpleNamespace

import pytest

from evolve_harness.campaign import cli, runner
from evolve_harness.prompting.offspring_notes import OffspringNotes, SiblingFeedback
from evolve_harness.storage.records import digest, save_json, sha256
from evolve_harness.workspace import TypedSubmission, WorkspaceSession
from evolve_harness.workspace.tree import unpack
from harness_offline import OfflineLLM, offline_config
from workspace_problem.policy import PROBLEM


def reply(*calls, turn):
    return {'role': 'assistant', 'tool_calls': [{'id': f'{turn}-{i}', 'type': 'function', 'function': {
        'name': name, 'arguments': args if isinstance(args, str) else json.dumps(args)}}
        for i, (name, args) in enumerate(calls)]}


class PolicyModel(OfflineLLM):
    supports_workspace_tools = True

    async def generate_with_context(self, system_message, messages, *, tools, **kwargs):
        schema = tools[-1]['function']['parameters']
        assert schema == {'type': 'object', 'properties': {}, 'required': [], 'additionalProperties': False}
        assert not any(k in system_message + messages[0]['content'] for k in
                       ('batch_size', 'optimizer_steps', 'max_examples', 'ranks', 'trainer'))
        results = [m['content'] for m in messages if m['role'] == 'tool']
        if not results:
            return reply(('read', {'path': 'policy.py'}), turn=1)
        if len(results) == 1:
            new = results[0].replace('return 0', 'return int(obs["sensor"] > 0)') + '# checked\n'
            return reply(('edit', {'path': 'policy.py', 'old': results[0], 'new': new}),
                         ('edit', {'path': 'scratch.txt', 'old': '', 'new': 'throwaway'}),
                         ('submit', {'batch_size': 1}), ('submit', {}), turn=2)
        if results[-1].startswith('Rejected: Only policy.py'):
            assert 'Incorrect submit arguments' in results[-2]
            return reply(('bash', {'command': 'rm scratch.txt && PYTHONPATH=/work python /fixtures/check.py'}), turn=3)
        if results[-1] == 'Edited ignored':  # A rejected duplicate does not skip trailing calls.
            assert results[-2].startswith('Rejected: This source')
            return reply(('bash', {'command': 'rm ignored'}),
                         ('edit', {'path': 'policy.py', 'old': 'def choose_action', 'new': '# distinct\ndef choose_action'}),
                         ('submit', {}), turn=5)
        assert 'fixture passed' in results[-1]
        return reply(('submit', {}), ('edit', {'path': 'ignored', 'old': '', 'new': 'not frozen'}), turn=4)


def test_policy_submit_checkpoint_resume_and_score(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'load_llm_config', partial(offline_config, client=PolicyModel))
    before, after = tmp_path/'before', tmp_path/'after'
    common = ['--problem', 'workspace_problem.policy:PROBLEM']
    run_batch = runner.run_batch
    async def pause(launches, **kwargs):
        await run_batch(launches, **kwargs)
        save_json(before/'pause_requested.json', {})
    monkeypatch.setattr(runner, 'run_batch', pause)
    cli.main([*common, '--run', '--output', str(before), '--iterations', '2', '--num-islands', '1', '--final-repetitions', '1'])
    ancestor = {p: sha256(p) for p in before.rglob('*') if p.is_file()}
    monkeypatch.setattr(runner, 'run_batch', run_batch)
    with monkeypatch.context() as change:
        change.setattr(type(PROBLEM.workspace({}).contract), 'contract_id', 'different-policy-rules')
        with pytest.raises(ValueError, match='retain its workspace protocol'):
            cli.main([*common, '--resume-from', str(before), '--output', str(after)])
    cli.main([*common, '--resume-from', str(before), '--output', str(after), '--run'])
    assert ancestor == {p: sha256(p) for p in before.rglob('*') if p.is_file()}
    decl = json.loads((after/'manifest.json').read_text())['workspace']['submission_contract']
    assert decl['id'] == 'single-policy-file' and not decl['parameters']['properties']
    child = (after/'selected_workspace.json').read_text()
    files, args = unpack(child, None)
    assert set(files) == {'policy.py'} and args == {} and 'int(obs["sensor"] > 0)' in files['policy.py']
    receipts = [json.loads(p.read_text()) for root in (before, after) for p in root.glob('epoch_*/proposal_*/generations/submission.json')]
    assert len(receipts) == 2 and all(r['submission'] == {} for r in receipts)
    assert digest(child) in {r['child_sha256'] for r in receipts}
    scores = [json.loads(p.read_text()) for root in (before, after) for p in root.glob('evaluation_attempts/*/outcome.json')]
    assert scores and all(s['status'] == 'complete' for s in scores)
    assert json.loads((after/'selection.json').read_text())['code_sha256'] == digest(child)
    assert any(s['result']['metrics']['combined_score'] == 1. for s in scores)


def test_typed_submission_schema_is_the_validated_contract(tmp_path, monkeypatch):
    pydantic = pytest.importorskip('pydantic', minversion='2')
    from typing import Literal
    class Options(pydantic.BaseModel, extra='forbid'):
        mode: Literal['left', 'right']
        threshold: int = pydantic.Field(ge=0)
    class Args(pydantic.BaseModel, extra='forbid'):
        options: Options
        enabled: bool = False
        label: str | None = None

    secret = 'offline-policy-credential'
    monkeypatch.setenv('OR_KEY', secret)
    baseline = {'options': {'mode': 'left', 'threshold': 1}, 'label': None}
    contract = TypedSubmission(contract_id='threshold-policy', model=Args, baseline=baseline)
    spec = replace(PROBLEM.workspace({}), submission=contract, max_turns=2)
    published = spec.protocol(None)['submission_contract']['parameters']
    assert published == Args.model_json_schema() and '$defs' in published
    parent = spec.seed(None)
    sess = WorkspaceSession(spec, None, tmp_path)
    args = {'options': {'mode': 'right', 'threshold': 0}, 'enabled': True}
    async def generate(system, messages, *, tools):
        assert tools[-1]['function']['parameters'] == published
        if len(messages) == 1:
            return reply(('submit', '{"options":{"mode":"left","mode":"right","threshold":0}}'),
                         ('submit', {**args, 'enabled': 1}), ('submit', {**args, 'extra': 1}),
                         ('submit', {'options': {**args['options'], 'threshold': -1}}),
                         ('submit', {**args, 'enabled': float('nan')}), ('submit', {**args, 'label': secret}),
                         ('submit', baseline), turn=1)
        errors = [m['content'] for m in messages if m['role'] == 'tool']
        assert len(errors) == 7 and all(e.startswith('Rejected:') for e in errors)
        assert secret not in json.dumps(messages) and 'credentials' in errors[-2]
        assert 'Duplicate' in errors[0] and 'enabled' in errors[1] and 'threshold' in errors[3]
        assert 'Final model turn' in messages[-1]['content'] and 'optimizer' not in messages[-1]['content']
        assert not (tmp_path/'submission.json').exists()
        return reply(('submit', args), turn=2)
    artifact = asyncio.run(sess.run(generate, sess.prompt('task', parent, {}), parent))
    assert unpack(artifact, None) == (spec.files, args)  # no coercion, injected defaults, or plan-only duplicate
    _, typed = spec.unpack_submission(artifact, None)
    assert typed.enabled is True and typed.options.mode == 'right'
    # Optional fields can be added, removed (even a null), or changed without dumping structured payloads to siblings.
    child = SimpleNamespace(parent_id='p', code=artifact, metrics={'valid': 0, 'combined_score': 0})
    failures, observations = OffspringNotes(), SiblingFeedback()
    failures.record(1, ('p', parent), child, {'validity': 'bad action'}, workspace=True, source_limit=None)
    observations.record(2, ('p', parent), child, 'public result', {'sample_index': 1}, workspace=True, source_limit=None)
    assert failures.by_parent['p'][0]['plan_changes']['label'] == {'removed': None}
    for history in (failures, observations):
        text = history.render('p')
        assert all(x in text for x in ('enabled: added', 'label: removed', 'options: changed'))
        assert 'threshold' not in text
