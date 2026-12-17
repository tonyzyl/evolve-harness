"""Offline native-tool transcript through a real search worker, Bubblewrap, and scored workspace."""
from functools import partial
import json

import pytest

from evolve_harness.campaign import cli, runner
from evolve_harness.workspace import check_adapters
from evolve_harness.workspace.tree import unpack
from harness_offline import OfflineLLM, offline_config


class ToolModel(OfflineLLM):
    supports_workspace_tools = True

    async def generate_with_context(self, system_message, messages, *, tools, **kwargs):
        turn = len([m for m in messages if m['role'] == 'tool'])
        name, args = [
            ('read', {'path': 'training.py', 'line': 1}),
            ('edit', {'path': 'training.py', 'old': 'RATE = 0.05', 'new': 'RATE = 0.5'}),
            ('bash', {'command': 'set -e; PYTHONPATH=/work python /fixtures/check.py; test ! -e /nfs/turbo; test -z "${OPENAI_API_KEY:-}"; test ! -e /dev/nvidia0; echo checked > check.txt'}),
            ('submit', {'batch_size': 3, 'optimizer_steps': 3}),
            ('submit', {'batch_size': 2, 'optimizer_steps': 2}),
        ][turn]
        if turn == 3:
            assert 'fixture passed' in messages[-1]['content']
        if turn == 4:
            assert 'exceeds cap' in messages[-1]['content']
        return {'role': 'assistant', 'content': None, 'tool_calls': [
            {'id': str(turn), 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}]}


def test_workspace_campaign_trains_the_frozen_edit(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'load_llm_config', partial(offline_config, client=ToolModel))
    root = tmp_path / 'run'
    cli.main(['--problem', 'workspace_problem.problem:PROBLEM', '--output', str(root), '--run',
                 '--iterations', '1', '--num-islands', '1', '--final-repetitions', '1'])
    proposal, = root.glob('epoch_*/proposal_*')
    requests = [json.loads(p.read_text()) for p in proposal.glob('generations/*/request.json')]
    assert sorted(len(r['messages']) for r in requests) == [1, 3, 5, 7, 9]
    assert all(r['tools'] == requests[0]['tools'] for r in requests)
    assert json.loads(requests[0]['messages'][0]['content'])['max_turns'] == 200
    protocol = json.loads((root / 'manifest.json').read_text())['workspace']
    assert protocol['max_turns'] == 200 and protocol['tool_visibility'] == {
        'read_lines': 2000, 'read_bytes': 51_200, 'search_default_matches': 100,
        'search_line_utf16_units': 500, 'search_bytes': 51_200, 'result_characters': None}
    child, plan = unpack((root / 'selected_workspace.json').read_text(), 64000)
    parent, _ = unpack((root / 'initialization/initial_workspace.json').read_text(), 64000)
    assert plan == {'batch_size': 2, 'optimizer_steps': 2} and child['model.py'] == parent['model.py']
    assert 'RATE = 0.5' in child['training.py'] and child['check.txt'] == 'checked\n'
    assert json.loads((proposal / 'generations/submission.json').read_text())['turn'] == 5
    assert json.loads((root / 'selection.json').read_text())['kind'] == 'candidate'


class FounderModel(OfflineLLM):
    """All islands initially try the same proposals, exercising the shared source reservation."""
    supports_workspace_tools = True

    async def generate_with_context(self, system_message, messages, *, tools, **kwargs):
        results = [m['content'] for m in messages if m['role'] == 'tool']
        if not results:
            name, args = 'submit', {'batch_size': 1, 'optimizer_steps': 2}  # plan-only: not a new start
        elif results[-1].startswith('Rejected:'):
            idx = sum(r.startswith('Rejected:') for r in results)
            old = 'RATE = 0.05' if idx == 1 else f'RATE = 0.{idx - 1}'
            name, args = 'edit', {'path': 'training.py', 'old': old, 'new': f'RATE = 0.{idx}'}
        else:
            assert results[-1] == 'Edited training.py'
            name, args = 'submit', {'batch_size': 2, 'optimizer_steps': 2}
        return {'role': 'assistant', 'content': None, 'tool_calls': [{'id': str(len(results)), 'type': 'function',
                'function': {'name': name, 'arguments': json.dumps(args)}}]}


def test_three_independent_source_founders_before_expensive_fits(tmp_path):
    import asyncio
    from dataclasses import replace
    from workspace_problem.problem import PROBLEM
    from evolve_harness.workspace.starts import initialize_workspaces

    spec = replace(PROBLEM.workspace({}), distinct_island_starts=True, max_turns=7)
    limit, fits = PROBLEM.max_source_bytes, []
    class Evaluator:
        def evaluate(self, code, seeds):
            fits.append(unpack(code, limit)[0]['training.py'])
            return {'combined_score': .5}, {}
    directories = [tmp_path / f'island_{i}' for i in range(3)]
    starts = asyncio.run(initialize_workspaces(offline_config(client=FounderModel), spec, parent=spec.seed(limit),
        metrics={'combined_score': .5}, artifacts={}, limit=limit, evaluator=Evaluator(), directories=directories,
        seeds=[42], max_attempts=1, requests='warm-first', workers=1, feedback_max_bytes=4000))
    assert len(set(fits)) == len(fits) == len(starts) == 3 and spec.files['training.py'] not in fits
    assert all(s.code == (d / 'initial_workspace.json').read_text() for s, d in zip(starts, directories))
    requests = [json.loads(p.read_text()) for p in tmp_path.glob('island_*/attempt_1/generations/*/request.json')]
    assert any(r['messages'][-1]['content'].startswith('Final model turn:') for r in requests)
    assert len({r['messages'][0]['content'] for r in requests}) == 1  # independent identical opening, cache eligible


def test_turn_budget_is_per_workspace():
    from dataclasses import replace
    from workspace_problem.problem import PROBLEM

    spec = PROBLEM.workspace({})
    assert replace(spec, max_turns=201).protocol(PROBLEM.max_source_bytes)['max_turns'] == 201
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match='turn'):
            replace(spec, max_turns=invalid).protocol(PROBLEM.max_source_bytes)


def test_uncapped_tool_batch_freezes_at_first_valid_submit(tmp_path):
    import asyncio
    from dataclasses import replace
    from workspace_problem.problem import PROBLEM
    from evolve_harness.workspace import WorkspaceSession

    spec = PROBLEM.workspace({})
    assert PROBLEM.max_source_bytes is None and spec.shell_seconds is None
    assert replace(spec, shell_seconds=301).protocol(None)['shell_seconds'] == 301
    path = 'dir/' * 61 + 'large.py'
    files = {f'f{i}.py': '# empty\n' for i in range(300)}
    spec = replace(spec, files={**files, path: '#' + 'x' * 1_100_000})
    parent = spec.seed(None)
    assert len(parent.encode()) > 1024**2
    session = WorkspaceSession(spec, None, tmp_path)
    plan = {'batch_size': 1, 'optimizer_steps': 2}
    calls = [('list', {}), ('read', {'path': path, 'line': 1}), ('list', {}),
             ('submit', {**plan, 'batch_size': 999}), ('bash', {'command': 'printf before > edit.txt'}),
             ('submit', plan), ('bash', {'command': 'printf after > edit.txt'})]
    async def generate(*args, **kwargs):
        return {'role': 'assistant', 'tool_calls': [
            {'id': str(i), 'function': {'name': name, 'arguments': json.dumps(arguments)}}
            for i, (name, arguments) in enumerate(calls)]}
    child = asyncio.run(session.run(generate, session.prompt('task', parent, {}), parent))
    assert unpack(child, None) == ({**spec.files, 'edit.txt': 'before'}, plan)
    assert json.loads((tmp_path / 'submission.json').read_text())['turn'] == 1


def test_tool_results_use_per_tool_windows_not_a_shared_character_cut():
    import asyncio
    from dataclasses import replace
    from workspace_problem.problem import PROBLEM
    from evolve_harness.workspace import WorkspaceSession

    # The read and the listing both exceed the former common result cap.
    lines = [f'match line {i:04d}' for i in range(1, 2004)]
    files = {'source.py': '\n'.join(lines), **{f'{i:04d}_' + 's' * 170: '' for i in range(100)}}
    spec = replace(PROBLEM.workspace({}), files=files)
    parent = spec.seed(None)
    session = WorkspaceSession(spec, None)
    calls = [('read', {'path': 'source.py'}), ('read', {'path': 'source.py', 'offset': 2001}),
             ('search', {'text': 'match'}), ('search', {'text': 'match', 'limit': 1200}), ('list', {})]
    def reply(batch):
        return {'role': 'assistant', 'tool_calls': [{'id': str(i) + name, 'function': {
            'name': name, 'arguments': json.dumps(args)}} for i, (name, args) in enumerate(batch)]}
    async def generate(system, messages, **kwargs):
        if len(messages) == 1:
            return reply(calls)
        first, second, hits, all_hits, listing = [m['content'] for m in messages if m['role'] == 'tool']
        assert first.split('\n\n') == ['\n'.join(lines[:2000]), '[Showing lines 1-2000 of 2003. Use offset=2001 to continue.]']
        assert second == '\n'.join(lines[2000:])
        assert len(hits.split('\n\n')[0].splitlines()) == 100 and 'Use limit=200' in hits
        assert len(all_hits.split('\n\n')[0].splitlines()) == 1200 and 'source.py:1200: match line 1200' in all_hits
        assert 'Use limit=2400' in all_hits and '50.0KB limit reached' not in all_hits
        assert listing == '\n'.join(sorted(files)) and len(listing) > 16_384
        return reply([('submit', {'batch_size': 1, 'optimizer_steps': 2})])
    asyncio.run(session.run(generate, session.prompt('test', parent, {}), parent))


def test_visibility_windows_measure_bytes_and_never_split_unicode():
    from evolve_harness.workspace.visibility import read_text, search_text

    read = partial(read_text, 'f.py')
    line = 'λ' * 25_600
    assert read(line) == line
    page = read(line + '\nnext')
    assert page.startswith(line + '\n\n[') and 'offset=2' in page and '50.0KB limit' in page
    assert "sed -n '1p' f.py | head -c 16384" in read(line + 'λ')
    assert 'offset=2' in read('one\ntwo', limit=1)
    assert read('a\n' * 2000) == 'a\n' * 2000
    hits = search_text({'f': '\n'.join(['a' * 499 + '😀needle'] * 100)}, 'needle')
    body, notices = hits.split('\n\n')
    assert body.splitlines()[0] == 'f:1: ' + 'a' * 499 + '... [truncated]'
    assert len(body.encode()) <= 51_200 and '50.0KB limit' in notices and '500 chars' in notices
    assert 'matches limit reached' not in notices  # exactly 100 matches, not 101


def test_unsupported_adapter_refused_without_constructing_client():
    with pytest.raises(ValueError, match='tool-capable'):
        check_adapters(offline_config())
