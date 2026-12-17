"""Both authoring modes, real worker/parent selection, deterministic evaluator and model; no API calls."""
from functools import partial
import json
import re
import sys

import pytest
from openevolve.database import ProgramDatabase

from evolve_harness.campaign import cli, runner
from evolve_harness.problem import Problem
from evolve_harness.prompting.offspring_notes import SIBLING_HEADING, SiblingFeedback
from evolve_harness.storage import resume
from evolve_harness.storage.records import sha256
from evolve_harness.workspace import WorkspaceSpec
from evolve_harness.workspace.tree import unpack
from harness_offline import OfflineLLM, offline_config


class ObservationProblem(Problem):
    name, entrypoint, reference_score = 'observations', 'features(x)', None

    def __init__(self, multi):
        self.multi = multi

    def workspace(self, settings):
        if self.multi:
            return WorkspaceSpec({'model.py': '# fixed\n'}, {}, sys.prefix, 'fixture', 1, 1, 100)

    def system_message(self, currency):
        return 'Return a text edit for the fixture. ' + currency

    def make_evaluator(self, settings, evidence, *, attempts=None):
        return self

    def evaluate(self, code, seeds):
        if self.multi:
            marker = unpack(code, None)[1]['optimizer_steps'] - 2
        else:
            m = re.search(r'# from-(\d+)', code)
            marker = int(m[1]) if m else -1
        return {'combined_score': .9 if marker < 0 else 0.0, 'complexity': 1.0}, {
            'feedback': 'Parent OK' if marker < 0 else 'CHILD_OWN_ONLY', 'private': 'PRIVATE_CASE_TELEMETRY',
            'sibling_feedback': ('NOT_A_PROPOSAL' if marker < 0 else
                                 f'Observation {marker}: ' + 'λ' * 10_000 + ' END:fixture-secret-token')}


SINGLE = ObservationProblem(False)
WORKSPACE = ObservationProblem(True)


class ObserverModel(OfflineLLM):
    supports_workspace_tools = True

    async def generate_with_context(self, system_message='', messages=None, **kwargs):
        opening = messages[0]['content']
        if 'Design the first' in opening:
            return await super().generate_with_context(system_message, messages, **kwargs)
        workspace = 'tools' in kwargs
        notes = json.loads(opening).get('sibling_feedback', '') if workspace else opening
        n = len(re.findall(r'(?m)^Proposal \d+, child [a-f0-9]{12}', notes))
        if workspace:  # Valid plan-only changes are observations too.
            return {'role': 'assistant', 'tool_calls': [{'id': 'submit', 'type': 'function', 'function': {
                'name': 'submit', 'arguments': json.dumps({'batch_size': 1, 'optimizer_steps': n + 2})}}]}
        patch = f'<<<<<<< SEARCH\n    terms = [x]\n=======\n    terms = [x]  # from-{n}\n'
        if len(messages) == 1:
            return 'fixture-secret-token\n' + patch  # Must not echo a credential back in the corrected conversation.
        assert len(messages) == 3 and messages[-2]['content'] == '[REDACTED]\n' + patch
        assert 'expected >>>>>>> REPLACE' in messages[-1]['content']
        return patch + '>>>>>>> REPLACE'


def read(path):
    return json.loads(path.read_text())


@pytest.mark.parametrize('kind', ['SINGLE', 'WORKSPACE'])
def test_observations_are_committed_once_to_the_direct_parent(tmp_path, monkeypatch, kind):
    monkeypatch.setenv('OR_KEY', 'fixture-secret-token')
    monkeypatch.setattr(runner, 'load_llm_config', partial(offline_config, client=ObserverModel))
    # The two proposals of each batch really sample the same program ID, even across islands.
    def seed(db, **kwargs):
        return next(p for p in db.programs.values() if not p.parent_id), []
    monkeypatch.setattr(ProgramDatabase, 'sample_from_island', seed)
    original = runner.run_batch
    async def interrupt(launches, **kwargs):
        await original(launches, **kwargs)
        if launches[0][0].name == 'proposal_003':
            raise RuntimeError('test interrupted uncommitted batch')
    monkeypatch.setattr(runner, 'run_batch', interrupt)
    origin, after = tmp_path/'origin', tmp_path/'after'
    common = ['--problem', f'test_sibling_feedback:{kind}']
    with pytest.raises(RuntimeError, match='uncommitted batch'):
        cli.main([*common, '--output', str(origin), '--run', '--iterations', '5', '--num-islands', '2',
                  '--parallel-proposals', '2', '--no-per-island-initialization', '--final-repetitions', '1',
                  '--feedback-max-bytes', '10', '--no-attach-failed-offspring'])
    monkeypatch.setattr(runner, 'run_batch', original)
    committed = origin/read(origin/'checkpoint.json')['directory']
    assert sorted(p.stem for p in (committed/'sibling_feedback').iterdir()) == ['000001', '000002']
    before = {p: sha256(p) for p in origin.rglob('*') if p.is_file()}
    for option in ('--no-attach-sibling-feedback', '--no-repair-malformed-replies'):
        with pytest.raises(ValueError, match='Continuation must retain'):
            cli.main([*common, '--resume-from', str(origin), '--output', str(after), option])
    cli.main([*common, '--resume-from', str(origin), '--output', str(after), '--run'])
    assert before == {p: sha256(p) for p in origin.rglob('*') if p.is_file()}
    assert read(after/'status.json')['stage'] == 'complete'
    assert read(after/'manifest.json')['attach_sibling_feedback'] and read(after/'manifest.json')['repair_malformed_replies']
    for i in range(1, 6):
        proposal, = (origin if i < 3 else after).glob(f'epoch_*/proposal_{i:03d}')
        calls = sorted((read(p)['messages'] for p in proposal.glob('generations/*/request.json')), key=len)
        assert [len(m) for m in calls] == ([1] if kind == 'WORKSPACE' else [1, 3])
        assert all(m[0] == calls[0][0] for m in calls)
        user = calls[0][0]['content']
        memory = json.loads(user).get('sibling_feedback', '') if kind == 'WORKSPACE' else user
        expected = list(range(1, i if i % 2 else i - 1))
        assert re.findall(r'(?m)^Proposal (\d+), child', memory) == list(map(str, expected))
        assert (SIBLING_HEADING.strip() in memory) == bool(expected)
        assert user.count(' END:[REDACTED]') == len(expected)  # not clipped to 10 bytes or to recent siblings
        assert all(k not in user for k in ('fixture-secret-token', 'PRIVATE_CASE_TELEMETRY', 'NOT_A_PROPOSAL', 'CHILD_OWN_ONLY'))
        if expected:
            usage = read(proposal/'sibling_feedback_usage.json')
            assert usage['observations'] == len(expected) and usage['section_utf8_bytes'] > 20_000 * len(expected)
    checkpoint = after/read(after/'checkpoint.json')['directory']
    saved = SiblingFeedback.load(checkpoint/'sibling_feedback', 5)
    (owner, notes), = saved.by_parent.items()
    assert [n['proposal'] for n in notes] == list(range(1, 6))
    assert [n['sample'] for n in notes] == list(range(1, 6))
    assert all(n['change'].startswith('source unchanged; optimizer_steps: 1→' if kind == 'WORKSPACE' else 'edited program.py')
               for n in notes)
    assert all('diff' not in n and 'code' not in n for n in notes)
    assert saved.render('same-source-new-id') is None
    children = [read(p) for p in (checkpoint/'database/programs').glob('*.json') if p.stem != owner]
    assert children and all(saved.render(p['id']) is None and 'sibling_feedback' not in (p.get('artifacts_json') or '') for p in children)
    assert any(p['metrics']['combined_score'] == 0 and p['metrics']['valid'] == 1 for p in children)
    resume.verify_lineage(read(after/'manifest.json'))
