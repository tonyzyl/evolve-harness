"""Direct-parent rejection history in real offline search workers, including checkpoint boundaries."""
from functools import partial
import json
import re
from types import SimpleNamespace

import pytest

from openevolve.database import ProgramDatabase

from evolve_harness.campaign import cli, runner
from evolve_harness.prompting.offspring_notes import HEADING, LIMITS, OffspringNotes, PATCH_BYTES, RECENT
from evolve_harness.storage import resume
from evolve_harness.storage.records import digest, save_json, sha256
from evolve_harness.workspace.tree import pack
from harness_offline import OfflineLLM, SPEC, offline_config


OLD_LIMITS = dict(recent_count=3, detail_bytes=4096, diff_bytes=3072, error_bytes=512, older_reminder_bytes=256)
PREVIOUS_LIMITS = dict(recent_count=3, detail_bytes=16_384, diff_bytes=12_288, error_bytes=2048, older_reminder_bytes=1024)
COMBINED_24K = dict(PREVIOUS_LIMITS, diff_bytes=24_576, detail_bytes=28_672)


@pytest.mark.parametrize('limits', [COMBINED_24K, PREVIOUS_LIMITS, OLD_LIMITS], ids=['24KiB', '12KiB', '3KiB'])
def test_frozen_aggregate_failure_notes(tmp_path, monkeypatch, limits):
    parent_files = {'model.py': 'UNCHANGED_LINE\nwidth = 1\n', 'same.py': 'NOT_FOR_THE_ATTACHMENT\n'}
    plan = {'batch_size': 2, 'optimizer_steps': 2}
    cap = 64000
    parent = ('parent-id', pack(parent_files, plan, cap))
    child = SimpleNamespace(parent_id=parent[0], metrics={'valid': 0, 'combined_score': 0})
    notes = OffspringNotes(limits=limits)
    token = 'token-for-offline-redaction-test'
    monkeypatch.setenv('OR_KEY', token)
    artifacts = {'validity': token + ' 不合法' * 700, 'validity_stage': 'fit', 'stderr': 'PRIVATE_WORKER_LOG',
                 'details': 'PRIVATE_ROWS', 'feedback': 'NOT_THE_PARENTS_SCORE'}
    for i in range(1, RECENT + 3):
        changes = {'model.py': f'UNCHANGED_LINE\nwidth = {i + 1}  # {token} ' + 'á' * PATCH_BYTES + '\n',
                   'added.py': '# new\n'}
        child.code = pack(changes, {**plan, 'optimizer_steps': i + 2}, cap)
        notes.record(i, parent, child, artifacts, workspace=True, source_limit=cap)
    # Only the valid parent owns the failures. Nothing transfers by source identity, parentage or island.
    assert notes.render('identical-migrant') is None and notes.render('successful-child') is None
    folder = tmp_path / 'failed_offspring'
    notes.save(folder)
    restored = OffspringNotes.load(folder, RECENT + 2, limits=limits)
    text = restored.render(parent[0])
    assert text == notes.render(parent[0]) and text.startswith(HEADING)
    blocks = re.split(r'(?m)(?=^#\d+ [a-f0-9]{12} \| )', text[len(HEADING):])[1:]
    assert len(blocks) == RECENT + 2
    assert all(0 <= limits['older_reminder_bytes'] - len(b.encode()) <= 3 and len(b.splitlines()) == 1
               and 'fit:' in b for b in blocks[:-RECENT])
    for block in blocks[-RECENT:]:
        assert len(block.encode()) <= limits['detail_bytes'] and 'width = 1' in block and 'fit:' in block
        diff = block.partition('\n')[2].rstrip('\n')
        assert 0 <= limits['diff_bytes'] - len(diff.encode()) <= 3  # clip only at a UTF-8 boundary
    for path in sorted(folder.glob('*.json')):
        note = json.loads(path.read_text())
        assert note['plan_changes'] == {'optimizer_steps': [2, note['proposal'] + 2]}
        assert note['paths'] == [{'path':'added.py', 'added':1, 'removed':0}, {'path':'model.py','added':1,'removed':1},
                                 {'path':'same.py','added':0,'removed':1}]
        assert 0 <= limits['error_bytes'] - len(note['error'].encode()) <= 3 and 'UNCHANGED_LINE' not in note['diff']
        assert '+# new' in note['diff'] and '-NOT_FOR_THE_ATTACHMENT' in note['diff']  # a deletion IS a change
        assert len(note['diff'].encode()) > PATCH_BYTES  # checkpoint preserves the complete redacted delta
    assert all(k not in text for k in ('UNCHANGED_LINE', token, 'PRIVATE_WORKER_LOG', 'PRIVATE_ROWS', 'NOT_THE_PARENTS_SCORE'))
    assert '[REDACTED]' in text
    # A plan-only candidate still has a useful explanation, not a dump of canonical JSON.
    child.code = pack(parent_files, {**plan, 'batch_size': 1}, cap)
    restored.record(6, parent, child, {'validity':'bad schedule'}, workspace=True, source_limit=cap)
    last = restored.by_parent[parent[0]][-1]
    assert last['diff'] == '' and last['paths'] == [] and 'batch_size: 2→1' in restored.render(parent[0])
    for metrics in ({'valid': 1, 'combined_score': 0}, {'error': 0}, {'timeout': True}):
        child.metrics = metrics
        restored.record(7, parent, child, artifacts, workspace=True, source_limit=cap)
    assert len(restored.by_parent[parent[0]]) == 6


def test_each_file_of_each_recent_failure_gets_its_own_24k(tmp_path, monkeypatch):
    notes = OffspringNotes()
    assert notes.limits == dict(COMBINED_24K, diff_scope='per_file', detail_bytes=None)
    secret = 'offline-test-credential'
    monkeypatch.setenv('OR_KEY', secret)
    plan = {'batch_size': 1, 'optimizer_steps': 2}
    parent_files = {'old.py': 'to delete', 'same.py': '# untouched\n'}
    parent = ('A', pack(parent_files, plan, None))
    for i in range(1, 5):
        files = {'a.py': f'{secret} {i}\n' + 'λ' * PATCH_BYTES, 'b.py': '界' * PATCH_BYTES,
                 'same.py': '# untouched\n', 'z.py': f'RATE = {i}\n'}
        child = SimpleNamespace(parent_id='A', code=pack(files, plan, None), metrics={'valid': 0, 'combined_score': 0})
        notes.record(i, parent, child, {'validity': 'bad shape'}, workspace=True, source_limit=None)
    folder = tmp_path / 'failed_offspring'
    notes.save(folder)
    restored = OffspringNotes.load(folder, 4)
    rendered = restored.render('A')
    assert rendered == notes.render('A') and secret not in rendered and '# untouched' not in rendered
    blocks = re.split(r'(?m)(?=^#\d+ [a-f0-9]{12} \| )', rendered[len(HEADING):])[1:]
    assert len(blocks) == 4 and len(blocks[0].splitlines()) == 1
    assert len(blocks[0].encode()) <= 1024
    for i, block in enumerate(blocks[1:], 2):
        head, diffs = block.split('\n', 1)
        assert head.startswith(f'#{i} ') and head.endswith('evaluation: bad shape')
        note = json.loads((folder / f'{i:06d}.json').read_text())
        assert 'diff' not in note and [p['path'] for p in note['paths']] == ['a.py', 'b.py', 'old.py', 'z.py']
        chunks = re.split(r'(?m)(?=^--- )', diffs)[1:]
        assert len(chunks) == 4
        for entry, excerpt in zip(note['paths'][:2], chunks[:2]):
            assert excerpt.endswith('…\n') and 24_573 <= len(excerpt.encode()) <= 24_576
            assert len(entry['diff'].encode()) > PATCH_BYTES and entry['diff'].startswith(excerpt[:-2])
        assert '[REDACTED]' in chunks[0] and chunks[2:] == [p['diff'] for p in note['paths'][2:]]
        assert f'+RATE = {i}\n' in chunks[-1]
    child.code = pack(parent_files, {**plan, 'batch_size': 2}, None)
    notes.record(5, parent, child, {'validity': 'invalid plan'}, workspace=True, source_limit=None)
    last = notes.render('A').split('#5 ', 1)[1]
    assert 'batch_size: 1→2' in last and '--- ' not in last


class ScriptedSiblings(OfflineLLM):
    supports_workspace_tools = True

    async def generate_with_context(self, system_message='', messages=None, **kwargs):
        opening = messages[0]['content']
        if 'Design the first' in opening:
            return await super().generate_with_context(system_message, messages, **kwargs)
        tool_mode = 'tools' in kwargs
        notes = json.loads(opening).get('failed_offspring_notes', '') if tool_mode else opening
        n = len(re.findall(r'(?m)^#\d+ [a-f0-9]{12} \| ', notes))
        # New siblings cannot see private evidence or inherit a failed tree. They really use the notes:
        # with no notes the script will repeat attempt 1; after four rejected siblings it proposes a valid edit.
        if tool_mode:
            if len(messages) == 1:
                name, args = 'edit', {'path': 'training.py', 'old': 'RATE = 0.05',
                                      'new': 'RATE = 0.2' if n == 4 else f'RATE = 1 / 0  # fault-{n+1}'}
            else:
                assert messages[-1]['content'] == 'Edited training.py'
                name, args = 'submit', {'batch_size': 2, 'optimizer_steps': 2}
            return {'role': 'assistant', 'content': None, 'tool_calls': [{'id': name, 'type': 'function',
                    'function': {'name': name, 'arguments': json.dumps(args)}}]}
        old = '    terms = [x]'
        assert old in opening
        new = '    terms = [x, x*x]' if n == 4 else f'    terms = [1 / 0]  # fault-{n+1}'
        return f'<design_rationale>Try edit.</design_rationale>\n<<<<<<< SEARCH\n{old}\n=======\n{new}\n>>>>>>> REPLACE'


def opening(run, iteration):
    requests = [json.loads(p.read_text())['messages'] for p in run.glob(f'epoch_*/proposal_{iteration:03d}/generations/*/request.json')]
    return next(messages[0]['content'] for messages in requests if len(messages) == 1)


@pytest.mark.parametrize('problem', [SPEC, 'workspace_problem.problem:PROBLEM'])
def test_siblings_see_accumulated_notes_after_resume(tmp_path, monkeypatch, problem):
    monkeypatch.setattr(runner, 'load_llm_config', partial(offline_config, client=ScriptedSiblings))
    before, after = tmp_path / 'before', tmp_path / 'after'
    common = ['--problem', problem]
    original = runner.run_batch
    async def pause(launches, **kwargs):
        await original(launches, **kwargs)
        save_json(before / 'pause_requested.json', {})
    monkeypatch.setattr(runner, 'run_batch', pause)
    # Exercise a continuation across the default change as well as an ordinary new campaign.
    first_limits = COMBINED_24K if problem != SPEC else LIMITS
    with monkeypatch.context() as launch:
        if problem != SPEC:
            from workspace_problem import problem as fixture
            launch.setattr(fixture, 'WorkspaceSpec', partial(fixture.WorkspaceSpec, max_turns=12, legacy_tool_windows=True,
                                                             legacy_submission=True))
        launch.setattr(runner, 'OFFSPRING_NOTE_LIMITS', first_limits)
        cli.main([*common, '--output', str(before), '--run', '--iterations', '5', '--num-islands', '1',
                     '--validation-seed-interval', '5', '--final-repetitions', '1'])
    monkeypatch.setattr(runner, 'run_batch', original)
    first_checkpoint = before / json.loads((before / 'checkpoint.json').read_text())['directory']
    first_note = first_checkpoint / 'failed_offspring/000001.json'
    first_digest = sha256(first_note)
    assert HEADING not in opening(before, 1)
    with pytest.raises(ValueError, match='retain --attach-failed-offspring'):
        cli.main([*common, '--output', str(after), '--resume-from', str(before), '--no-attach-failed-offspring'])
    cli.main([*common, '--output', str(after), '--resume-from', str(before), '--run'])
    assert sha256(first_note) == first_digest
    is_workspace = problem != SPEC
    for i in range(2, 6):
        user = opening(after, i)
        section = json.loads(user)['failed_offspring_notes'] if is_workspace else user[user.index(HEADING):]
        assert re.findall(r'(?m)^#(\d+) [a-f0-9]{12} \| ', section) == [str(j) for j in range(1, i)]
        for j in range(1, i):
            assert (f'fault-{j}' in section) == (j >= i - RECENT)
    cp = after / json.loads((after / 'checkpoint.json').read_text())['directory']
    saved = OffspringNotes.load(cp / 'failed_offspring', 5, limits=first_limits)
    (parent_id, notes), = saved.by_parent.items()
    assert [n['proposal'] for n in notes] == [1, 2, 3, 4]
    new_child, = [json.loads(p.read_text()) for p in (cp/'database/programs').glob('*.json') if p.stem != parent_id]
    assert new_child['parent_id'] == parent_id and saved.render(new_child['id']) is None
    assert not {n['child_sha256'] for n in notes} & {digest(new_child['code']), notes[0]['parent_sha256']}
    assert notes[-1]['error'] in opening(after, 5)  # public evaluator reason, not just a changed-source counter
    manifest = json.loads((after/'manifest.json').read_text())
    assert manifest['attach_failed_offspring'] and manifest['offspring_note_limits'] == first_limits
    if is_workspace:
        assert manifest['workspace']['max_turns'] == json.loads(opening(after, 2))['max_turns'] == 12
        assert 'tool_visibility' not in manifest['workspace'] and 'submission_contract' not in manifest['workspace']
        assert json.loads(opening(after, 2))['parent_plan'] == {'batch_size': 2, 'optimizer_steps': 2}
        journal = next(after.glob('epoch_*/proposal_002/generations/*/request.json'))
        read = next(t['function'] for t in json.loads(journal.read_text())['tools'] if t['function']['name'] == 'read')
        assert read['parameters']['required'] == ['path', 'line'] and 'offset' not in read['parameters']['properties']
    resume.verify_lineage(manifest)


def test_batch_snapshot_and_uncommitted_rejections(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'load_llm_config', partial(offline_config, client=ScriptedSiblings))
    # Pin both workers to the very same parent (stronger than merely testing two island IDs).
    monkeypatch.setattr(ProgramDatabase, 'sample_from_island', lambda db, **kw: (next(iter(db.programs.values())), []))
    original = runner.run_batch
    async def abort_second_batch(launches, **kwargs):
        await original(launches, **kwargs)
        if launches[0][0].name == 'proposal_003':
            raise RuntimeError('uncommitted batch')
    monkeypatch.setattr(runner, 'run_batch', abort_second_batch)
    root, cont = tmp_path/'before', tmp_path/'after'
    with pytest.raises(RuntimeError, match='uncommitted batch'):
        cli.main(['--problem', SPEC, '--output', str(root), '--run', '--iterations', '4', '--num-islands', '2',
                     '--parallel-proposals', '2', '--validation-seed-interval', '4', '--final-repetitions', '1'])
    assert HEADING not in opening(root, 1) and HEADING not in opening(root, 2)
    assert opening(root, 3)[opening(root, 3).index(HEADING):] == opening(root, 4)[opening(root, 4).index(HEADING):]
    cp = root / json.loads((root / 'checkpoint.json').read_text())['directory']
    assert sorted(p.stem for p in (cp/'failed_offspring').iterdir()) == ['000001', '000002']
    monkeypatch.setattr(runner, 'run_batch', original)
    cli.main(['--problem', SPEC, '--output', str(cont), '--resume-from', str(root), '--run'])
    assert opening(cont, 3)[opening(cont, 3).index(HEADING):] == opening(root, 3)[opening(root, 3).index(HEADING):]
    assert '#3 ' not in opening(cont, 4) and '#4 ' not in opening(cont, 4)


def test_opt_out_never_attaches_or_checkpoints_notes(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'load_llm_config', partial(offline_config, client=ScriptedSiblings))
    root = tmp_path/'off'
    cli.main(['--problem', SPEC, '--output', str(root), '--run', '--iterations', '2', '--num-islands', '1',
                 '--final-repetitions', '1', '--no-attach-failed-offspring'])
    assert HEADING not in opening(root, 2) and not list(root.glob('checkpoints/*/failed_offspring'))
    assert json.loads((root/'manifest.json').read_text())['attach_failed_offspring'] is False
    outcomes = [json.loads(p.read_text()) for p in root.glob('evaluation_attempts/*/outcome.json')]
    assert sum(o['status'] == 'invalid_candidate' for o in outcomes) == 2  # ordinary private diagnostics still exist
