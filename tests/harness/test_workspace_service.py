"""Opt-in development state is shared among Bash calls, never among proposals or with the scorer."""
import asyncio
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from evolve_harness.campaign import cli, runner
from evolve_harness.storage.records import SECRET_ENVIRONMENT, save_json
from evolve_harness.workspace import AuthoringLeaseExpired, WorkspaceRejected, WorkspaceSession
from harness_offline import OfflineLLM, offline_config
from workspace_problem.development import PROBLEM


@pytest.fixture(autouse=True)
def offline_credentials(monkeypatch):
    # Upstream tests sometimes export a dummy key of exactly 'test', a common substring of pytest paths.
    for name in SECRET_ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)


def reply(name, args, turn):
    return {'role': 'assistant', 'tool_calls': [{'type': 'function', 'id': str(turn), 'function': {
        'name': name, 'arguments': json.dumps(args)}}]}


class Developer(OfflineLLM):
    supports_workspace_tools = True

    async def generate_with_context(self, system_message, messages, *, tools, **kwargs):
        results = [m['content'] for m in messages if m['role'] == 'tool']
        context = json.loads(messages[0]['content'])
        assert context['development_service']['operation_limits'] == {'step': 2}
        assert '/dev-service/call.py' in system_message and 'offline Bash' not in tools[-2]['function']['description']
        client = 'python -I /dev-service/call.py '
        if not results:
            return reply('bash', {'command': 'touch /tmp/first; '+client+'step'}, 1)
        if len(results) == 1:
            assert json.loads(json.loads(results[-1])['output']) == {'position': 1}
            return reply('submit', {}, 2)  # duplicate; must NOT close the lease
        if len(results) == 2:
            assert results[-1].startswith('Rejected: This source')
            return reply('bash', {'command': 'set -e; test ! -e /tmp/first; test ! -e /proc/net/route || '
                         'test "$(wc -l < /proc/net/route)" -le 1; '+client+'observe; '+client+'step; ! '+client+'step'}, 3)
        if len(results) == 3:
            result = json.loads(results[-1]); assert result['exit_code'] == 0
            assert [json.loads(s) for s in result['output'].splitlines()[:2]] == [{'position': 1}, {'position': 2}]
            assert 'limit reached' in result['output']
            return reply('edit', {'path': 'policy.py', 'old': 'return 0', 'new': 'return int(obs["sensor"] > 0)'}, 4)
        return reply('submit', {}, 5)


def test_real_worker_state_limits_checkpoint_and_scoring(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'load_llm_config', partial(offline_config, client=Developer))
    root = tmp_path/'run'; original = runner.run_batch
    async def pause(launches, **kwargs):
        await original(launches, **kwargs)
        save_json(root/'pause_requested.json', {})
    monkeypatch.setattr(runner, 'run_batch', pause)
    spec = 'workspace_problem.development:PROBLEM'
    cli.main(['--problem', spec, '--output', str(root), '--run', '--iterations', '2', '--num-islands', '1',
              '--final-repetitions', '1'])
    p, = root.glob('epoch_*/proposal_*/generations/service_usage.json')
    assert json.loads(p.read_text()) == {'service_id': 'practice-counter', 'end': 'submitted', 'handler_closed': True,
           'calls': 3, 'by_operation': {'step': 2, 'observe': 1}, 'request_errors': 1}
    assert list(root.rglob('service_usage.json')) == [p]  # no service for seed fit/score
    outcomes = [json.loads(f.read_text()) for f in root.glob('evaluation_attempts/*/outcome.json')]
    assert sorted(o['result']['metrics']['combined_score'] for o in outcomes) == [.5, 1.0]
    declaration = json.loads((root/'manifest.json').read_text())['workspace']['development_service']
    assert declaration == PROBLEM.workspace({}).service.protocol() and '/tmp/' not in json.dumps(declaration)
    assert declaration['iter_walltime'] == 60 and 'lease_seconds' not in declaration
    assert declaration['request_bytes'] == declaration['response_bytes'] == 51_200
    session = PROBLEM.workspace({})
    for k in ('request_bytes', 'response_bytes'):
        assert replace(session.service, **{k: 128_000}).protocol() == {**declaration, k: 128_000}
    for changed in (None, replace(session.service, max_calls=5), replace(session.service, iter_walltime=61)):
        with monkeypatch.context() as tweak:
            tweak.setattr(type(PROBLEM), 'workspace', lambda self, s: replace(session, service=changed))
            with pytest.raises(ValueError, match='retain its workspace protocol'):
                cli.main(['--problem', spec, '--output', str(tmp_path/'other'), '--resume-from', str(root)])


class SlowFirst(Developer):
    """Expire only the first slot. The next worker must still be able to submit and score normally."""
    def __init__(self, *args, marker, clock, **kwargs):
        super().__init__(*args, **kwargs)
        self.marker, self.clock = marker, clock

    async def generate_with_context(self, system_message, messages, **kwargs):
        if not self.marker.exists():
            self.marker.touch()
            if self.clock == 'authoring_lease_expired':
                await asyncio.Event().wait()  # No reply, not even a first tool call.
            return reply('bash', {'command': 'sleep 30'}, 1)
        return await super().generate_with_context(system_message, messages, **kwargs)


@pytest.mark.parametrize('clock', ['authoring_lease_expired', 'bash_timed_out'])
def test_deadline_spends_only_this_proposal(tmp_path, monkeypatch, clock):
    base = PROBLEM.workspace({})
    spec = replace(base, shell_seconds=1, service=replace(base.service, iter_walltime=5 if clock == 'authoring_lease_expired' else 30))
    monkeypatch.setattr(type(PROBLEM), 'workspace', lambda self, settings: spec)
    client = partial(SlowFirst, marker=tmp_path/'once', clock=clock)
    monkeypatch.setattr(runner, 'load_llm_config', partial(offline_config, client=client))
    root = tmp_path/'run'
    cli.main(['--problem', 'workspace_problem.development:PROBLEM', '--output', str(root), '--run',
              '--iterations', '2', '--num-islands', '1', '--final-repetitions', '1'])
    first, second = sorted(root.glob('epoch_*/proposal_*'))
    receipt = json.loads((first/'generations/service_usage.json').read_text())
    assert receipt['end'] == 'timed_out' and receipt['timeout_kind'] == clock and receipt['calls'] == 0
    log = ''.join(p.read_text() for p in (first/'logs').glob('*.log'))
    assert clock in log and 'LLM generation failed' not in log
    assert not (first/'generations/submission.json').exists() and (second/'generations/submission.json').exists()
    assert not list(root.rglob('FATAL.json')) and not list(root.glob('checkpoints/*/failed_offspring/*.json'))
    call, = first.glob('generations/*/status.json')
    status = json.loads(call.read_text())
    assert status['state'] == ('cancelled' if clock == 'authoring_lease_expired' else 'complete')
    assert not status.get('model_output_fault')
    actual = [json.loads(p.read_text()) for p in root.glob('evaluation_attempts/*/request.json')]
    assert [r['context']['proposal_index'] for r in actual if r['phase'] == 'proposal'] == [2]
    assert json.loads((root/'status.json').read_text())['completed_proposals'] == 2


@contextmanager
def tracked(lease):
    # A separate process group deliberately tests the subreaper, not just termination of the handler PID.
    root = Path(lease.bindings['PRACTICE_PROBE']); child = subprocess.Popen([sys.executable, '-c',
                          'import time;time.sleep(300)'], start_new_session=True)
    save_json(root/'active.json', {'handler': os.getpid(), 'child': child.pid, 'scratch': str(lease.scratch)})
    try:
        def handle(op, args):
            if op == 'block':
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                (root/'blocked').touch()
                time.sleep(300)
            return lease.bindings['PRACTICE_PROBE']
        yield handle
    finally:
        (root/'released').touch()


def tracked_spec(**kw):
    spec = PROBLEM.workspace({})
    service = replace(spec.service, factory='test_workspace_service:tracked', operations={'block': 'wait', 'probe': 'probe'},
                      operation_limits={}, private_env=('PRACTICE_PROBE',), shutdown_grace_seconds=1, **kw)
    return replace(spec, service=service)


def run_blocking(directory):
    spec = tracked_spec(); session = WorkspaceSession(spec, None, directory); parent = spec.seed(None)
    async def generate(*a, **kw):
        return reply('bash', {'command': 'python -I /dev-service/call.py block'}, 1)
    asyncio.run(session.run(generate, session.prompt('task', parent, {}), parent))


def wait_for(path, timeout=10):
    until = time.monotonic() + timeout
    while not path.exists():
        if time.monotonic() >= until:
            pytest.fail(f'Did not observe {path.name}')
        time.sleep(.02)


def test_guard_reaps_blocked_service_and_detached_child_on_worker_sigkill(tmp_path):
    env = {**os.environ, 'PRACTICE_PROBE': str(tmp_path), 'PYTHONPATH': os.pathsep.join(sys.path), 'PYTHONDONTWRITEBYTECODE': '1'}
    proc = subprocess.Popen([sys.executable, '-B', '-c', 'import sys; from test_workspace_service import run_blocking; '
                             'run_blocking(sys.argv[1])', str(tmp_path)], env=env)
    try:
        wait_for(tmp_path/'blocked')
        proc.kill(); proc.wait(timeout=5)
        wait_for(tmp_path/'service_usage.json')
    finally:
        proc.kill(); proc.wait()
    live = json.loads((tmp_path/'active.json').read_text()); receipt = json.loads((tmp_path/'service_usage.json').read_text())
    assert receipt['end'] == 'worker_lost' and receipt['calls'] == 1 and not receipt['handler_closed']
    assert all(not Path(f'/proc/{live[k]}').exists() for k in ('handler', 'child'))
    assert not Path(live['scratch']).exists() and not (tmp_path/'submission.json').exists()


@pytest.mark.parametrize('reason', ['cancelled', 'timed_out', 'aborted'])
def test_no_submit_destroys_only_this_lease(tmp_path, monkeypatch, reason):
    monkeypatch.setenv('PRACTICE_PROBE', str(tmp_path))
    spec = replace(tracked_spec(iter_walltime=5 if reason == 'timed_out' else 30), max_turns=1)
    session = WorkspaceSession(spec, None, tmp_path); parent = spec.seed(None)
    async def run():
        started = asyncio.Event()
        async def generate(*a, **kw):
            started.set()
            if reason != 'aborted':
                await asyncio.Event().wait()
            return reply('list', {}, 1)
        job = asyncio.create_task(session.run(generate, session.prompt('task', parent, {}), parent))
        await asyncio.wait_for(started.wait(), 8)
        if reason == 'cancelled':
            job.cancel()
        expected = {'cancelled': asyncio.CancelledError, 'timed_out': AuthoringLeaseExpired, 'aborted': WorkspaceRejected}
        with pytest.raises(expected[reason]):
            await job
    asyncio.run(run())
    receipt = json.loads((tmp_path/'service_usage.json').read_text()); active = json.loads((tmp_path/'active.json').read_text())
    assert receipt['end'] == reason and receipt['calls'] == 0 and not (tmp_path/'submission.json').exists()
    assert not Path(active['scratch']).exists() and not Path(f"/proc/{active['child']}").exists()
    assert receipt['handler_closed'] and (tmp_path/'released').exists()
