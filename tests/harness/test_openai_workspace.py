"""Direct OpenAI's non-stored workspace conversation through the real SDK and an offline transport."""
import asyncio
import json
import sys

import httpx2 as httpx
import openai
import pytest

from openevolve.controller import OpenEvolve
from openevolve.llm.base import ModelOutputError

from evolve_harness.campaign import cli
from evolve_harness.campaign.runner import make_config
from evolve_harness.evaluation import callback
from evolve_harness.storage.journal import controller_logs
from evolve_harness.workspace import WorkspaceSession, WorkspaceSpec
from workspace_problem.policy import PROBLEM


def test_direct_openai_workspace_replays_native_items_but_journals_only_public_tools(tmp_path, monkeypatch):
    secret = 'unit-test-openai-credential'
    monkeypatch.setenv('OPENAI_API_KEY', secret)
    profile = json.dumps({'llm': {'models': [{'name': 'gpt-6.2-sol'}], 'reasoning_effort': 'xhigh',
        'max_tokens': 128000, 'temperature': None, 'top_p': None, 'retries': 0}}).encode()
    spec = WorkspaceSpec({'policy.py': 'old'}, {}, sys.prefix, 'offline', max_turns=2)
    cfg = make_config(42, problem=PROBLEM, llm_config=profile, workspace=spec,
                      usage_directory=tmp_path/'usage', generation_directory=tmp_path/'turns')
    plain = make_config(42, problem=PROBLEM, llm_config=profile)
    assert not plain.llm.models[0].init_client(plain.llm.models[0]).workspace_responses
    session = WorkspaceSession(spec, None, tmp_path)
    parent = spec.seed(None)
    sent = []
    def call(name, args):
        return {'type': 'function_call', 'id': 'fc_'+name, 'call_id': 'call_'+name, 'name': name,
                'arguments': json.dumps(args), 'status': 'completed'}
    reasoning = {'type': 'reasoning', 'id': 'rs_1', 'summary': [], 'encrypted_content': 'opaque-not-for-journal'}
    note = {'type': 'message', 'id': 'msg_1', 'status': 'completed', 'role': 'assistant', 'phase': 'commentary',
            'content': [{'type': 'output_text', 'text': 'editing', 'annotations': []}]}
    edit = call('edit', {'path': 'policy.py', 'old': 'old', 'new': 'new'})
    bad_submit = call('submit', {'credential': secret})
    def handle(req):
        wire = json.loads(req.content); sent.append(wire)
        assert req.url.path == '/v1/responses' and wire['model'] == 'gpt-6.2-sol'
        assert wire['instructions'].startswith('Fixture') and wire['store'] is False
        assert wire['max_output_tokens'] == 128000 and wire['reasoning'] == {'effort': 'xhigh'}
        assert wire['include'] == ['reasoning.encrypted_content']
        assert not {'seed', 'previous_response_id', 'temperature', 'top_p', 'max_completion_tokens', 'messages'} & wire.keys()
        assert wire['tools'] == [{'type': 'function', 'strict': False, **t['function']} for t in session.tools]
        if len(sent) == 1:
            output = [reasoning, note, edit, bad_submit]
        elif len(sent) == 2:
            items = wire['input']; assert items[:4] == [sent[0]['input'][0], reasoning, note, edit]
            assert items[4] == {**bad_submit, 'arguments': '{}'}
            assert items[5] == {'type': 'function_call_output', 'call_id': 'call_edit', 'output': 'Edited policy.py'}
            assert items[6]['call_id'] == 'call_submit' and items[6]['output'].startswith('Rejected:')
            assert items[7]['role'] == 'user' and 'Final model turn' in items[7]['content']
            output = [{**call('submit', {}), 'call_id': 'call_repaired'}]
        else:
            output = []  # even a 200 response with no usable tool call must retain usage
        return httpx.Response(200, headers={'x-request-id': f'req_{len(sent)}'}, json={'object': 'response',
            'id': f'resp_{len(sent)}', 'status': 'incomplete' if not output else 'completed', 'model': wire['model'],
            'output': output, 'usage': {'input_tokens': 25, 'output_tokens': 7, 'total_tokens': 32,
                'input_tokens_details': {'cached_tokens': 8}, 'output_tokens_details': {'reasoning_tokens': 2}}})
    real = openai.AsyncOpenAI
    def mock_client(**kw):
        assert kw['max_retries'] == 0 and kw['api_key'] == secret
        return real(**kw, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    monkeypatch.setattr(openai, 'AsyncOpenAI', mock_client)
    # Unlike founder initialization, proposal 1 derives a model seed locally even with no profile seed.
    assert cfg.llm.models[0].random_seed is None
    initial = tmp_path/'parent.json'
    initial.write_text(parent)
    with controller_logs():
        controller = OpenEvolve(str(initial), callback.__file__, cfg, output_dir=str(tmp_path/'proposal'))
    assert controller.database.config.random_seed == 42 and cfg.llm.models[0].random_seed is not None
    ensemble = controller.llm_ensemble
    ensemble.reseed(1)
    async def author():
        turn = ensemble.conversation(); prompt = session.prompt('Fixture', parent, {})
        artifact = await session.run(turn, prompt, parent)
        with pytest.raises(ModelOutputError, match='incomplete'):
            await turn('Fixture', [{'role': 'user', 'content': 'new session'}], tools=session.tools, seed=0)
        assert sent[-1]['input'] == [{'role': 'user', 'content': 'new session'}]
        return artifact
    files, args = spec.unpack_submission(asyncio.run(author()), None)
    assert files == {'policy.py': 'new'} and args == {}
    records = [json.loads(p.read_text()) for p in (tmp_path/'usage').glob('*.json')]
    assert len(sent) == len(records) == 3
    for r in records:
        assert r['status'] == 'response' and r['cost_usd'] is None and r['request_parameters']['endpoint'] == '/v1/responses'
        assert 'seed' not in r['request_parameters']
        assert r['usage']['prompt_tokens'] == 25 and r['usage']['completion_tokens'] == 7
        assert r['usage']['prompt_tokens_details']['cached_tokens'] == 8 and r['request_id'].startswith('req_')
    evidence = ''.join(p.read_text() for p in tmp_path.rglob('*.json'))
    assert reasoning['encrypted_content'] not in evidence and secret not in evidence


def test_direct_workspace_preview_accepts_explicit_model_seed(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    profile = tmp_path/'profile.yaml'
    profile.write_text(json.dumps({'llm': {'models': [{'name': 'test-model', 'random_seed': 0}]}}))
    cli.main(['--problem', 'workspace_problem.policy:PROBLEM', '--llm-config', str(profile), '--output', str(tmp_path/'run')])
    assert json.loads(capsys.readouterr().out)['workspace']['openai_tool_transport'] == 'responses-stateless-v1'
