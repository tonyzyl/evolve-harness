"""Offline OpenRouter client checks: mocked transport, no credentials or paid calls."""
import asyncio
from copy import deepcopy
from dataclasses import asdict
import json
import logging
import pickle
import re

import httpx2 as httpx
import openai
import pytest
import yaml
from openevolve.config import LLMModelConfig
from openevolve.llm.ensemble import LLMEnsemble

from evolve_harness.llm import openrouter as router


@pytest.fixture
def settings():
    return yaml.safe_load(router.DEFAULT_CONFIG.read_text())


@pytest.fixture
def mocked_api(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "unit-test-key")
    calls = []
    responses = []
    real_client = openai.OpenAI
    real_async_client = openai.AsyncOpenAI
    monkeypatch.setattr(router, "provider_capabilities", lambda model, providers: {
        "max_completion_tokens": 128000,
        "supported_parameters": ["max_completion_tokens", "reasoning", "seed"],
        "endpoint_tags": ["azure", "azure/us", "azure/eu"],
    })

    def handle(request):
        assert str(request.url) == f"{router.API_BASE}/chat/completions"
        assert request.headers["authorization"] == "Bearer unit-test-key"
        calls.append(json.loads(request.content))
        if responses:
            response = responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response
        return httpx.Response(200, json={
            "id": "chatcmpl-test", "object": "chat.completion", "created": 1,
            "model": "openai/gpt-6-luna",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "OK"}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 1, "total_tokens": 12,
                      "prompt_tokens_details": {"cached_tokens": 8, "cache_write_tokens": 0}},
        })

    def make_client(**kwargs):
        assert kwargs["max_retries"] == 0  # No multiplicative retry loops.
        assert kwargs["timeout"] == 600
        return real_client(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handle)))

    def make_async_client(**kwargs):
        assert kwargs["max_retries"] == 0 and kwargs["timeout"] == 600
        return real_async_client(**kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)))

    monkeypatch.setattr(router.openai, "OpenAI", make_client)
    monkeypatch.setattr(router.openai, "AsyncOpenAI", make_async_client)
    return calls, responses


def write_config(tmp_path, settings):
    path = tmp_path / "openrouter.yaml"
    path.write_text(yaml.safe_dump(settings))
    return path


def test_default_config_matches_reference_route_and_has_no_credentials():
    config = router.load_openrouter_config()
    assert config.llm.models[0].name == "openai/gpt-6-luna"
    assert config.llm.api_base == router.API_BASE
    assert config.llm.temperature == 1.0
    assert config.llm.max_tokens == 512000
    assert config.llm.timeout == 600
    assert config.llm.retries == 2
    assert config.llm.api_key is None
    for model in config.llm.models + config.llm.evaluator_models:
        assert model.api_key is None
        assert model.init_client is not None
        body = model.init_client.keywords["request_body"]
        assert body["provider"] == {
            "only": ["azure"], "allow_fallbacks": False, "zdr": True,
        }
        assert body["reasoning"] == {"enabled": True, "effort": "xhigh", "exclude": True}
        assert re.fullmatch(r"evolve-[a-f0-9]{32}", body["session_id"])
    shared = router.load_openrouter_config(session_id=body["session_id"])
    assert shared.llm.models[0].init_client.keywords["request_body"]["session_id"] == body["session_id"]
    fresh = router.load_openrouter_config()
    assert fresh.llm.models[0].init_client.keywords["request_body"]["session_id"] != body["session_id"]
    profiles = [
        ("grok.yaml", "x-ai/grok-4.7", "xai/zdr", True, "xhigh"),
        ("qwen_non_zdr.yaml", "qwen/qwen3.8-max-0902", "alibaba/us-east-1", False, "xhigh"),
        ("kimi.yaml", "moonshotai/kimi-k3.1-pro", "moonshotai/mxfp4", True, "max"),
        ("sol.yaml", "openai/gpt-6.1-sol", "azure", True, "xhigh"),
        ("gemini.yaml", "google/gemini-4-argon", "google-vertex/global", True, "high"),
        ("glm.yaml", "z-ai/glm-5.3", "novita/fp8", True, "max"),
        ("deepseek.yaml", "deepseek/deepseek-v4.1-flash-1017", "inference-net/fp8", True, "xhigh"),
    ]
    for filename, model, provider, zdr, effort in profiles:
        cfg = router.load_openrouter_config(router.DEFAULT_CONFIG.parent / filename)
        factory = cfg.llm.models[0].init_client
        policy = factory.keywords["request_body"]
        assert cfg.llm.models[0].name == model
        assert policy["provider"] == {"only": [provider], "zdr": zdr, "allow_fallbacks": False}
        assert policy["reasoning"] == {"enabled": True, "effort": effort, "exclude": True}
        assert factory.keywords["allow_non_zdr"] is (not zdr)


def test_real_sdk_sends_top_level_policy_and_returns_usage(mocked_api, caplog):
    calls, _ = mocked_api
    config = router.load_openrouter_config()
    caplog.set_level(logging.DEBUG)
    ensemble = LLMEnsemble(config.llm.models)
    assert ensemble.models[0].client is None  # Only requests own transports.
    answer = asyncio.run(ensemble.generate_with_context(
        "private-system-text", [{"role": "user", "content": "private-user-text"}],
    ))
    assert answer == "OK"
    assert ensemble.last_usage == {
        "prompt_tokens": 11, "completion_tokens": 1, "total_tokens": 12,
        "model": "openai/gpt-6-luna", "output_token_limit": 128000,
        "provider_output_cap": 128000,
        "prompt_tokens_details": {"cached_tokens": 8, "cache_write_tokens": 0},
    }
    assert len(calls) == 1
    wire = calls[0]
    assert wire["model"] == "openai/gpt-6-luna"
    assert wire["max_completion_tokens"] == 128000
    assert "max_tokens" not in wire and "temperature" not in wire
    assert wire["stream"] is False
    assert wire["provider"]["only"] == ["azure"] and "order" not in wire["provider"]
    assert wire["provider"]["zdr"] is True
    assert wire["provider"]["allow_fallbacks"] is False
    assert wire["reasoning"] == {"enabled": True, "effort": "xhigh", "exclude": True}
    assert "reasoning_effort" not in wire and "extra_body" not in wire
    assert re.fullmatch(r"evolve-[a-f0-9]{32}", wire["session_id"])
    assert "private-system-text" not in caplog.text
    assert "private-user-text" not in caplog.text
    assert "unit-test-key" not in caplog.text


@pytest.mark.parametrize('backend', ['openrouter', 'openai'])
def test_omitted_completion_budget_is_absent_on_wire(monkeypatch, settings, backend):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from evolve_harness.llm.config import load_llm_config

    data = settings if backend == 'openrouter' else {'llm': {'models': [{'name': 'gpt-5'}]}}
    data['llm'].pop('max_tokens', None)
    monkeypatch.setattr(router, 'provider_capabilities', lambda *a, **kw: {
        'max_completion_tokens': None, 'supported_parameters': ['tools']})
    for key in ('OPENAI_API_KEY', 'OPENROUTER_API_KEY'):
        monkeypatch.setenv(key, 'offline-test')
    cfg = load_llm_config(json.dumps(data).encode())
    assert cfg.llm.max_tokens is None and all(m.max_tokens is None for m in cfg.llm.models + cfg.llm.evaluator_models)
    client = AsyncMock()
    send = client.__aenter__.return_value.chat.completions.create
    send.return_value = SimpleNamespace(choices=[SimpleNamespace(finish_reason='stop', message=SimpleNamespace(content='OK'))])
    monkeypatch.setattr(router.openai, 'AsyncOpenAI', lambda **kw: client)
    model = cfg.llm.models[0].init_client(cfg.llm.models[0])
    assert asyncio.run(model.generate('test', retries=0)) == 'OK'
    assert not {'max_tokens', 'max_completion_tokens'} & send.call_args.kwargs.keys()


@pytest.mark.parametrize('returned,opt_out', [({'reasoning_details': [
    {'type': 'reasoning.encrypted', 'data': 'opaque-fixture', 'index': 0, 'format': 'provider-v1'},
    {'type': 'reasoning.summary', 'summary': 'summary-fixture', 'index': 1}]}, False),
    ({'reasoning': 'legacy-fixture'}, False), ({}, False),
    ({'reasoning_details': [{'type': 'reasoning.text', 'text': 'optout-fixture'}]}, True)])
def test_workspace_replays_only_returned_reasoning_in_memory(mocked_api, settings, monkeypatch, tmp_path, returned, opt_out):
    from evolve_harness.campaign.runner import make_config
    from evolve_harness.storage.journal import record_generations
    from evolve_harness.workspace import WorkspaceSession
    from workspace_problem.policy import PROBLEM

    calls, responses = mocked_api
    monkeypatch.setattr(router, 'provider_capabilities', lambda *a, **kw: {
        'max_completion_tokens': 32768, 'supported_parameters': ['max_tokens', 'tools']})
    if opt_out:
        settings['openrouter']['workspace_exclude_reasoning'] = True
    spec = PROBLEM.workspace({}); parent = spec.seed(None); session = WorkspaceSession(spec, None)
    cfg = make_config(1, problem=PROBLEM, workspace=spec, llm_config=json.dumps(settings).encode(), usage_directory=tmp_path/'usage')
    ensemble = LLMEnsemble(record_generations(cfg, tmp_path/'turns').llm.models)
    for i, (name, args) in enumerate([('edit', {'path': 'policy.py', 'old': 'return 0', 'new': 'return 1'}), ('submit', {})]):
        message = {'role': 'assistant', 'content': None, 'tool_calls': [{'id': f'c{i}', 'type': 'function',
                   'function': {'name': name, 'arguments': json.dumps(args)}}], **(returned if i == 0 else {})}
        responses.append(httpx.Response(200, json={'id': str(i), 'object': 'chat.completion', 'created': 1,
            'model': 'fixture', 'choices': [{'index': 0, 'finish_reason': 'tool_calls', 'message': message}]}))
    artifact = asyncio.run(session.run(ensemble.conversation(), session.prompt('fixture', parent, {}), parent))
    assert 'return 1' in spec.unpack_submission(artifact, None)[0]['policy.py']
    assert len(calls) == 2 and all(c['reasoning'] == {'enabled': True, 'effort': 'xhigh', 'exclude': opt_out} for c in calls)
    assistant, tool = calls[1]['messages'][-2:]; assert tool['tool_call_id'] == 'c0'
    assert {k:v for k,v in assistant.items() if k.startswith('reasoning')} == ({} if opt_out else returned)
    logs = ''.join(p.read_text() for p in tmp_path.rglob('*.json'))
    assert all(s not in logs for s in ('opaque-fixture', 'summary-fixture', 'legacy-fixture', 'optout-fixture'))


def test_order_is_closed_and_zdr_injected_without_mutating_input(tmp_path):
    settings = {"provider": {"order": [" azure "]}, "reasoning": {}}
    before = deepcopy(settings)
    body = router.request_policy(settings)
    assert body["provider"] == {
        "order": ["azure"], "only": ["azure"],
        "allow_fallbacks": False, "zdr": True,
    }
    assert settings == before
    non_zdr = {"provider": {"only": ["alibaba/us-east-1"], "zdr": False}}
    with pytest.raises(ValueError):
        router.request_policy(non_zdr)
    assert router.request_policy(non_zdr, allow_non_zdr=True)["provider"]["zdr"] is False
    with pytest.raises(ValueError):
        router.request_policy(settings, allow_non_zdr=True)
    with pytest.raises(ValueError):
        router.request_policy(non_zdr, allow_non_zdr="true")
    qwen = yaml.safe_load(router.DEFAULT_CONFIG.with_name("qwen_non_zdr.yaml").read_text())
    qwen["openrouter"].pop("allow_non_zdr")
    with pytest.raises(ValueError, match="zdr"):
        router.load_openrouter_config(write_config(tmp_path, qwen))


@pytest.mark.parametrize("provider", [
    {}, {"only": []}, {"only": "digitalocean"},
    {"only": ["digitalocean", " digitalocean "]},
    {"only": ["digitalocean"], "zdr": False},
    {"only": ["digitalocean"], "zdr": "true"},
    {"only": ["digitalocean"], "allow_fallbacks": True},
    {"only": ["digitalocean"], "order": ["unreviewed"]},
])
def test_unsafe_provider_routes_are_rejected(provider):
    with pytest.raises(ValueError):
        router.request_policy({"provider": provider})


@pytest.mark.parametrize("reasoning", [
    {"enabled": "false"}, {"exclude": 1}, {"max_tokens": 0},
    {"effort": "medium", "max_tokens": 100},
    {"enabled": False, "effort": "medium"}, {"effort": "extra high"}, {"unknown": True},
])
def test_invalid_reasoning_is_rejected(reasoning):
    with pytest.raises(ValueError):
        router.request_policy({"provider": {"only": ["azure"]}, "reasoning": reasoning})


def test_structured_reasoning_configuration_reaches_wire(settings, tmp_path, mocked_api, monkeypatch):
    calls, _ = mocked_api
    settings["openrouter"]["reasoning"] = {"enabled": True, "effort": "xhigh", "exclude": True}
    config = router.load_openrouter_config(write_config(tmp_path, settings))
    model = config.llm.models[0].init_client(config.llm.models[0])
    assert asyncio.run(model.generate("test", max_tokens=123, temperature=.2)) == "OK"
    assert calls[0]["reasoning"] == {"enabled": True, "effort": "xhigh", "exclude": True}
    assert calls[0]["max_completion_tokens"] == 123
    assert "temperature" not in calls[0]  # Azure does not advertise this control.
    for filename, cap, token_key, supported in [
        ("grok.yaml", 450000, "max_tokens", ["max_tokens", "temperature", "top_p", "seed"]),
        ("qwen_non_zdr.yaml", 131072, "max_tokens", ["max_tokens", "temperature", "top_p", "seed"]),
        ("kimi.yaml", 943718, "max_tokens", ["max_tokens"]),
        ("sol.yaml", 128000, "max_completion_tokens", ["max_completion_tokens", "seed"]),
        ("gemini.yaml", 943718, "max_tokens", ["max_tokens", "temperature", "top_p", "seed"]),
        ("glm.yaml", 131072, "max_tokens", ["max_tokens", "temperature", "top_p", "seed"]),
        ("deepseek.yaml", 393216, "max_tokens", ["max_tokens", "temperature", "top_p", "seed"]),
    ]:
        monkeypatch.setattr(router, "provider_capabilities", lambda *args, cap=cap, supported=supported: {
            "max_completion_tokens": cap, "supported_parameters": supported,
        })
        cfg = router.load_openrouter_config(router.DEFAULT_CONFIG.parent / filename)
        profile_model = cfg.llm.models[0].init_client(cfg.llm.models[0])
        assert asyncio.run(profile_model.generate("test", seed=42)) == "OK"
        wire = calls[-1]
        assert wire[token_key] == min(cap, 512000)
        assert wire["model"] == cfg.llm.models[0].name
        assert wire["provider"] == cfg.llm.models[0].init_client.keywords["request_body"]["provider"]
        assert ("seed" in wire) == ("seed" in supported)
        assert ("temperature" in wire) == ("temperature" in supported)
        assert "allow_non_zdr" not in wire and wire["provider"]["allow_fallbacks"] is False


@pytest.mark.parametrize("where", ["top", "model", "evaluator"])
def test_inline_credentials_are_rejected(settings, tmp_path, where):
    if where == "top":
        target = settings["llm"]
    elif where == "model":
        target = settings["llm"]["models"][0]
    else:
        settings["llm"]["evaluator_models"] = [{"name": "openai/gpt-6-luna"}]
        target = settings["llm"]["evaluator_models"][0]
    target["api_key"] = "do-not-copy-credentials"
    with pytest.raises(ValueError, match="Do not put api_key"):
        router.load_openrouter_config(write_config(tmp_path, settings))


def test_endpoint_override_is_rejected(settings, tmp_path):
    settings["llm"]["models"][0]["api_base"] = "https://unreviewed.invalid/v1"
    with pytest.raises(ValueError, match="official API endpoint"):
        router.load_openrouter_config(write_config(tmp_path, settings))


def test_key_alias_and_primary_precedence(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "primary-unit-key")
    monkeypatch.setenv("OR_KEY", "alias-unit-key")
    assert router.api_key() == "primary-unit-key"
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert router.api_key() == "alias-unit-key"
    monkeypatch.delenv("OR_KEY")
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY or OR_KEY"):
        router.api_key()


def test_factories_survive_worker_serialization_without_keys(mocked_api, settings, tmp_path):
    settings["llm"]["evaluator_models"] = [{"name": "openai/gpt-6-luna"}]
    config = router.load_openrouter_config(write_config(tmp_path, settings), usage_directory=tmp_path / "usage")
    for model_cfg in config.llm.models + config.llm.evaluator_models:
        # This is the asdict + pickle boundary used by OpenEvolve's workers.
        serialized = pickle.dumps(asdict(model_cfg))
        assert b"unit-test-key" not in serialized
        restored = LLMModelConfig(**pickle.loads(serialized))
        ensemble = LLMEnsemble([restored])
        assert isinstance(ensemble.models[0], router.OpenRouterLLM)
        assert asyncio.run(ensemble.generate("test")) == "OK"
    assert len(list((tmp_path / "usage").glob("*.json"))) == 2


def test_http_error_is_sanitized_before_retry_logging(mocked_api, caplog):
    calls, responses = mocked_api
    responses.append(httpx.Response(400, json={
        "error": {"message": "private-prompt unit-test-key", "type": "invalid_request_error"},
    }))
    config = router.load_openrouter_config()
    model = config.llm.models[0].init_client(config.llm.models[0])
    with pytest.raises(RuntimeError, match="BadRequestError, status=400") as raised:
        asyncio.run(model.generate("private-prompt", retries=0))
    assert len(calls) == 1
    assert "private-prompt" not in str(raised.value) + caplog.text
    assert "unit-test-key" not in str(raised.value) + caplog.text


def test_dry_run_requires_no_credentials_or_client(monkeypatch, capsys):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OR_KEY", raising=False)
    monkeypatch.setattr("sys.argv", ["openrouter", "--dry-run"])
    def no_client(**kwargs):
        raise AssertionError("A dry run must not construct an API client")
    monkeypatch.setattr(router.openai, "AsyncOpenAI", no_client)
    router.main()
    result = json.loads(capsys.readouterr().out)
    assert result["url"] == f"{router.API_BASE}/chat/completions"
    assert result["provider"]["zdr"] is True
    assert result["provider"]["only"] == ["azure"]
    assert result["reasoning"] == {"enabled": True, "effort": "xhigh", "exclude": True}
    assert "messages" not in result and "api_key" not in result


@pytest.mark.parametrize("cap,expected", [(128000, 128000), (700000, 512000)])
def test_wire_limit_is_minimum_of_provider_and_config_budget(mocked_api, monkeypatch, cap, expected):
    calls, _ = mocked_api
    monkeypatch.setattr(router, "provider_capabilities", lambda *args: {
        "max_completion_tokens": cap, "supported_parameters": ["max_completion_tokens"],
    })
    config = router.load_openrouter_config()
    model = config.llm.models[0].init_client(config.llm.models[0])
    assert asyncio.run(model.generate("test", max_tokens=999999)) == "OK"
    assert calls[0]["max_completion_tokens"] == expected


def test_timeout_retries_are_automatic_and_bounded(mocked_api):
    calls, responses = mocked_api
    config = router.load_openrouter_config()
    model = config.llm.models[0].init_client(config.llm.models[0])
    model.retry_delay = 0
    responses.append(httpx.ReadTimeout("private transport detail"))
    assert asyncio.run(model.generate("test")) == "OK"
    assert len(calls) == 2
    calls.clear()
    responses.extend([httpx.ReadTimeout("private transport detail")] * 3)
    with pytest.raises(RuntimeError, match="APITimeoutError"):
        asyncio.run(model.generate("test"))
    assert len(calls) == 3


def test_wall_timeout_cancels_transport_before_retry(mocked_api, monkeypatch, tmp_path):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    state = {"active": 0, "peak": 0, "closed": 0, "calls": 0}

    async def hang(**kwargs):
        state["active"] += 1
        state["calls"] += 1
        state["peak"] = max(state["peak"], state["active"])
        try:
            await asyncio.sleep(10)
        finally:
            state["active"] -= 1

    @asynccontextmanager
    async def client(**kwargs):
        try:
            yield SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=hang)))
        finally:
            state["closed"] += 1

    monkeypatch.setattr(router.openai, "AsyncOpenAI", client)
    config = router.load_openrouter_config(usage_directory=tmp_path / "usage")
    model = config.llm.models[0].init_client(config.llm.models[0])
    model.retry_delay = 0
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(model.generate("test", timeout=0.01))
    assert state == {"active": 0, "peak": 1, "closed": 3, "calls": 3}
    records = [json.loads(p.read_text()) for p in (tmp_path / "usage").glob("*.json")]
    assert len(records) == 3 and all(r["status"] == "cancelled" and r["cost_usd"] is None for r in records)


@pytest.mark.parametrize("kind", ["response", "truncated", "error", "timeout"])
def test_cost_ledger_retains_each_actual_attempt_without_content(mocked_api, tmp_path, kind):
    from evolve_harness.llm.accounting import summarize_usage
    calls, responses = mocked_api
    if kind == "timeout":
        responses.extend([httpx.ReadTimeout("unit-test-key private-prompt")] * 3)
    else:
        body = {
            "id": "gen-paid", "object": "chat.completion", "created": 1,
            "model": "openai/gpt-6-luna", "provider": "Azure",
            "choices": [{"index": 0, "finish_reason": "length" if kind == "truncated" else "stop",
                         "message": {"role": "assistant", "content": "private-completion"}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13, "cost": 0.125,
                      "prompt_tokens_details": {"cached_tokens": 8, "cache_write_tokens": 3,
                                               "private": "unit-test-key private-prompt"}},
        }
        if kind == "error":
            body["error"] = {"message": "unit-test-key private-prompt"}
        responses.append(httpx.Response(400 if kind == "error" else 200, json=body))
    config = router.load_openrouter_config(usage_directory=tmp_path / "usage")
    model = config.llm.models[0].init_client(config.llm.models[0])
    model.retry_delay = 0
    if kind == "response":
        assert asyncio.run(model.generate("private-prompt")) == "private-completion"
    else:
        with pytest.raises((RuntimeError, ValueError)):
            asyncio.run(model.generate("private-prompt", retries=2 if kind == "timeout" else 0))
    paths = list((tmp_path / "usage").glob("*.json"))
    assert len(paths) == len(calls) == (3 if kind == "timeout" else 1)
    assert all(not any(secret in p.read_text() for secret in
                       ("unit-test-key", "private-prompt", "private-completion")) for p in paths)
    summary = summarize_usage(tmp_path / "usage")
    if kind == "timeout":
        assert summary["statuses"]["timeout"] == 3 and summary["cost_usd"] is None
        assert summary["units_with_unknown_or_conflicting_cost"] == 3
        assert summary["prompt_cache"]["cached_tokens"]["tokens"] is None
        assert summary["prompt_cache"]["cached_tokens"]["unknown_or_conflicting_units"] == 3
    else:
        assert summary["cost_usd"] == summary["reported_cost_usd"] == 0.125
        record = json.loads(paths[0].read_text())
        assert record["generation_id"] == "gen-paid"
        assert record["usage"]["total_tokens"] == 13
        assert record["usage"]["prompt_tokens_details"] == {"cached_tokens": 8, "cache_write_tokens": 3}
        assert summary["prompt_cache"]["cached_tokens"]["tokens"] == 8
        assert summary["prompt_cache"]["cache_write_tokens"]["tokens"] == 3
        assert record["sdk_retries"] == 0


def test_public_metadata_uses_narrowest_allowed_endpoint(monkeypatch):
    import io
    endpoints = [
        {"tag": "azure", "max_completion_tokens": 128000, "supported_parameters": ["max_completion_tokens", "temperature"]},
        {"tag": "azure/us", "max_completion_tokens": 64000, "supported_parameters": ["max_completion_tokens"]},
        {"tag": "other", "max_completion_tokens": 1, "supported_parameters": ["max_tokens"]},
    ]
    def fetch(url, timeout):
        assert url == f"{router.API_BASE}/models/openai/gpt-6-luna/endpoints" and timeout == 20
        return io.BytesIO(json.dumps({"data": {"endpoints": endpoints}}).encode())
    monkeypatch.setattr(router, "urlopen", fetch)
    result = router.provider_capabilities("openai/gpt-6-luna", ("azure",))
    assert result["max_completion_tokens"] == 64000
    assert result["supported_parameters"] == ["max_completion_tokens"]
    endpoints.append({"tag": "azure/us/other", "max_completion_tokens": 1,
                      "supported_parameters": ["max_tokens"]})
    exact = router.provider_capabilities("openai/gpt-6-luna", ("azure/us",))
    assert exact["max_completion_tokens"] == 64000  # slash-qualified tags are exact
    endpoints[1]["max_completion_tokens"] = None
    with pytest.raises(RuntimeError, match="Cannot verify"):
        router.provider_capabilities("openai/gpt-6-luna", ("azure",))


def test_unknown_provider_cap_never_sends_inference(mocked_api, monkeypatch):
    calls, _ = mocked_api
    def fail(*args):
        raise RuntimeError("Cannot verify provider limit")
    monkeypatch.setattr(router, "provider_capabilities", fail)
    config = router.load_openrouter_config()
    model = config.llm.models[0].init_client(config.llm.models[0])
    with pytest.raises(RuntimeError, match="Cannot verify"):
        asyncio.run(model.generate("test", retries=0))
    assert not calls


def test_smoke_test_is_one_small_fixed_prompt(monkeypatch, capsys, mocked_api):
    calls, _ = mocked_api
    monkeypatch.setattr("sys.argv", ["openrouter", "--smoke-test"])
    router.main()
    assert json.loads(capsys.readouterr().out)["status"] == "OK"
    assert len(calls) == 1
    assert calls[0]["max_completion_tokens"] == 16
    assert calls[0]["messages"] == [
        {"role": "system", "content": "You are a connectivity test."},
        {"role": "user", "content": "Reply with exactly OK."},
    ]
