"""Offline checks for the optional model-only Pi subscription adapter."""
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import pickle
import shutil
import subprocess
import sys

import pytest
import yaml
from openevolve.config import LLMConfig, LLMModelConfig

from evolve_harness.llm import codex
from evolve_harness.llm.chat import ModelOutputError
from evolve_harness.llm.config import describe_llm_config, load_llm_config

PROFILE = codex.BRIDGE_DIRECTORY.parent / "profiles/codex.yaml"


def client(**kwargs):
    config = load_llm_config(PROFILE, **kwargs)
    model = config.llm.models[0]
    return model.init_client(model)


def response(**kwargs):
    return {"ok": True, "text": "private-answer", "provider_output_cap": 128000,
            "response_id": "resp-test", "request_id": "req-test", "response_model": "gpt-5.5", "http_status": 200,
            "usage": {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13,
                      "cost": 999, "prompt_tokens_details": {"cached_tokens": 8}}, "cost": 999, **kwargs}


def test_profile_is_offline_picklable_and_identifies_subscription(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Preview must not construct a bridge or read credentials")
    monkeypatch.setattr(codex, "bridge_command", forbidden)
    monkeypatch.setattr(codex, "auth_file", forbidden)
    config = pickle.loads(pickle.dumps(load_llm_config(PROFILE, session_id="opaque")))
    assert config.llm.provider == "pi_codex" and config.llm.api_key is None
    assert all(m.init_client.func is codex.PiSubscriptionLLM
               for m in config.llm.models + config.llm.evaluator_models)
    assert all(m.max_tokens is None for m in [config.llm, *config.llm.models])
    # Reconstruct exactly as the spawned OpenEvolve workers do.
    raw = config.to_dict()["llm"]
    for group in ("models", "evaluator_models"):
        raw[group] = [LLMModelConfig(**spec) for spec in raw[group]]
    rebuilt = LLMConfig(**raw)
    assert rebuilt.models[0].init_client.func is codex.PiSubscriptionLLM
    route = describe_llm_config(config)
    assert route["llm_api_kind"] == "pi_codex"
    assert route["llm_provider"]["authentication"] == "oauth"
    assert "provider-controlled" in route["llm_output_limit"]
    assert client().model == "gpt-5.5"  # Construction also needs neither Node nor credentials.


@pytest.mark.parametrize("change", [
    {"api_key": "secret"}, {"api_base": "https://other.example"}, {"manual_mode": True},
    {"models": [{"name": "gpt-5.5", "provider": "openai"}]}, {"extra_body": {}},
    {"max_tokens": 100}, {"temperature": 1}, {"top_p": 0.9},
    {"timeout": 0}, {"retry_delay": -1}, {"retries": True}, {"reasoning_effort": "unknown"},
    {"models": [{"name": "openai/gpt-5.5"}]},
])
def test_profile_rejects_mixed_routes_secrets_and_unsupported_options(tmp_path, change):
    data = yaml.safe_load(PROFILE.read_text())
    data["llm"].update(deepcopy(change))
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError):
        load_llm_config(path)


def test_prompts_and_history_are_forwarded_without_additions_and_cost_is_unknown(monkeypatch, tmp_path):
    calls = []
    async def bridge(request):
        calls.append(request)
        return response()
    monkeypatch.setattr(codex, "_bridge_request", bridge)
    llm = client(usage_directory=tmp_path, session_id="opaque")
    messages = [{"role": "user", "content": "private-user 雪"},
                {"role": "assistant", "content": "previous reply"},
                {"role": "user", "content": "continue"}]
    assert asyncio.run(llm.generate_with_context("private-system", messages, seed=42)) == "private-answer"
    assert calls == [{"model": "gpt-5.5", "system_prompt": "private-system", "messages": messages,
                      "thinking": "high", "session_id": "opaque"}]
    assert llm.last_usage["prompt_tokens"] == 11
    assert llm.last_usage["provider_output_cap"] == 128000
    text = next(tmp_path.glob("*.json")).read_text()
    record = json.loads(text)
    assert record["cost_usd"] is None and record["usage"]["total_tokens"] == 13
    assert record["provider_host"] == "chatgpt.com" and record["generation_id"] == "resp-test"
    assert record["sdk_retries"] == 0
    assert record["request_parameters"]["output_limit_source"] == "provider"
    assert "cost" not in record and "cost" not in record["usage"]  # discard both bridge cost estimates
    assert all(secret not in text for secret in ("private-user", "private-system", "private-answer"))


@pytest.mark.parametrize("category,attempts,exception", [
    ("authentication", 1, codex.SubscriptionError), ("quota", 1, codex.SubscriptionError),
    ("provider_error", 3, codex.SubscriptionError), ("truncated", 1, ModelOutputError),
    ("unexpected_output", 1, ModelOutputError), ("empty_response", 1, ModelOutputError),
])
def test_failures_retain_usage_without_retrying_quota_or_unusable_output(monkeypatch, tmp_path, category, attempts, exception):
    calls = []
    async def bridge(request):
        calls.append(request)
        return response(ok=False, error_type=category)
    monkeypatch.setattr(codex, "_bridge_request", bridge)
    llm = client(usage_directory=tmp_path)
    llm.retry_delay = 0
    with pytest.raises(exception):
        asyncio.run(llm.generate("private-prompt"))
    records = [json.loads(p.read_text()) for p in tmp_path.glob("*.json")]
    assert len(calls) == len(records) == attempts
    assert all(r["usage"]["total_tokens"] == 13 and r["cost_usd"] is None for r in records)
    assert llm.last_usage is None


def test_timeout_stops_child_before_retry(monkeypatch, tmp_path):
    events = tmp_path / "events"
    # A real local subprocess, not Node: always safe/offline and exercises cleanup.
    script = (
        "import signal,time,sys\n"
        f"p={str(events)!r}\n"
        "def note(s):\n with open(p,'a') as f: f.write(s+'\\n')\n"
        "def stop(*args):\n note('stop'); sys.exit(0)\n"
        "signal.signal(signal.SIGTERM,stop)\n"
        "sys.stdin.read(); note('start'); time.sleep(60)\n"
    )
    monkeypatch.setattr(codex, "bridge_command", lambda _: [sys.executable, "-c", script])
    llm = client(usage_directory=tmp_path / "usage")
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(llm.generate("test", timeout=0.2, retries=1, retry_delay=0))
    assert events.read_text().splitlines() == ["start", "stop", "start", "stop"]
    assert all(json.loads(p.read_text())["status"] == "timeout" for p in (tmp_path / "usage").glob("*.json"))


def test_bridge_dependency_is_optional_and_setup_is_explicit(monkeypatch, tmp_path):
    monkeypatch.setattr(codex, "BRIDGE_DIRECTORY", tmp_path)
    with pytest.raises(RuntimeError, match="optional"):
        codex.bridge_command("complete")
    assert client().model  # No dependency lookup during profile/client construction.


def test_node_transport_offline():
    if not shutil.which("node") or not (codex.BRIDGE_DIRECTORY / "node_modules/@earendil-works/pi-ai/package.json").exists():
        pytest.skip("Optional Node bridge dependencies are not installed")
    result = subprocess.run(["node", "--test", str(Path(__file__).with_name("codex_bridge.test.mjs"))],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
