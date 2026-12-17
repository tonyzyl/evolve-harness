"""Opt-in Pi model/OAuth adapter. No Pi/Codex agent or global CLI is used."""
from __future__ import annotations

import argparse
import asyncio
from functools import partial
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
import uuid

from openevolve.config import Config
from openevolve.llm.base import LLMInterface

from evolve_harness.llm.accounting import APIAttempt, prompt_cache_usage
from evolve_harness.llm.chat import ModelOutputError

API_BASE = "https://chatgpt.com/backend-api"
PROVIDER = "pi_codex"
BRIDGE_DIRECTORY = Path(__file__).parent / "node"
THINKING = {"none", "off", "minimal", "low", "medium", "high", "xhigh", "max"}
ERRORS = {"authentication", "quota", "model_unavailable", "unsupported_reasoning", "invalid_request",
          "provider_error", "bridge_error", "timeout", "truncated", "unexpected_output", "empty_response"}


class SubscriptionError(RuntimeError):
    """Content-free failure; authentication and quota errors never fall back to APIs."""

    def __init__(self, category):
        self.category = category if isinstance(category, str) and category in ERRORS else "bridge_error"
        super().__init__(f"Pi subscription request failed ({self.category})")


def auth_file():
    """Dedicated app credentials; never implicitly read or modify Pi's auth.json."""
    configured = os.environ.get("EVOLVE_CODEX_AUTH_FILE")
    root = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state"))
    return Path(configured).expanduser().absolute() if configured else root / "evolve-harness" / "codex-auth.json"


def bridge_command(action):
    node = shutil.which("node")
    if not node or not (BRIDGE_DIRECTORY / "node_modules/@earendil-works/pi-ai/package.json").is_file():
        raise RuntimeError("Pi subscription support is optional: install Node.js and run "
                           "python -m evolve_harness.llm.codex setup")
    return [node, str(BRIDGE_DIRECTORY / "codex_bridge.mjs"), action, str(auth_file())]


def _request_settings(timeout, retries, retry_delay, effort):
    for name, value in (("timeout", timeout), ("retry_delay", retry_delay)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or (
            value <= 0 if name == "timeout" else value < 0
        ):
            raise ValueError(f"{name} must be finite and {'positive' if name == 'timeout' else 'nonnegative'}")
    if type(retries) is not int or retries < 0:
        raise ValueError("Retries must be a nonnegative integer")
    if not isinstance(effort, str) or effort not in THINKING:
        raise ValueError("Pi subscription reasoning_effort must be one of " + ", ".join(sorted(THINKING)))


def load_codex_config(data, *, usage_directory=None, session_id=None):
    """Offline validation and picklable factories, without Node or credential access."""
    raw = data["llm"]
    layers = [raw]
    for group in ("models", "evaluator_models"):
        specs = raw.get(group, [])
        if not isinstance(specs, list):
            raise ValueError(f"llm.{group} must be a list")
        layers.extend(specs)
    for layer in layers:
        if not isinstance(layer, dict):
            raise ValueError("LLM model entries must be mappings")
        if {"api_key", "extra_body", "init_client"} & layer.keys():
            raise ValueError("Pi subscription profiles cannot contain credentials or custom request/client overrides")
        if layer.get("provider", PROVIDER) != PROVIDER or layer.get("manual_mode", False):
            raise ValueError("All models in a Pi subscription profile must use pi_codex")
        if not isinstance(layer.get("api_base", API_BASE), str) or layer.get("api_base", API_BASE).rstrip("/") != API_BASE:
            raise ValueError("Pi subscription credentials may only use the official subscription endpoint")
        if any(layer.get(key) is not None for key in ("max_tokens", "temperature", "top_p")):
            raise ValueError("Pi subscription output limits and sampling are provider-controlled; "
                             "omit max_tokens, temperature and top_p or set them to null")
    if "openai" in data or "openrouter" in data:
        raise ValueError("Pi subscription profiles cannot include API provider settings")
    native = {**raw, "api_base": API_BASE, "max_tokens": None}
    config = Config.from_dict({**data, "llm": native})
    if not config.llm.models:
        raise ValueError("Configure at least one Pi subscription model")
    if session_id is not None and (not isinstance(session_id, str) or not session_id.strip()):
        raise ValueError("session_id must be a nonempty opaque string")
    identity = session_id if session_id is not None else f"evolve-{uuid.uuid4().hex}"
    for model in [config.llm, *config.llm.models, *config.llm.evaluator_models]:
        # Upstream re-inherits null fields; these options are not sent by this adapter.
        model.max_tokens = model.temperature = model.top_p = None
        model.reasoning_effort = model.reasoning_effort or "medium"
        _request_settings(model.timeout, model.retries, model.retry_delay, model.reasoning_effort)
    for model in config.llm.models + config.llm.evaluator_models:
        if not isinstance(model.name, str) or not model.name.strip() or "/" in model.name:
            raise ValueError("Configure a native Pi subscription model ID, not a provider/model slug")
        model.init_client = partial(PiSubscriptionLLM,
                                   usage_directory=str(usage_directory) if usage_directory is not None else None,
                                   session_id=identity)
    config.llm.update_model_params({"system_message": config.prompt.system_message})
    return config


async def _bridge_request(request):
    try:
        process = await asyncio.create_subprocess_exec(
            *bridge_command("complete"), stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
    except OSError:
        raise SubscriptionError("bridge_error") from None
    communication = asyncio.create_task(process.communicate(json.dumps(request, allow_nan=False).encode()))
    try:
        output, _ = await asyncio.shield(communication)
    except asyncio.CancelledError:
        # Let an already-started rotating-token refresh persist before exit. Do
        # not leave the old inference running when a retry starts.
        if process.returncode is None:
            try:
                process.terminate()
            except ProcessLookupError:
                pass
        try:
            await asyncio.wait_for(asyncio.shield(communication), timeout=20)
        except asyncio.TimeoutError:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await communication
        raise
    try:
        result = json.loads(output)
    except (ValueError, UnicodeError):
        raise SubscriptionError("bridge_error") from None
    if process.returncode or not isinstance(result, dict):
        raise SubscriptionError("bridge_error")
    return result


def _counter(value):
    return value if type(value) is int and value >= 0 else None


def _usage(result):
    raw = result.get("usage")
    if not isinstance(raw, dict):
        return None
    return {**{key: _counter(raw.get(key)) for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
            "prompt_tokens_details": prompt_cache_usage(raw)}


class PiSubscriptionLLM(LLMInterface):
    """One stateless, cancellable model call; no agent, tools, or prompt additions."""

    def __init__(self, model_cfg, *, usage_directory=None, session_id=None):
        if model_cfg.api_key is not None or (model_cfg.api_base or "").rstrip("/") != API_BASE:
            raise ValueError("Pi subscription requires OAuth and the official subscription endpoint")
        self.model = model_cfg.name
        self.system_message = model_cfg.system_message
        self.timeout, self.retries, self.retry_delay = model_cfg.timeout, model_cfg.retries, model_cfg.retry_delay
        self.reasoning_effort = model_cfg.reasoning_effort or "medium"
        self.usage_directory, self.session_id = usage_directory, session_id
        self.last_usage = None

    async def generate(self, prompt, **kwargs):
        return await self.generate_with_context(self.system_message or "", [{"role": "user", "content": prompt}], **kwargs)

    async def generate_with_context(self, system_message, messages, **kwargs):
        self.last_usage = None
        if not isinstance(system_message, str) or not isinstance(messages, list) or not messages or any(
            not isinstance(message, dict) or message.get("role") not in {"user", "assistant"}
            or not isinstance(message.get("content"), str) for message in messages
        ):
            raise ValueError("Pi subscription requires a system string and text-only user/assistant messages")
        if set(kwargs) - {"timeout", "retries", "retry_delay", "reasoning_effort", "seed"}:
            raise ValueError("Unsupported Pi subscription generation option; output limits and sampling are provider-controlled")
        timeout, retries, delay = (kwargs.get("timeout", self.timeout), kwargs.get("retries", self.retries),
                                   kwargs.get("retry_delay", self.retry_delay))
        effort = kwargs.get("reasoning_effort", self.reasoning_effort)
        _request_settings(timeout, retries, delay, effort)
        request = {"model": self.model, "system_prompt": system_message,
                   "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
                   "thinking": "off" if effort == "none" else effort, "session_id": self.session_id}
        for index in range(retries + 1):
            try:
                with APIAttempt(self.usage_directory, model=self.model, session_id=self.session_id,
                                provider_host="chatgpt.com", request_parameters={
                                    "output_limit_source": "provider", "reasoning_effort": effort,
                                    "store": False, "stream": True, "tools_enabled": False,
                                }) as attempt:
                    result = await asyncio.wait_for(_bridge_request(request), timeout=timeout)
                    usage = _usage(result)
                    # Only normalized counters cross into accounting. Pi's estimated
                    # dollar cost is deliberately discarded, even if supplied.
                    attempt.response(SimpleNamespace(
                        id=result.get("response_id"), model=result.get("response_model"),
                        _request_id=result.get("request_id"),
                        usage=SimpleNamespace(**usage) if usage is not None else None,
                    ))
                    status = result.get("http_status")
                    attempt.record["http_status"] = status if type(status) is int else None
                    cap = _counter(result.get("provider_output_cap"))
                    attempt.record["request_parameters"]["provider_output_cap"] = cap
                    actual_effort = result.get("reasoning_effort")
                    if isinstance(actual_effort, str) and actual_effort in THINKING:
                        attempt.record["request_parameters"]["reasoning_effort"] = actual_effort
                    if result.get("ok") is not True:
                        failure = SubscriptionError(result.get("error_type"))
                        if failure.category in {"truncated", "empty_response", "unexpected_output"}:
                            raise ModelOutputError(f"Pi subscription returned unusable output ({failure.category})")
                        if failure.category == "timeout":
                            raise asyncio.TimeoutError("Pi subscription request timed out")
                        raise failure
                    text = result.get("text")
                    if not isinstance(text, str) or not text.strip():
                        raise ModelOutputError("Pi subscription returned no text content")
                    self.last_usage = ({**usage, "model": self.model, "provider_output_cap": cap,
                                        "output_limit_source": "provider"} if usage is not None else None)
                    return text
            except (SubscriptionError, asyncio.TimeoutError) as error:
                if index == retries or (isinstance(error, SubscriptionError)
                                        and error.category not in {"provider_error", "bridge_error"}):
                    raise
                await asyncio.sleep(delay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("setup", "login", "logout", "status", "models"))
    parser.add_argument("--device-code", action="store_true", help="Use device login for a headless machine")
    args = parser.parse_args()
    try:
        if args.action == "setup":
            npm = shutil.which("npm")
            if not npm:
                raise RuntimeError("Install Node.js (with npm) before setting up this optional provider")
            command = [npm, "ci", "--prefix", str(BRIDGE_DIRECTORY), "--ignore-scripts", "--no-audit", "--no-fund"]
        else:
            command = bridge_command(args.action)
            if args.action == "login" and args.device_code:
                command.append("device")
        completed = subprocess.run(command)
        if completed.returncode:
            parser.exit(1, "Pi subscription operation failed.\n")
    except (OSError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Cancelled.\n")


if __name__ == "__main__":
    main()
