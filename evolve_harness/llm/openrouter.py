"""OpenEvolve client for closed-route OpenRouter requests.

Credentials stay in the environment, not the serialized OpenEvolve config.
Use the supported init_client hook rather than changing backend code.
The default CLI action previews routing without credentials or network access.
"""
from __future__ import annotations

import argparse
import asyncio
from copy import deepcopy
from functools import partial
import json
from pathlib import Path
import uuid
from urllib.parse import quote
from urllib.request import urlopen

import openai
import yaml
from openevolve.config import Config
from evolve_harness.llm.chat import ChatCompletionLLM, ModelOutputError, environment_key, output_budget

API_BASE = "https://openrouter.ai/api/v1"
REASONING_EFFORTS = {"max", "xhigh", "high", "medium", "low", "minimal", "none"}
PROFILES = Path(__file__).parent / "profiles"
DEFAULT_CONFIG = PROFILES / "luna.yaml"


def request_policy(settings, *, allow_non_zdr=False):
    """Validate the wire policy, never silently expanding provider eligibility."""
    if type(allow_non_zdr) is not bool:
        raise ValueError("Non-ZDR acknowledgement must be boolean")
    if not isinstance(settings, dict) or set(settings) - {"provider", "reasoning"}:
        raise ValueError("openrouter accepts only provider and reasoning mappings")
    provider = deepcopy(settings.get("provider", {}))
    if not isinstance(provider, dict):
        raise ValueError("OpenRouter provider must be a mapping")
    if set(provider) - {"order", "only", "allow_fallbacks", "zdr", "sort", "require_parameters"}:
        raise ValueError("Unsupported OpenRouter provider option; use standard wire fields")
    zdr = provider.get("zdr", True)
    if type(zdr) is not bool or (not zdr and not allow_non_zdr):
        raise ValueError("OpenRouter requires provider.zdr=true unless this profile explicitly acknowledges non-ZDR")
    if allow_non_zdr and zdr:
        raise ValueError("allow_non_zdr requires explicit provider.zdr=false in this profile")
    if provider.get("allow_fallbacks", False) is not False:
        raise ValueError("OpenRouter requires provider.allow_fallbacks=false")
    for key in ("order", "only"):
        if key not in provider:
            continue
        values = provider[key]
        if not isinstance(values, list) or not values or any(
            not isinstance(value, str) or not value.strip() for value in values
        ):
            raise ValueError(f"OpenRouter provider.{key} must be a nonempty list of slugs")
        values = [value.strip() for value in values]
        if len(set(values)) != len(values):
            raise ValueError(f"OpenRouter provider.{key} must contain unique slugs")
        provider[key] = values
    if "only" not in provider and "order" in provider:
        provider["only"] = list(provider["order"])
    if not provider.get("only"):
        raise ValueError("OpenRouter requires an explicit closed provider allowlist")
    if not set(provider.get("order", [])).issubset(provider["only"]):
        raise ValueError("OpenRouter provider.order must stay within provider.only")
    if "require_parameters" in provider and type(provider["require_parameters"]) is not bool:
        raise ValueError("OpenRouter provider.require_parameters must be boolean")
    if "sort" in provider and provider["sort"] not in {"price", "throughput", "latency"}:
        raise ValueError("OpenRouter provider.sort must be price, throughput, or latency")
    provider.update(zdr=zdr, allow_fallbacks=False)

    reasoning = deepcopy(settings.get("reasoning", {}))
    if not isinstance(reasoning, dict) or set(reasoning) - {"enabled", "effort", "max_tokens", "exclude"}:
        raise ValueError("Unsupported OpenRouter reasoning option")
    for key in ("enabled", "exclude"):
        if key in reasoning and type(reasoning[key]) is not bool:
            raise ValueError(f"OpenRouter reasoning.{key} must be boolean")
    if "effort" in reasoning and (
        not isinstance(reasoning["effort"], str)
        or reasoning["effort"] not in REASONING_EFFORTS
    ):
        raise ValueError(
            "OpenRouter reasoning.effort must be one of "
            + ", ".join(sorted(REASONING_EFFORTS))
        )
    if "max_tokens" in reasoning and (
        type(reasoning["max_tokens"]) is not int or reasoning["max_tokens"] < 1
    ):
        raise ValueError("OpenRouter reasoning.max_tokens must be a positive integer")
    if "effort" in reasoning and "max_tokens" in reasoning:
        raise ValueError("Set reasoning.effort or reasoning.max_tokens, not both")
    if reasoning.get("enabled") is False and {"effort", "max_tokens"} & reasoning.keys():
        raise ValueError("Disabled reasoning cannot also request an effort or token budget")
    return {"provider": provider, "reasoning": reasoning}


def api_key():
    return environment_key("OPENROUTER_API_KEY", "OR_KEY")


def provider_capabilities(model, providers, *, require_output_limit=True):
    """Read public endpoint metadata without credentials or material data.

    A base provider slug can route to regional variants. Use the smallest known
    output cap and common parameters across all eligible listed variants. Unknown
    caps fail closed, rather than sending our potentially much larger budget.
    """
    url = f"{API_BASE}/models/{quote(model, safe='/')}/endpoints"
    try:
        with urlopen(url, timeout=20) as response:
            content = response.read(2_000_001)
        if len(content) > 2_000_000:
            raise ValueError("Oversized metadata")
        endpoints = json.loads(content)["data"]["endpoints"]
        selected = []
        for provider in providers:
            matches = [e for e in endpoints if isinstance(e.get("tag"), str)
                       and (e["tag"] == provider or ("/" not in provider and e["tag"].startswith(provider + "/")))]
            if not matches:
                raise ValueError("No provider endpoints")
            selected.extend(matches)
        caps = [e.get("max_completion_tokens") for e in selected]
        cap = min(caps) if caps and all(type(c) is int and c > 0 for c in caps) else None
        supported = set.intersection(*(set(e["supported_parameters"]) for e in selected))
        if require_output_limit and (cap is None or not {"max_completion_tokens", "max_tokens"} & supported):
            raise ValueError("No verified common output-limit parameter and cap")
        return {"max_completion_tokens": cap, "supported_parameters": sorted(supported),
                "endpoint_tags": sorted({e["tag"] for e in selected})}
    except Exception:
        raise RuntimeError("Cannot verify OpenRouter provider output limits; no inference request sent") from None


class _ReasoningReply(dict):
    """Public assistant message for journals; provider continuation fields live only on this object."""
    def __init__(self, public, continuation):
        super().__init__(public)
        self.continuation = continuation


class OpenRouterLLM(ChatCompletionLLM):
    """Enforce closed OpenRouter routing and live endpoint capabilities."""

    def __init__(self, model_cfg, *, request_body, usage_directory=None, allow_non_zdr=False,
                 workspace_exclude_reasoning=None, workspace_replay=False):
        if model_cfg.reasoning_effort is not None or model_cfg.manual_mode:
            raise ValueError("Use structured openrouter.reasoning and API mode")
        self.request_body = deepcopy(request_body)
        self.allow_non_zdr = allow_non_zdr
        self.workspace_replay = workspace_replay
        self.workspace_exclude_reasoning = (request_body['reasoning'].get('exclude', False)
                                           if workspace_exclude_reasoning is None else workspace_exclude_reasoning)
        request_policy({key: self.request_body[key] for key in ("provider", "reasoning")}, allow_non_zdr=allow_non_zdr)
        super().__init__(model_cfg, api_base=API_BASE, provider_name="OpenRouter", get_api_key=api_key,
                         usage_directory=usage_directory, session_id=self.request_body["session_id"])
        self.provider_caps = None

    async def prepare_request(self, params):
        if params.get("reasoning_effort") is not None:
            raise ValueError("Use structured openrouter.reasoning, not reasoning_effort")
        policy = request_policy({key: self.request_body[key] for key in ("provider", "reasoning")},
                                allow_non_zdr=self.allow_non_zdr)
        if self.workspace_replay and 'tools' in params:
            policy['reasoning']['exclude'] = self.workspace_exclude_reasoning
            params['messages'] = [{**m, **m.continuation} if isinstance(m, _ReasoningReply) else m
                                  for m in params['messages']]
        body = {**policy, "session_id": self.request_body["session_id"]}
        requested = params.pop("max_tokens", params.pop("max_completion_tokens", self.max_tokens))
        ceiling = output_budget(requested, self.max_tokens)
        if self.provider_caps is None:
            self.provider_caps = await asyncio.to_thread(
                provider_capabilities, self.model, tuple(policy["provider"]["only"]),
                **({"require_output_limit": False} if ceiling is None else {}),
            )
        cap, supported = self.provider_caps["max_completion_tokens"], self.provider_caps["supported_parameters"]
        if ceiling is not None and (cap is None or not {"max_completion_tokens", "max_tokens"}.intersection(supported)):
            raise RuntimeError("Cannot verify OpenRouter provider output limits; no inference request sent")
        effective = min(ceiling, cap) if ceiling is not None else None
        if "tools" in params and "tools" not in supported:
            raise RuntimeError("The allowed OpenRouter endpoints do not all support tools; no inference request sent")
        token_key = "max_completion_tokens" if "max_completion_tokens" in supported else "max_tokens"
        if effective is not None:
            params[token_key] = effective
        for key in ("temperature", "top_p", "seed"):
            if key not in supported:
                params.pop(key, None)
        return params, body, {"output_token_limit": effective,
                              "provider_output_cap": self.provider_caps["max_completion_tokens"]}

    def _tool_message(self, message, calls):
        public = super()._tool_message(message, calls)
        if self.workspace_replay and not self.workspace_exclude_reasoning:
            details = getattr(message, 'reasoning_details', None)
            if details is not None:
                return _ReasoningReply(public, {'reasoning_details': details})
            # Some Chat routes return only the older text field. Never synthesize a block or send both formats.
            reasoning = getattr(message, 'reasoning', None)
            if reasoning is not None:
                return _ReasoningReply(public, {'reasoning': reasoning})
        return public


def load_openrouter_config(path=DEFAULT_CONFIG, *, usage_directory=None, session_id=None):
    """Attach a picklable client factory to evolution AND evaluator models.

    Environment keys are resolved only when a client is constructed, so config
    serialization and dry runs never need or retain the credential. A search
    supplies one opaque session_id shared by all configurations in that run.
    """
    try:
        data = deepcopy(path) if isinstance(path, dict) else yaml.safe_load(Path(path).read_text())
    except yaml.YAMLError:
        raise ValueError("Invalid OpenRouter configuration YAML") from None
    if not isinstance(data, dict) or "openrouter" not in data or not isinstance(data.get("llm"), dict):
        raise ValueError("Configuration requires llm and openrouter mappings")
    routing = dict(data.pop("openrouter"))
    allow_non_zdr = routing.pop("allow_non_zdr", False)
    if type(allow_non_zdr) is not bool:
        raise ValueError("openrouter.allow_non_zdr must be an explicit boolean acknowledgement")
    override = routing.pop('workspace_exclude_reasoning', None)
    if override is not None and type(override) is not bool:
        raise ValueError('openrouter.workspace_exclude_reasoning must be boolean')
    body = request_policy(routing, allow_non_zdr=allow_non_zdr)
    workspace_exclude = body['reasoning'].get('exclude', False) if override is None else override
    if session_id is not None and (not isinstance(session_id, str) or not session_id.strip()):
        raise ValueError("session_id must be a nonempty opaque string")
    body["session_id"] = session_id if session_id is not None else f"evolve-{uuid.uuid4().hex}"
    raw_llm = data["llm"]
    for layer in [raw_llm, *raw_llm.get("models", []), *raw_llm.get("evaluator_models", [])]:
        if not isinstance(layer, dict):
            raise ValueError("LLM model entries must be mappings")
        if "api_key" in layer:
            raise ValueError("Do not put api_key in config; use OPENROUTER_API_KEY or OR_KEY")
        if "extra_body" in layer or "init_client" in layer:
            raise ValueError("Configure request policy in openrouter, not extra_body or init_client")
    raw_llm.setdefault("max_tokens", None)
    config = Config.from_dict(data)
    if not config.llm.models:
        raise ValueError("Configure at least one OpenRouter model")
    for model_cfg in [config.llm, *config.llm.models, *config.llm.evaluator_models]:
        if (model_cfg.api_base or "").rstrip("/") != API_BASE:
            raise ValueError("All OpenRouter models must use the official API endpoint")
        if model_cfg.reasoning_effort is not None or model_cfg.manual_mode:
            raise ValueError("Use structured openrouter.reasoning and API mode")
        output_budget(model_cfg.max_tokens)
    factory = partial(OpenRouterLLM, request_body=body,
                      usage_directory=str(usage_directory) if usage_directory is not None else None,
                      allow_non_zdr=allow_non_zdr, workspace_exclude_reasoning=workspace_exclude)
    for model_cfg in config.llm.models + config.llm.evaluator_models:
        model_cfg.init_client = factory
    config.llm.update_model_params({"system_message": config.prompt.system_message})
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true", help="Preview routing; no key or network needed (default)")
    action.add_argument("--smoke-test", action="store_true", help="Send one fixed OK prompt; may incur API charges")
    args = parser.parse_args()
    try:
        config = load_openrouter_config(args.config)
        model_cfg = config.llm.models[0]
        if not args.smoke_test:
            print(json.dumps({
                "url": f"{model_cfg.api_base}/chat/completions", "model": model_cfg.name,
                "configured_output_budget": model_cfg.max_tokens,
                "effective_output_limit": ("provider-controlled; no output limit sent" if model_cfg.max_tokens is None else
                                           "min(request budget, configured budget, live provider cap)"),
                "provider_limit_lookup": "Public GET before inference; not performed during dry-run",
                "timeout_seconds": model_cfg.timeout, "retries": model_cfg.retries,
                "non_zdr_acknowledged": model_cfg.init_client.keywords["allow_non_zdr"],
                "stream": False, **model_cfg.init_client.keywords["request_body"],
            }, indent=2))
            return
        llm = model_cfg.init_client(model_cfg)
        answer = asyncio.run(llm.generate_with_context(
            system_message="You are a connectivity test.",
            messages=[{"role": "user", "content": "Reply with exactly OK."}],
            max_tokens=16, retries=0,
        ))
        if answer.strip() != "OK":
            raise RuntimeError("OpenRouter responded, but did not return the expected OK")
        print(json.dumps({"status": "OK", "model": model_cfg.name, "usage": llm.last_usage}))
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
