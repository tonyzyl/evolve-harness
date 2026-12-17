"""Provider-dispatched profiles; previewing never constructs clients or reads keys."""
from __future__ import annotations

from dataclasses import fields
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import uuid

import yaml
from openevolve.config import Config, LLMModelConfig

from evolve_harness.llm.chat import output_budget
from evolve_harness.llm.openai import API_BASE as OPENAI_BASE, DirectOpenAILLM
from evolve_harness.llm.openrouter import DEFAULT_CONFIG, PROFILES, load_openrouter_config

PROFILE_FILE = "llm_profile.json"


def profile_bytes(path, manifest=None, manifest_dir=None):
    """Return immutable, comment-free config bytes and the original file digest. Never resolve credentials."""
    if manifest is not None and "llm_profile_sha256" in manifest:
        payload = (manifest_dir / PROFILE_FILE).read_bytes()
        if hashlib.sha256(payload).hexdigest() != manifest["llm_profile_sha256"]:
            raise ValueError("Frozen LLM configuration changed")
        return payload, manifest["llm_config_sha256"]
    raw = Path(path).read_bytes()
    original_hash = hashlib.sha256(raw).hexdigest()
    if manifest is not None and original_hash != manifest["llm_config_sha256"]:
        raise ValueError("Frozen LLM configuration changed")
    try:
        data = yaml.safe_load(raw)
    except yaml.YAMLError:
        raise ValueError("Invalid LLM configuration YAML") from None
    # Do not copy arbitrary annotations, comments or ignored YAML fields into run artifacts.
    def recognized(mapping, model, extra=()):
        if not isinstance(mapping, dict):
            raise ValueError("Campaign profile sections must be mappings")
        names = {f.name for f in fields(model)}.union(extra)
        return {key: value for key, value in mapping.items() if key in names}

    # Preserve fields explicitly rejected by the provider loaders so normalization
    # cannot turn a misconfigured profile into a different, accepted route.
    data = recognized(data, Config, ("openrouter", "openai"))
    schema = Config()
    for section in ("llm", "prompt", "database", "evaluator", "evolution_trace"):
        if section in data:
            data[section] = recognized(data[section], getattr(schema, section), ("extra_body",) if section == "llm" else ())
    llm = data.get("llm", {})
    for group in ("models", "evaluator_models"):
        if group in llm:
            llm[group] = [recognized(model, LLMModelConfig, ("extra_body",)) for model in llm[group]]
    # Provider-specific sections and literal credentials are checked by load_llm_config before publication.
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(), original_hash


def load_llm_config(path=DEFAULT_CONFIG, *, usage_directory=None, session_id=None):
    """Load an OpenRouter, direct OpenAI, or opt-in Pi subscription profile.

    A profile uses one official endpoint for all generation/evaluator models.
    Client factories stay picklable and credentials stay out of serialization.
    """
    try:
        data = json.loads(path) if isinstance(path, bytes) else yaml.safe_load(Path(path).read_text())
    except yaml.YAMLError:
        raise ValueError("Invalid LLM configuration YAML") from None
    if not isinstance(data, dict) or not isinstance(data.get("llm"), dict):
        raise ValueError("Configuration requires an llm mapping")
    if data["llm"].get("provider") == "pi_codex":
        from evolve_harness.llm.codex import load_codex_config
        return load_codex_config(data, usage_directory=usage_directory, session_id=session_id)
    if "openai" in data:
        raise ValueError("Direct OpenAI settings belong in llm, not an openai mapping")
    if "openrouter" in data:
        return load_openrouter_config(data, usage_directory=usage_directory, session_id=session_id)
    raw = data["llm"]
    for layer in [raw, *raw.get("models", []), *raw.get("evaluator_models", [])]:
        if not isinstance(layer, dict):
            raise ValueError("LLM model entries must be mappings")
        if "api_key" in layer:
            raise ValueError("Do not put api_key in config; use OPENAI_API_KEY")
        if {"extra_body", "init_client"} & layer.keys():
            raise ValueError("Use native llm parameters, not extra_body or init_client")
    sampling = {key: raw[key] for key in ("temperature", "top_p") if key in raw}
    raw.setdefault("max_tokens", None)  # Never inherit the standalone backbone's 4,096-token fallback.
    config = Config.from_dict(data)
    # Upstream drops top-level null sampling fields and re-inherits defaults.
    # Restore preview values; factories retain explicit omission across model
    # inheritance and configuration round trips that restore those defaults.
    for key, value in sampling.items():
        setattr(config.llm, key, value)
    if not config.llm.models:
        raise ValueError("Configure at least one OpenAI model")
    for model in [config.llm, *config.llm.models, *config.llm.evaluator_models]:
        if (model.api_base or "").rstrip("/") != OPENAI_BASE:
            raise ValueError(f"All OpenAI models must use {OPENAI_BASE}; OpenRouter requires an openrouter mapping")
        if model.manual_mode or model.provider not in (None, "openai"):
            raise ValueError("OpenAI profiles require OpenAI API mode")
        output_budget(model.max_tokens)
        if isinstance(model.timeout, bool) or not isinstance(model.timeout, (int, float)) or not math.isfinite(model.timeout) or model.timeout <= 0:
            raise ValueError("Request timeout must be positive and finite")
        if type(model.retries) is not int or model.retries < 0:
            raise ValueError("Retries must be a nonnegative integer")
        if isinstance(model.retry_delay, bool) or not isinstance(model.retry_delay, (int, float)) or not math.isfinite(model.retry_delay) or model.retry_delay < 0:
            raise ValueError("Retry delay must be nonnegative and finite")
        if model.reasoning_effort is not None and (not isinstance(model.reasoning_effort, str) or not model.reasoning_effort.strip()):
            raise ValueError("reasoning_effort must be a nonempty string or null")
    for model in config.llm.models + config.llm.evaluator_models:
        if not isinstance(model.name, str) or not model.name.strip():
            raise ValueError("Configure a nonempty native OpenAI model ID")
    if session_id is not None and (not isinstance(session_id, str) or not session_id.strip()):
        raise ValueError("session_id must be a nonempty opaque string")
    identity = session_id if session_id is not None else f"evolve-{uuid.uuid4().hex}"
    for group in ("models", "evaluator_models"):
        specs = raw.get(group) or raw.get("models", [])
        for index, model in enumerate(getattr(config.llm, group)):
            spec = specs[index] if index < len(specs) else {}
            omitted = tuple(key for key in ("temperature", "top_p")
                            if (key in spec and spec[key] is None)
                            or (key not in spec and key in sampling and sampling[key] is None))
            for key in omitted:
                setattr(model, key, None)
            model.init_client = partial(
                DirectOpenAILLM,
                usage_directory=str(usage_directory) if usage_directory is not None else None,
                session_id=identity, omitted_parameters=omitted,
            )
    config.llm.update_model_params({"system_message": config.prompt.system_message})
    return config


def describe_llm_config(config):
    """Content-free route metadata for manifests, including offline client stand-ins."""
    if config.llm.provider == "pi_codex":
        return {
            "llm_api_kind": "pi_codex", "llm_api_base": config.llm.api_base,
            "llm_provider": {"service": "openai-codex", "transport": "pi-ai", "authentication": "oauth"},
            "llm_reasoning": {model.name: model.reasoning_effort for model in config.llm.models},
            "llm_output_limit": "provider-controlled; model catalog limit recorded per request",
            "llm_non_zdr_acknowledged": None,
            "llm_data_retention": "Not asserted; governed by ChatGPT subscription/account settings",
        }
    if config.llm.api_base.rstrip("/") == OPENAI_BASE:
        return {
            "llm_api_kind": "openai", "llm_api_base": OPENAI_BASE,
            "llm_provider": {"service": "openai"},
            "llm_reasoning": {model.name: model.reasoning_effort for model in config.llm.models},
            "llm_non_zdr_acknowledged": None,
            "llm_data_retention": "Not asserted; governed by OpenAI account/project settings",
        }
    factory = config.llm.models[0].init_client
    routing = factory.keywords["request_body"]
    return {
        "llm_api_kind": "openrouter", "llm_api_base": config.llm.api_base,
        "llm_provider": routing["provider"], "llm_reasoning": routing["reasoning"],
        "llm_non_zdr_acknowledged": factory.keywords["allow_non_zdr"],
    }
