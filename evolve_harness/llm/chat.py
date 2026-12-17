"""Shared, cancellable Chat Completions transport with environment-only credentials."""
from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import replace
import logging
import os
from urllib.parse import urlsplit

import openai
from openevolve.llm.base import ModelOutputError
from openevolve.llm.openai import OpenAILLM

from evolve_harness.llm.accounting import APIAttempt, prompt_cache_usage


class ContextWindowExceeded(RuntimeError):
    """Provider-declared request/context fault, not a repairable model reply."""


def environment_key(*names):
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    raise RuntimeError(f"Set {' or '.join(names)} in the environment")


def output_budget(*limits):
    """None means no caller/profile ceiling, not zero or the backbone default."""
    values = [value for value in limits if value is not None]
    if any(type(value) is not int or value < 1 for value in values):
        raise ValueError("Output-token budget must be a positive integer or null")
    return min(values, default=None)


class ChatCompletionLLM(OpenAILLM):
    """Reuse upstream generation/retries, but own the safe async API boundary."""

    supports_workspace_tools = True

    def __init__(self, model_cfg, *, api_base, provider_name, get_api_key, usage_directory, session_id):
        if (model_cfg.api_base or "").rstrip("/") != api_base:
            raise ValueError(f"{provider_name} credentials may only be sent to the official API endpoint")
        if model_cfg.api_key is not None:
            raise ValueError(f"{provider_name} credentials must come from the environment, not config")
        if model_cfg.manual_mode:
            raise ValueError("Use API mode, not manual_mode")
        self.provider_name = provider_name
        self.provider_host = urlsplit(api_base).hostname
        self.usage_directory = usage_directory
        self.session_id = session_id
        # SDK DEBUG messages include request bodies. Upstream's API logging is
        # bypassed entirely by _call_api below.
        logging.getLogger("openai").setLevel(logging.WARNING)
        super().__init__(replace(model_cfg, api_base=api_base, api_key=get_api_key()), create_client=False)

    async def prepare_request(self, params):
        """Return (native parameters, optional extra body, content-free usage metadata)."""
        raise NotImplementedError

    @asynccontextmanager
    async def _attempt(self, recorded_params):
        try:
            with APIAttempt(self.usage_directory, model=str(self.model), session_id=self.session_id,
                            provider_host=self.provider_host, request_parameters=recorded_params) as attempt:
                async with openai.AsyncOpenAI(
                    api_key=self.api_key, base_url=self.api_base, timeout=self.timeout, max_retries=0,
                ) as client:
                    yield client, attempt
        except openai.APIError as error:
            status = getattr(error, "status_code", None)
            if getattr(error, 'code', None) in ('context_length_exceeded', 'context_window_exceeded'):
                raise ContextWindowExceeded(f"{self.provider_name} rejected the request: context window exceeded "
                                            f"(status={status}); prompt history was not shortened") from None
            raise RuntimeError(
                f"{self.provider_name} request failed ({type(error).__name__}, status={status})"
            ) from None

    async def _call_api(self, params):
        self.last_usage = None
        params, body, metadata = await self.prepare_request(dict(params))
        recorded_params = {key: params[key] for key in ("max_tokens", "max_completion_tokens", "temperature", "top_p",
                                                       "seed", "reasoning_effort", "store") if key in params}
        async with self._attempt(recorded_params) as (client, attempt):
            response = await client.chat.completions.create(**params, extra_body=body, stream=False)
            attempt.response(response)  # Retain paid usage before rejecting content or truncation.
        if not getattr(response, "choices", None):
            raise ModelOutputError(f"{self.provider_name} returned no chat completion choices")
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise ModelOutputError(f"{self.provider_name} response was truncated at the token limit")
        content = choice.message.content
        usage = getattr(response, "usage", None)
        if usage is not None:
            self.last_usage = {key: getattr(usage, key, 0) or 0
                               for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
            self.last_usage.update(prompt_tokens_details=prompt_cache_usage(usage), model=str(self.model), **metadata)
        if "tools" in params:
            calls = getattr(choice.message, "tool_calls", None) or []
            if (choice.finish_reason != "tool_calls" or not calls or
                    any(call.type != "function" for call in calls)):
                raise ModelOutputError(f"{self.provider_name} ended the turn without a function call")
            return self._tool_message(choice.message, calls)
        if not isinstance(content, str) or not content.strip():
            raise ModelOutputError(f"{self.provider_name} returned no text content")
        return content

    def _tool_message(self, message, calls):
        return {"role": "assistant", "content": message.content, "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
            for c in calls]}
