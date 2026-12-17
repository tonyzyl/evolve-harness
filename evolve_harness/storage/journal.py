"""Generation journals and per-proposal log hygiene for sequential controllers."""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from functools import partial
import logging
from pathlib import Path
import uuid

from openevolve.llm.base import LLMInterface

from evolve_harness.llm.openrouter import ModelOutputError
from .records import private_text, record_failure, save_json, timestamp


class RecordedLLM(LLMInterface):
    """Journal generation before patch parsing, without changing requests/retries.

    These are generation artifacts, not an API-attempt or billing ledger. The
    configured backend retains exclusive control of routing and retry behavior.
    """
    def __init__(self, config, *, factory, directory):
        self.backend = factory(config)
        self.model = self.backend.model
        self.directory = Path(directory)

    @property
    def last_usage(self):
        return getattr(self.backend, "last_usage", None)

    async def _record(self, method, request, *args, **kwargs):
        directory = self.directory / uuid.uuid4().hex
        # Only prompt text is recorded, never config/client objects or headers.
        save_json(directory / "request.json", request)
        status = {"state": "started", "model": self.model, "started_at": timestamp(),
                  "recorded_request_bytes": (directory / 'request.json').stat().st_size}
        save_json(directory / "status.json", status)
        try:
            response = await getattr(self.backend, method)(*args, **kwargs)
        except asyncio.CancelledError:
            # A cancelled in-flight request is not a provider rejection or a malformed reply.
            save_json(directory / 'status.json', {**status, 'state': 'cancelled', 'finished_at': timestamp(),
                                                  'exception_type': 'CancelledError', 'model_output_fault': False})
            raise
        except BaseException as error:
            record_failure(directory, error)
            # The runner stops the campaign on any failure other than an unusable reply.
            save_json(directory / "status.json", {
                **status, "state": "error", "finished_at": timestamp(),
                "exception_type": type(error).__name__,
                "model_output_fault": isinstance(error, ModelOutputError),
            })
            raise
        if isinstance(response, str):
            (directory / "response.txt").write_text(private_text(response))
        elif isinstance(response, dict):
            save_json(directory / "response.json", _redact(response))
        save_json(directory / "status.json", {
            **status, "state": "complete", "finished_at": timestamp(),
            "response_type": type(response).__name__, "usage": self.last_usage,
        })
        return response

    async def generate(self, prompt, **kwargs):
        return await self._record("generate", {"prompt": private_text(prompt)}, prompt, **kwargs)

    async def generate_with_context(self, system_message, messages, **kwargs):
        # Redact a copy; never alter the messages sent to the LM or JSON keys.
        request = {
            "system": private_text(system_message),
            "messages": _redact(messages),
            **({"tools": kwargs["tools"]} if "tools" in kwargs else {}),
        }
        # A rejected text reply may itself spell a registered credential. Do not send it back
        # to the model in a correction. Preserve the original parent prompt, code and inputs.
        if 'tools' not in kwargs and len(messages) > 1:
            messages = [safe if m.get('role') == 'assistant' else m for m, safe in zip(messages, request['messages'])]
        return await self._record("generate_with_context", request, system_message, messages, **kwargs)


def _redact(value):
    if isinstance(value, dict):
        return {k: _redact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v) for v in value]
    return private_text(value) if isinstance(value, str) else value


def record_generations(config, directory):
    """Use the supported picklable client hook; do not patch backend code."""
    for model in config.llm.models:
        if model.init_client is None:
            raise ValueError("Generation recording requires the configured custom client")
        model.init_client = partial(RecordedLLM, factory=model.init_client, directory=str(directory))
    return config


@contextmanager
def controller_logs():
    """Close per-proposal root handlers so sequential controllers do not duplicate logs."""
    root = logging.getLogger()
    previous = set(root.handlers)
    try:
        yield
    finally:
        for handler in list(root.handlers):
            if handler not in previous:
                root.removeHandler(handler)
                handler.close()
