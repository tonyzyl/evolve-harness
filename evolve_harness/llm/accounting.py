"""Content-free, durable accounting for individual provider HTTP attempts.

SDK retries are disabled by the adapter; each backend retry makes a new record.
Only provider-reported costs are summed. No prompts, completions, credentials,
full response bodies, or token-price estimates belong in this ledger.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import time
import uuid

USAGE_DIRECTORY = "api_usage"
SUMMARY_FILENAME = "api_cost_summary.json"


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x") as handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) and value >= 0 else None


def _tokens(value):
    return value if type(value) is int and value >= 0 else None


def _identifier(value):
    return value if isinstance(value, str) and len(value) <= 256 else None


def prompt_cache_usage(usage):
    """Keep normalized provider counters; absent/invalid is unknown, not zero."""
    details = usage.get("prompt_tokens_details") if isinstance(usage, dict) else getattr(usage, "prompt_tokens_details", None)
    return {key: _tokens(details.get(key) if isinstance(details, dict) else getattr(details, key, None))
            for key in ("cached_tokens", "cache_write_tokens")}


class APIAttempt:
    """Record before sending; a killed worker leaves an explicitly pending call."""
    def __init__(self, directory, *, model, session_id, provider_host="openrouter.ai", request_parameters=None):
        self.path = Path(directory) / f"{uuid.uuid4().hex}.json" if directory is not None else None
        self.record = {
            "call_id": self.path.stem if self.path else None,
            "status": "pending", "provider_host": provider_host, "model": model,
            "session_id": session_id, "started_at": _now(), "generation_id": None, "request_id": None,
            "response_model": None, "response_provider": None, "http_status": None,
            "sdk_retries": 0, "usage": {}, "cost_usd": None,
            "request_parameters": dict(request_parameters or {}),
        }

    def __enter__(self):
        self.started = time.monotonic()
        if self.path is not None:
            _write_json(self.path, self.record)  # Fail before sending if logging fails.
        return self

    def response(self, response, *, normalized_usage=None):
        # Pydantic's OpenAI-compatible response retains OpenRouter's extra fields.
        payload = {
            "id": getattr(response, "id", None), "model": getattr(response, "model", None),
            "provider": getattr(response, "provider", None),
        }
        usage = getattr(response, "usage", None)
        if normalized_usage is not None:
            payload["usage"] = normalized_usage
        elif usage is not None:
            payload["usage"] = {key: getattr(usage, key, None) for key in
                                ("prompt_tokens", "completion_tokens", "total_tokens", "cost")}
            payload["usage"]["prompt_tokens_details"] = prompt_cache_usage(usage)
        self._capture(payload)
        self.record["request_id"] = _identifier(getattr(response, "_request_id", None))
        self.record["system_fingerprint"] = _identifier(getattr(response, "system_fingerprint", None))
        self.record["status"] = "response"

    def _capture(self, payload):
        if not isinstance(payload, dict):
            return
        self.record["generation_id"] = self.record["generation_id"] or _identifier(payload.get("id"))
        self.record["response_model"] = _identifier(payload.get("model"))
        self.record["response_provider"] = _identifier(payload.get("provider"))
        usage = payload.get("usage")
        if isinstance(usage, dict):
            self.record["usage"] = {key: _tokens(usage.get(key)) for key in
                                    ("prompt_tokens", "completion_tokens", "total_tokens")}
            self.record["usage"]["prompt_tokens_details"] = prompt_cache_usage(usage)
            self.record["cost_usd"] = _number(usage.get("cost"))

    def __exit__(self, error_type, error, tb):
        if error is not None:
            # No error message/body is retained; these can echo prompts/keys.
            name = type(error).__name__
            status = "cancelled" if isinstance(error, asyncio.CancelledError) else "error"
            if isinstance(error, TimeoutError) or name == "APITimeoutError":
                status = "timeout"
            self.record.update(status=status, error_type=name)
            response = getattr(error, "response", None)
            if response is not None:
                self.record["http_status"] = response.status_code
                self.record["generation_id"] = _identifier(response.headers.get("x-generation-id"))
                self.record["request_id"] = _identifier(response.headers.get("x-request-id"))
                try:
                    self._capture(response.json())
                except ValueError:
                    pass
        self.record.update(finished_at=_now(), elapsed_s=time.monotonic() - self.started)
        if self.path is not None:
            _write_json(self.path, self.record)
        return False


def summarize_usage(directory):
    directory = Path(directory)
    records = [json.loads(path.read_text()) for path in sorted(directory.glob("*.json"))]
    generations = {}
    for record in records:
        identity = record.get("generation_id") or record["call_id"]
        generations.setdefault((record["provider_host"], identity), []).append(record)
    costs, missing, conflicts = [], 0, 0
    for group in generations.values():
        known = {_number(row.get("cost_usd")) for row in group} - {None}
        if len(known) == 1:
            costs.append(known.pop())
        else:
            missing += 1
            conflicts += len(known) > 1
    statuses = {name: sum(row["status"] == name for row in records)
                for name in ("pending", "response", "error", "timeout", "cancelled")}
    complete = bool(records) and not (missing or statuses["pending"] or statuses["cancelled"])
    subtotal = float(sum((Decimal(str(cost)) for cost in costs), Decimal(0)))
    cache = {}
    for key in ("cached_tokens", "cache_write_tokens"):
        reported, unknown, conflicting = 0, 0, 0
        for group in generations.values():
            values = {prompt_cache_usage(row.get("usage", {}))[key] for row in group} - {None}
            if len(values) == 1:
                reported += values.pop()
            else:
                unknown += 1
                conflicting += len(values) > 1
        cache[key] = {"reported_tokens": reported, "tokens": reported if records and not unknown else None,
                      "unknown_or_conflicting_units": unknown, "conflicting_units": conflicting}
    return {
        "generated_at": _now(), "scope": "recorded_api_attempts_only", "cost_source": "provider_reported_usage_cost",
        "currency": "USD", "api_attempts": len(records), "statuses": statuses,
        "accounting_units": len(generations), "duplicate_generation_records": len(records) - len(generations),
        "units_with_unknown_or_conflicting_cost": missing, "conflicting_cost_units": conflicts,
        "cost_status": "unavailable" if not directory.is_dir() else "not_started" if not records else "complete" if complete else "partial",
        "reported_cost_usd": subtotal, "cost_usd": subtotal if complete else None,
        "prompt_cache": cache,
        "notes": "Missing/timeout/cancelled/pending charges remain unknown, not zero. No local compute costs or price estimates.",
    }


def write_usage_summary(run_directory):
    root = Path(run_directory)
    summary = summarize_usage(root / USAGE_DIRECTORY)
    _write_json(root / SUMMARY_FILENAME, summary)
    # Keep the frozen search manifest immutable.
    return summary
