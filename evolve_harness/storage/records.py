"""Private local records, independent of OpenEvolve admission and prompt feedback."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import traceback

# Environment credentials redacted from every locally retained text record.
SECRET_ENVIRONMENT = frozenset({"OPENROUTER_API_KEY", "OR_KEY", "OPENAI_API_KEY", "OPENAI_PERSONAL_KEY"})


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save_json(path, data):
    """Publish a complete JSON record atomically; concurrent writes are last-replace-wins."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, allow_nan=False)
            handle.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def private_text(text):
    """Redact environment credentials even in locally retained exception output."""
    # A shorter credential must not partially mask a longer one before it is matched.
    values = {os.environ.get(name, "").strip() for name in SECRET_ENVIRONMENT}
    for value in sorted(values - {""}, key=len, reverse=True):
        text = text.replace(value, "[REDACTED]")
    return text


def redact_json(value):
    """Redact a public JSON payload, including user-defined object keys, without editing serialized syntax."""
    if isinstance(value, dict):
        return {private_text(k): redact_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_json(v) for v in value]
    return private_text(value) if isinstance(value, str) else value


def record_failure(directory, error):
    """Never attach this record or candidate-controlled output to LM artifacts."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    details = {
        "exception_type": type(error).__name__,
        "reason": private_text(str(error)),
        "stage": getattr(error, "stage", None),
        "details": json.loads(private_text(json.dumps(getattr(error, "details", {})))),
        "recorded_at": timestamp(),
    }
    save_json(directory / "failure.json", details)
    (directory / "traceback.txt").write_text(private_text("".join(traceback.format_exception(error))))
    worker_output = getattr(error, "worker_output", None)
    if worker_output is not None:
        (directory / "worker.log").write_text(private_text(worker_output))
    return details
