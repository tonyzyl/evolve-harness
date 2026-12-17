"""Record publication contracts: no network, model, or simulator."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading

import pytest

from evolve_harness.storage.records import save_json


def test_concurrent_same_destination_writes_publish_complete_records(tmp_path, monkeypatch):
    path = tmp_path / "evidence" / "result.json"
    initial = {"writer": "initial"}
    save_json(path, initial)
    payloads = [{"writer": index, "values": [index] * 1000} for index in range(4)]
    ready = threading.Barrier(len(payloads))
    replace = Path.replace

    def synchronized_replace(temporary, destination):
        if destination == path:
            # Every writer has finished its temporary file before any publication.
            # A shared result.json.tmp deterministically fails this schedule.
            ready.wait(timeout=10)
            assert json.loads(path.read_text()) in [initial, *payloads]
        return replace(temporary, destination)

    monkeypatch.setattr(Path, "replace", synchronized_replace)
    with ThreadPoolExecutor(max_workers=len(payloads)) as pool:
        list(pool.map(lambda payload: save_json(path, payload), payloads))
    assert json.loads(path.read_text()) in payloads
    assert set(path.parent.iterdir()) == {path}


def test_failed_record_write_preserves_destination_and_cleans_temporary(tmp_path, monkeypatch):
    path = tmp_path / "result.json"
    save_json(path, {"valid": True})
    with pytest.raises(ValueError):
        save_json(path, {"invalid": float("nan")})
    assert json.loads(path.read_text()) == {"valid": True}
    assert set(tmp_path.iterdir()) == {path}

    def fail_replace(*args):
        raise OSError("publication failed")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="publication failed"):
        save_json(path, {"replacement": True})
    assert json.loads(path.read_text()) == {"valid": True}
    assert set(tmp_path.iterdir()) == {path}


def test_evaluation_attempts_are_unique_private_and_preserve_failure_types(tmp_path, monkeypatch):
    from evolve_harness.storage.attempts import record_call
    from evolve_harness.problem import InvalidCandidate
    from evolve_harness.storage.records import digest

    secret = "offline-openai-secret"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    code = f"def solve(x): return x\n# {secret}\n"
    context = {"seeds": [42], "league_snapshot_id": "frozen-opponents"}

    def attempt(index):
        return record_call(tmp_path, phase="proposal", code=code, context=context, call=lambda: {"value": index})

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(attempt, range(2)))
    assert len({attempt_id for _, attempt_id in outcomes}) == 2
    for expected, attempt_id in outcomes:
        directory = tmp_path / attempt_id
        request = json.loads((directory / "request.json").read_text())
        assert request["code_sha256"] == digest(code) and request["context"] == context
        assert request["source_redacted"] is True
        assert json.loads((directory / "outcome.json").read_text())["result"] == expected
    for error, status in ((InvalidCandidate("invalid return"), "invalid_candidate"),
                          (RuntimeError(f"provider failure {secret}"), "infrastructure_error")):
        def fail():
            raise error
        with pytest.raises(type(error)):
            record_call(tmp_path, phase="refresh", code=code, context=context, call=fail)
        saved = json.loads((tmp_path / error.evaluation_attempt / "outcome.json").read_text())
        assert saved["status"] == status
    assert len(list(tmp_path.iterdir())) == 4
    assert all(secret not in path.read_text() for path in tmp_path.rglob("*") if path.is_file())
