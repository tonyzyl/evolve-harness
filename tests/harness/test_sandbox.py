"""Bubblewrap isolation, OS limits, shared budgets and repeatability; offline."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import pytest

from evolve_harness.evaluation.budget import Cancellation, PassBudget
from evolve_harness.problem import InvalidCandidate
from evolve_harness.evaluation.sandbox import SandboxLimits, map_records, run_isolated

LIMITS = SandboxLimits(cpu_seconds=20, wall_seconds=40, address_bytes=2 * 1024**3)
SPIN = "def run(payload):\n    while True: pass\n"


@pytest.fixture
def worker(tmp_path):
    """A trusted worker that returns the candidate's run(payload) as JSON."""
    path = tmp_path / "worker.py"
    path.write_text('''import importlib.util, json
spec = importlib.util.spec_from_file_location("candidate", "/candidate.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
with open("/input.json") as handle:
    payload = json.load(handle)
with open("/output/result.json", "w") as handle:
    json.dump(module.run(payload), handle)
''')
    return path


def test_process_pools_work_in_bounded_shared_memory(worker):
    pool = """from concurrent.futures import ProcessPoolExecutor
import multiprocessing
def run(payload):
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("fork")) as pool:
        return list(pool.map(abs, payload))
"""
    assert run_isolated(worker, pool, [-1, -2, -3], limits=LIMITS) == [1, 2, 3]


def test_candidate_sees_limits_but_not_host_files_credentials_or_network(worker, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "private-sandbox-key")
    probe = f'''import os, resource, socket
def run(payload):
    try:
        open({str(Path(__file__).resolve())!r}).read(); host = "readable"
    except OSError:
        host = "hidden"
    try:
        socket.create_connection(("1.1.1.1", 53), timeout=2); network = "open"
    except OSError:
        network = "blocked"
    return {{"payload": payload, "cpu": resource.getrlimit(resource.RLIMIT_CPU)[0],
             "memory": resource.getrlimit(resource.RLIMIT_AS)[0], "host": host, "network": network,
             "key": os.environ.get("OPENROUTER_API_KEY"), "home": os.environ.get("HOME")}}
'''
    result = run_isolated(worker, probe, {"rows": [1, 2]}, limits=LIMITS)
    assert result == {"payload": {"rows": [1, 2]}, "cpu": 20, "memory": 2 * 1024**3, "host": "hidden",
                      "network": "blocked", "key": None, "home": "/tmp"}
    with pytest.raises(InvalidCandidate, match="exceeds 10 bytes"):
        run_isolated(worker, probe, {}, limits=LIMITS, max_source_bytes=10)
    with pytest.raises(InvalidCandidate) as raised:
        run_isolated(worker, "def run(payload):\n    raise RuntimeError('private-detail')\n", {}, limits=LIMITS)
    assert raised.value.stage == "isolated_execution" and "private-detail" not in str(raised.value)
    assert "private-detail" in raised.value.worker_output


def test_trusted_helper_files_mount_read_only(tmp_path):
    helper = tmp_path / "helper_limits.py"
    helper.write_text("MAX_ITEMS = 7\n")
    worker = tmp_path / "helper_worker.py"
    worker.write_text('''import json, sys
sys.path.insert(0, "/")
from helper_limits import MAX_ITEMS
try:
    open("/helper_limits.py", "a").write("MAX_ITEMS = 0")
    writable = True
except OSError:
    writable = False
with open("/output/result.json", "w") as handle:
    json.dump({"max_items": MAX_ITEMS, "writable": writable}, handle)
''')
    assert run_isolated(worker, "", {}, limits=LIMITS, files={"/helper_limits.py": helper}) == {
        "max_items": 7, "writable": False}
    assert helper.read_text() == "MAX_ITEMS = 7\n"
    for target in ("/worker.py", "/nested/helper.py", "relative.py"):
        with pytest.raises(ValueError, match="mount"):
            run_isolated(worker, "", {}, limits=LIMITS, files={target: helper})


def test_shared_cpu_and_wall_budgets_span_concurrent_chunks(worker, monkeypatch):
    # A process can vanish after /proc is opened: Linux reports either ENOENT
    # or ESRCH. Preserve already sampled CPU; unrelated I/O failures stay fatal.
    race = LIMITS.budget(Cancellation())
    for error in (FileNotFoundError(), ProcessLookupError(), PermissionError()):
        def vanished(*args, **kwargs):
            raise error
        with monkeypatch.context() as patch:
            patch.setattr(Path, "read_text", vanished)
            seen = {123456789: 1.25}
            if isinstance(error, PermissionError):
                with pytest.raises(PermissionError):
                    race._sample(123456789, seen)
            else:
                assert race._sample(123456789, seen) == 1.25 and seen == {123456789: 1.25}
    budget = PassBudget(Cancellation(), cpu_seconds=1.0, wall_seconds=5, result_bytes=LIMITS.result_bytes)
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run_isolated, worker, SPIN, {}, limits=LIMITS, _budget=budget) for _ in range(2)]
        for future in futures:
            with pytest.raises(InvalidCandidate) as raised:
                future.result()
            assert raised.value.stage == "cpu_budget"
    assert 1 <= budget.spent < 2  # one shared allowance, not one per chunk
    assert not budget.active and time.monotonic() - started < 5
    wall = PassBudget(Cancellation(), cpu_seconds=20, wall_seconds=.05, result_bytes=LIMITS.result_bytes)
    with pytest.raises(InvalidCandidate) as raised:
        run_isolated(worker, SPIN, {}, limits=LIMITS, _budget=wall)
    assert raised.value.stage == "timeout" and not wall.active


@pytest.mark.parametrize("timed_out", [False, True])
def test_failed_sandbox_retains_only_bounded_private_output(worker, monkeypatch, timed_out):
    def run(command, *, stdout, **kwargs):
        stdout.write(b"x" * (LIMITS.log_bytes + 100) + b"failure-detail")
        stdout.flush()
        if timed_out:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return SimpleNamespace(returncode=1)
    monkeypatch.setattr("evolve_harness.evaluation.sandbox.subprocess.run", run)
    with pytest.raises(InvalidCandidate) as raised:
        run_isolated(worker, "def run(payload):\n    return 1\n", {}, limits=LIMITS)
    error = raised.value
    assert error.stage == ("timeout" if timed_out else "isolated_execution")
    assert error.details["worker_log_truncated"]
    assert len(error.worker_output.encode()) <= LIMITS.log_bytes
    assert error.worker_output.endswith("failure-detail") and "failure-detail" not in str(error)


def test_trusted_parse_failure_keeps_bounded_private_log_and_original_type(worker, monkeypatch):
    secret = "offline-parser-secret"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    def run(command, *, stdout, **kwargs):
        stdout.write(b"invalid-utf8:\xff" * 300 + f" private-tail {secret}".encode())
        stdout.flush()
        Path(command[command.index("/output/result.json") - 1]).write_text('{"error":"service unavailable"}')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr("evolve_harness.evaluation.sandbox.subprocess.run", run)
    class ServiceUnavailable(RuntimeError):
        pass
    error = ServiceUnavailable("trusted evaluator failed")
    error.details = {"private_context": "preserved"}
    def parse(data):
        error.partial_result = data
        raise error
    limits = SandboxLimits(log_bytes=128)
    with pytest.raises(ServiceUnavailable) as raised:
        run_isolated(worker, "", {}, limits=limits, parse=parse)
    assert raised.value is error and error.partial_result == {"error": "service unavailable"}
    assert error.details == {"private_context": "preserved", "worker_log_truncated": True}
    assert "private-tail" in error.worker_output and secret not in error.worker_output
    assert len(error.worker_output.encode()) <= 128 and "private-tail" not in str(error)
    # Valid JSON without a rejecting application parser keeps the original result API.
    assert run_isolated(worker, "", {}, limits=limits) == {"error": "service unavailable"}


@pytest.fixture
def matrix_worker(tmp_path):
    path = tmp_path / "matrix_worker.py"
    path.write_text('''import importlib.util, json
spec = importlib.util.spec_from_file_location("candidate", "/candidate.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
with open("/input.json") as handle:
    rows = json.load(handle)
names, X = module.run(rows)
with open("/output/result.json", "w") as handle:
    json.dump({"names": names, "X": X}, handle)
''')
    return path


def validate(names, X, rows):
    if not isinstance(names, list) or X.shape != (rows, len(names)) or not np.isfinite(X).all():
        raise ValueError("Invalid matrix")


@pytest.mark.parametrize("workers", [1, 3])
def test_map_records_accepts_only_deterministic_row_wise_programs(matrix_worker, workers):
    rows = [{"x": float(i)} for i in range(40)]
    run = lambda code: map_records(matrix_worker, code, rows, validate=validate, workers=workers,
                                   chunk_rows=8, limits=LIMITS)
    names, X = run('def run(rows):\n    return ["x", "x2"], [[r["x"], r["x"] ** 2] for r in rows]\n')
    assert names == ["x", "x2"] and X.shape == (40, 2)
    np.testing.assert_array_equal(X[:, 0], np.arange(40))
    for code, stage in [
        ('import random\ndef run(rows):\n    return ["r"], [[random.random()] for r in rows]\n', "repeatability"),
        ('def run(rows):\n    return ["i"], [[i] for i, r in enumerate(rows)]\n', "repeatability"),  # batch position
        ('def run(rows):\n    return ["x"], [[r["x"], 1.0] for r in rows]\n', "output_validation"),
    ]:
        with pytest.raises(InvalidCandidate) as raised:
            run(code)
        assert raised.value.stage == stage
