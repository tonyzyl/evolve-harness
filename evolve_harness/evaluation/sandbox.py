"""Linux bubblewrap boundary for untrusted candidate Python; fail closed if unavailable.

Only the Python runtime, installed packages, the candidate, a trusted problem
worker and its JSON input are mounted. No home, project, labels, credentials or
network is accessible. This is OS isolation, not an AST allowlist or a promise
against kernel exploits. The worker sees the whole payload: sanitize it first.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile

import numpy as np

from evolve_harness.problem import InvalidCandidate
from evolve_harness.storage.records import private_text
from .budget import BudgetExceeded, Cancellation, PassBudget

BOOTSTRAP = Path(__file__).with_name("bootstrap.py").resolve()
RESERVED = {"/usr", "/lib", "/lib64", "/proc", "/dev", "/tmp", "/python", "/packages", "/bootstrap.py",
            "/worker.py", "/limits.json", "/candidate.py", "/input.json", "/output"}


@dataclass(frozen=True)
class SandboxLimits:
    cpu_seconds: int = 300
    wall_seconds: int = 600
    address_bytes: int = 8 * 1024**3
    result_bytes: int = 64 * 1024**2
    log_bytes: int = 64 * 1024  # private retained stdout/stderr tail per failed run
    tmp_bytes: int = 128 * 1024**2
    shm_bytes: int = 64 * 1024**2  # writable /dev/shm, for multiprocessing locks and queues
    open_files: int = 128
    processes: int = 32
    terminate_on_return: bool = False  # Exit the PID namespace even if candidate threads remain.

    def budget(self, cancellation):
        return PassBudget(cancellation, cpu_seconds=self.cpu_seconds, wall_seconds=self.wall_seconds,
                          result_bytes=self.result_bytes)


def run_isolated(worker, code, payload, *, limits=SandboxLimits(), max_source_bytes=None, parse=None, files=None,
                 _budget=None):
    """Run a trusted worker on JSON input with the candidate mounted read-only.

    Returns the worker's JSON result, or ``parse(result)`` when given; parse
    raises ValueError/TypeError/KeyError for an invalid candidate result. Other
    parser exceptions propagate unchanged, with a bounded private worker log.
    ``files`` maps top-level sandbox paths such as "/limits_module.py" to trusted
    host files mounted read-only (the worker adds "/" to sys.path to import one).
    """
    if not shutil.which("bwrap"):
        raise RuntimeError("bubblewrap is required; untrusted code will not run without isolation")
    if not isinstance(code, str) or (max_source_bytes is not None and len(code.encode()) > max_source_bytes):
        raise InvalidCandidate(f"Candidate source exceeds {max_source_bytes} bytes", stage="input_validation")
    mounts = []
    for target, source in (files or {}).items():
        if not re.fullmatch(r"/[A-Za-z0-9_.-]+", target) or target in RESERVED:
            raise ValueError(f"Invalid or reserved sandbox mount: {target}")
        mounts += ["--ro-bind", str(Path(source).resolve()), target]
    runtime = Path(sys.base_prefix).resolve()
    packages = Path(sysconfig.get_path("purelib")).resolve()
    python = f"/python/bin/python{sys.version_info.major}.{sys.version_info.minor}"
    with tempfile.TemporaryDirectory(prefix="evolve-harness-") as directory:
        root = Path(directory)
        (root / "candidate.py").write_text(code)
        (root / "input.json").write_text(json.dumps(payload, allow_nan=False))
        (root / "limits.json").write_text(json.dumps(asdict(limits)))
        (root / "output").mkdir()
        for name in ("result.json", "usage.json"):
            (root / "output" / name).touch()
        command = ["bwrap", "--unshare-all", "--unshare-user", "--disable-userns", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
                   "--clearenv", "--setenv", "OPENBLAS_NUM_THREADS", "1",
                   "--setenv", "OMP_NUM_THREADS", "1", "--setenv", "HOME", "/tmp",
                   "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
                   "--symlink", "usr/lib64", "/lib64", "--proc", "/proc", "--dev", "/dev",
                   "--remount-ro", "/dev", "--size", str(limits.shm_bytes), "--tmpfs", "/dev/shm",
                   "--size", str(limits.tmp_bytes), "--tmpfs", "/tmp",
                   "--ro-bind", str(runtime), "/python",
                   "--ro-bind", str(packages), "/packages",
                   "--ro-bind", str(BOOTSTRAP), "/bootstrap.py",
                   "--ro-bind", str(Path(worker).resolve()), "/worker.py", *mounts,
                   "--ro-bind", str(root / "limits.json"), "/limits.json",
                   "--ro-bind", str(root / "candidate.py"), "/candidate.py",
                   "--ro-bind", str(root / "input.json"), "/input.json",
                   "--dir", "/output",
                   "--bind", str(root / "output/result.json"), "/output/result.json",
                   "--bind", str(root / "output/usage.json"), "/output/usage.json",
                   "--remount-ro", "/", "--chdir", "/tmp",
                   "--", python, "-I", "/bootstrap.py"]
        log_path = root / "log"

        def attach_log(error):
            # Read only a bounded tail before TemporaryDirectory removes it.
            # This candidate-controlled text is PRIVATE, never LM feedback.
            with log_path.open("rb") as handle:
                handle.seek(0, 2)
                size = handle.tell()
                handle.seek(max(0, size - limits.log_bytes))
                output = private_text(handle.read(limits.log_bytes).decode("utf-8", errors="replace"))
            # UTF-8 replacement characters and redaction can expand the tail.
            encoded = output.encode("utf-8")
            error.worker_output = (encoded[-limits.log_bytes:].decode("utf-8", errors="ignore")
                                   if limits.log_bytes else "")
            error.details = {**(getattr(error, "details", None) or {}),
                             "worker_log_truncated": size > limits.log_bytes or len(encoded) > limits.log_bytes}
            return error

        def failure(reason, stage, **details):
            return attach_log(InvalidCandidate(reason, stage=stage, details=details))

        # The bootstrap caps file sizes; never collect unlimited stdout.
        with log_path.open("wb") as log:
            try:
                if _budget is None:
                    result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                            timeout=limits.wall_seconds, check=False)
                else:
                    result = _budget.run(command, stdout=log)
            except subprocess.TimeoutExpired:
                raise failure("Isolated execution timed out", "timeout", timeout_seconds=limits.wall_seconds) from None
            except BudgetExceeded as error:
                raise failure(str(error), error.stage, **error.details) from None
        if result.returncode:
            raise failure("Isolated execution failed or exceeded a resource limit", "isolated_execution",
                          returncode=result.returncode)
        output = root / "output/result.json"
        if not output.is_file() or output.is_symlink() or output.stat().st_size > limits.result_bytes:
            raise failure("Missing or oversized isolated result", "output_validation")
        try:
            if _budget is not None:
                _budget.charge_output(output.stat().st_size)
            data = json.loads(output.read_text())
            if parse is not None:
                data = parse(data)
            if _budget is not None:
                cpu_seconds = float(json.loads((root / "output/usage.json").read_text())["cpu_seconds"])
                if not np.isfinite(cpu_seconds) or cpu_seconds < 0:
                    raise ValueError("Invalid CPU report")
                _budget.charge_cpu(cpu_seconds, result.accounted_cpu)
        except (ValueError, TypeError, KeyError):
            raise failure("Invalid isolated result", "output_validation") from None
        except BudgetExceeded as error:
            raise failure(str(error), error.stage, **error.details) from None
        except Exception as error:
            # A trusted parser may reject an exit-0 JSON result as infrastructure,
            # not candidate invalidity. Preserve its type, details and partial result.
            attach_log(error)
            raise
        return data


def map_records(worker, code, records, *, validate, workers=8, chunk_rows=64, limits=SandboxLimits(),
                max_source_bytes=None, files=None, _statistics=None):
    """Map records to a fixed-schema numeric matrix in two complete isolated passes.

    For each chunk the worker writes {"names": [...], "X": [[...], ...]}; the
    problem's validate(names, X, rows) raises ValueError for invalid output.
    The second pass shuffles rows with different chunk boundaries, rejecting
    nondeterministic or row-order/batch-dependent candidates. All chunks of a
    pass share one CPU/wall budget; workers=1 runs each pass as one batch.
    """
    if not isinstance(workers, int) or not 1 <= workers <= 16:
        raise ValueError("Isolated workers must be between 1 and 16")
    if not isinstance(chunk_rows, int) or chunk_rows < 2:
        raise ValueError("chunk_rows must be an integer of at least 2")
    if not records:
        raise InvalidCandidate("Empty batch", stage="input_validation")
    order = np.random.default_rng(719).permutation(len(records))
    shuffled = [records[i] for i in order]
    cancellation = Cancellation()
    budgets = [limits.budget(cancellation), limits.budget(cancellation)]

    def run(batch, budget):
        def parse(data):
            names, X = data["names"], np.asarray(data["X"], dtype=float)
            validate(names, X, len(batch))
            return names, X
        return run_isolated(worker, code, batch, limits=limits, max_source_bytes=max_source_bytes,
                            parse=parse, files=files, _budget=budget)

    if workers == 1:
        names, X = run(records, budgets[0])
        check_names, reordered = run(shuffled, budgets[1])
    else:
        batches = (records, shuffled)
        widths = (chunk_rows, chunk_rows - 1)
        starts = [list(range(0, len(records), width)) for width in widths]
        parts = [{}, {}]

        def job(pass_index, start):
            try:
                return run(batches[pass_index][start:start + widths[pass_index]], budgets[pass_index])
            except BaseException as error:
                cancellation.cancel(error)
                raise

        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            # Interleave passes, with many moderate chunks for load balancing.
            futures = {}
            for index in range(max(map(len, starts))):
                for pass_index in range(2):
                    if index < len(starts[pass_index]):
                        start = starts[pass_index][index]
                        futures[pool.submit(job, pass_index, start)] = (pass_index, start)
            for future in as_completed(futures):
                pass_index, start = futures[future]
                parts[pass_index][start] = future.result()
        except BaseException as error:
            cancellation.cancel(error)
            raise cancellation.error
        finally:
            cancellation.cancel()
            pool.shutdown(wait=True, cancel_futures=True)

        assembled = []
        for chunks in parts:
            rows = [chunks[start] for start in sorted(chunks)]
            names = rows[0][0]
            if any(chunk_names != names for chunk_names, _ in rows):
                raise InvalidCandidate("Output schema changed across isolated chunks", stage="output_validation")
            X = np.concatenate([values for _, values in rows])
            try:
                validate(names, X, len(records))
            except ValueError:
                raise InvalidCandidate("Invalid assembled matrix result", stage="output_validation") from None
            assembled.append((names, X))
        (names, X), (check_names, reordered) = assembled
    if names != check_names or not np.allclose(X[order], reordered, rtol=1e-7, atol=1e-8):
        raise InvalidCandidate("Nondeterministic or row-order-dependent outputs", stage="repeatability")
    if _statistics is not None:
        _statistics["passes"] = [{"accounted_cpu_seconds": budget.spent,
                                  "result_bytes": budget.output_bytes} for budget in budgets]
    return names, X
