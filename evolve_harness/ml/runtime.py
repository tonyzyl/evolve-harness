"""Trusted, single-node Torch fit/predict runtime. Optional dependencies: torch and safetensors.

The host owns the parameter vector, optimizer, case issuance, updates and prediction contract.
One long-lived isolated gradient calculator per data-parallel rank sees only a disposable copy
of the weights and the cases issued to it. Fresh prediction workers get no training files or targets.
No candidate Python, pickle, shared writable parameter storage, or guest-selected path on the host.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import select
import signal
import subprocess
import tempfile
import time

import numpy as np

from evolve_harness.workspace.shell import SAFE_ENV, isolation, runtime_mounts
from evolve_harness.workspace.tree import materialize


class RejectedFit(ValueError):
    """A confirmed candidate contract violation, not a scheduler, driver or dataset failure."""


@dataclass(frozen=True)
class FitLimits:
    parameters: int
    response_bytes: int
    operation_seconds: int = 300

    def __post_init__(self):
        if (
            any(type(x) is not int or x < 1 for x in vars(self).values())
            or self.response_bytes < 4 * self.parameters + 1024
        ):
            raise ValueError("Invalid parameter/IPC/time limits")


def cuda_minors(ranks):
    """Resolve visible CUDA ordinals to device minors; never assume CUDA_VISIBLE_DEVICES are host minors."""
    # Driver enumeration does not create a primary CUDA context in the trusted CPU optimizer.
    # This matters on clusters with exclusive-process GPUs.
    import ctypes as c
    import uuid

    driver = c.CDLL("libcuda.so.1")

    def checked(status):
        if status:
            raise RuntimeError(f"CUDA driver enumeration failed (status {status})")

    checked(driver.cuInit(0))
    count = c.c_int()
    checked(driver.cuDeviceGetCount(c.byref(count)))
    if count.value < ranks:
        raise RuntimeError(f"Need {ranks} visible GPUs for this allocation")
    # `minor_number` isn't a portable nvidia-smi --query-gpu field. Read driver-published
    # UUID/minor pairs; intersect with the CUDA-visible devices below, never with all /dev nodes.
    physical = {}
    for info in Path("/proc/driver/nvidia/gpus").glob("*/information"):
        fields = dict(
            (k.strip(), v.strip())
            for k, sep, v in (line.partition(":") for line in info.read_text().splitlines())
            if sep
        )
        if "GPU UUID" in fields and "Device Minor" in fields:
            physical[fields["GPU UUID"].removeprefix("GPU-").lower()] = int(fields["Device Minor"])
    ids = []
    for i in range(ranks):
        device, raw = c.c_int(), (c.c_ubyte * 16)()
        checked(driver.cuDeviceGet(c.byref(device), i))
        checked(driver.cuDeviceGetUuid_v2(c.byref(raw), device))
        ids.append(str(uuid.UUID(bytes=bytes(raw))))
    if len(set(ids)) != ranks or any(u not in physical for u in ids):
        raise RuntimeError(
            "Cannot bind allocated CUDA UUIDs to dedicated devices (MIG not supported)"
        )
    return [(physical[u], "GPU-" + u) for u in ids]


class Worker:
    """Bounded line control channel and numeric-only safetensors exchange. Not an RPC command shell."""

    def __init__(self, root, sources, state, venv, minor, limits):
        self.limits, self.proc = limits, None
        self.root = Path(root)
        self.root.mkdir()
        self.inbox = self.root / "in"
        self.inbox.mkdir()
        self.result = self.root / "returned.st"
        self.result.touch()
        with tempfile.TemporaryFile() as filt:
            gpu = []
            if minor is not None:
                number, uuid = minor
                gpu.extend(["--setenv", "CUDA_VISIBLE_DEVICES", uuid])
                for node in [f"/dev/nvidia{number}", "/dev/nvidiactl", "/dev/nvidia-uvm"]:
                    if not Path(node).is_char_device():
                        raise RuntimeError("Missing allocated CUDA device")
                    gpu += ["--dev-bind", node, node]
                gpu += ["--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache"]
            base, fds = isolation(self.root, filt, 128 * 1024**2, devices=gpu)
            cmd = [
                *base,
                *runtime_mounts(venv),
                "--ro-bind",
                str(sources),
                "/candidate",
                "--ro-bind",
                str(self.inbox),
                "/in",
                "--ro-bind",
                str(state),
                "/state",
                "--bind",
                str(self.result),
                "/return",
                "--ro-bind",
                str(Path(__file__).with_name("worker.py")),
                "/worker.py",
                "--symlink",
                "scratch",
                "/tmp",
                "--remount-ro",
                "/",
                "--chdir",
                "/scratch",
                "--setenv",
                "HOME",
                "/scratch",
                "--setenv",
                "PATH",
                "/env/bin:/usr/bin:/bin",
                "--setenv",
                "OMP_NUM_THREADS",
                "1",
                "--setenv",
                "OPENBLAS_NUM_THREADS",
                "1",
                "--",
                "/usr/bin/prlimit",
                "--core=0:0",
                "--nproc=512:512",
                "--nofile=256:256",
                f"--fsize={limits.response_bytes}:{limits.response_bytes}",
                *(["--as=8589934592:8589934592"] if minor is None else []),
                "--",
                "/env/bin/python",
                "-IB",
                "/worker.py",
                "cpu" if minor is None else "cuda:0",
            ]
            self.proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=SAFE_ENV,
                cwd="/",
                pass_fds=fds,
                start_new_session=True,
                bufsize=0,
            )
        os.set_blocking(self.proc.stdin.fileno(), False)
        try:
            if self.receive(startup=True) != {"ready": True}:
                raise RuntimeError("Isolated Torch worker/driver did not initialize")
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            self.proc.wait(timeout=15)
            self.proc.stdin.close()
            self.proc.stdout.close()
            self.proc = None

    def receive(self, *, startup=False):
        data = bytearray()
        deadline = time.monotonic() + self.limits.operation_seconds
        while not data.endswith(b"\n"):
            if not select.select([self.proc.stdout], [], [], max(0, deadline - time.monotonic()))[
                0
            ]:
                raise TimeoutError("Timed out waiting for isolated fit worker")
            part = os.read(self.proc.stdout.fileno(), 65536)
            if not part:
                raise RuntimeError("Isolated fit worker disappeared without a result")
            data.extend(part)
            if len(data) > 2**19:
                raise RejectedFit("Oversized fit response")
        try:
            result = json.loads(data)
        except (ValueError, RecursionError) as error:
            raise RejectedFit("Invalid fit protocol reply") from error
        if not isinstance(result, dict) or "rejected" in result:
            if startup:
                raise RuntimeError("Isolated worker runtime or CUDA initialization failed")
            why = {
                "OverParameterCap": " (parameter cap exceeded)",
                "OutOfMemoryError": " (device OOM)",
                "SyntaxError": " (invalid Python)",
                "ModuleNotFoundError": " (missing import)",
            }
            label = result.get("rejected") if isinstance(result, dict) else None
            raise RejectedFit(
                "Candidate failed its fit/prediction contract"
                + (why.get(label, "") if isinstance(label, str) else "")
            )
        return result

    def call(self, op, **kwargs):
        if op in ("finish", "predict") or (op == "init" and kwargs.get("initial")):
            self.result.write_bytes(b"")  # no stale tensors from earlier requests
        payload = (json.dumps({"op": op, **kwargs}, allow_nan=False) + "\n").encode()
        if len(payload) > 4096:
            raise ValueError(
                "Control message must fit a pipe write; use case tensors for large inputs"
            )
        if not select.select([], [self.proc.stdin], [], self.limits.operation_seconds)[1]:
            raise TimeoutError("Fit worker did not consume bounded requests")
        if self.proc.stdin.write(payload) != len(payload):
            raise RuntimeError("Incomplete fit control message")
        return self.receive()

    def issue(self, case):
        # Only a numeric packet written by the trusted problem adapter. Replacing a link does not expose its directory.
        dest = self.inbox / "case.st"
        dest.unlink(missing_ok=True)
        os.link(case, dest)

    def returned(self, shapes, bound):
        from safetensors import SafetensorError
        from safetensors.numpy import load

        if not 0 < self.result.stat().st_size <= bound <= self.limits.response_bytes:
            raise RejectedFit("Missing or oversized result tensor payload")
        # Snapshot bytes before parsing; never mmap guest-writable storage into trusted live tensors.
        with self.result.open("rb") as f:
            raw = f.read(bound + 1)
        if len(raw) > bound:
            raise RejectedFit("Oversized result tensor payload")
        try:
            values = load(raw)
            if values.keys() != shapes.keys() or any(
                a.dtype != np.float32 or a.shape != tuple(shapes[k]) or not np.isfinite(a).all()
                for k, a in values.items()
            ):
                raise ValueError("wrong tensor schema or nonfinite output")
        except (ValueError, TypeError, OverflowError, SafetensorError) as error:
            raise RejectedFit("Invalid result tensors") from error
        return values


def schema_of(reply, cap):
    schema = reply.get("schema")
    if not isinstance(schema, list) or not 0 < len(schema) <= 4096:
        raise RejectedFit("Invalid parameter registration")
    names, count = [], 0
    for item in schema:
        if not isinstance(item, list) or len(item) != 2:
            raise RejectedFit("Invalid parameter registration")
        name, dims = item
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[\w.]{1,200}", name)
            or not isinstance(dims, list)
            or len(dims) > 12
            or any(type(d) is not int or not 0 < d <= cap for d in dims)
        ):
            raise RejectedFit("Invalid parameter shape/name")
        names.append(name)
        count += math.prod(dims)
    if names != sorted(set(names)) or not 0 < count <= cap:
        raise RejectedFit("Invalid registration or parameter cap exceeded")
    return schema, count


def make_optimizer(weight, spec):
    import torch

    if not isinstance(spec, dict):
        raise RejectedFit("Expected a data-only optimizer spec")
    name = spec.get("name")
    options = {"adamw": {"weight_decay", "beta1", "beta2"}, "sgd": {"weight_decay", "momentum"}}
    if not isinstance(name, str) or name not in options or spec.keys() - {"name"} != options[name]:
        raise RejectedFit("Unsupported optimizer spec")
    for key in options[name]:
        v = spec[key]
        if (
            type(v) not in (int, float)
            or not math.isfinite(v)
            or v < 0
            or (key != "weight_decay" and v >= 1)
        ):
            raise RejectedFit("Invalid optimizer option")
    if name == "adamw":
        return torch.optim.AdamW(
            [weight],
            lr=0.0,
            betas=(spec["beta1"], spec["beta2"]),
            weight_decay=spec["weight_decay"],
        )
    return torch.optim.SGD(
        [weight], lr=0.0, momentum=spec["momentum"], weight_decay=spec["weight_decay"]
    )


def initialize(w, seed, rank, cap, initial):
    reply = w.call("init", seed=seed, rank=rank, cap=cap, initial=initial)
    schema, n = schema_of(reply, cap)
    return schema, n, reply.get("optimizer")


class TorchTrial:
    """One isolated fit for one seed. Direct Linux and Slurm supply the same device list.

    `training` contains one iterator of trusted safetensors paths per rank; `validation` yields
    (geometry-only packet, required output shapes, host-only score callback). All staging under
    `root` must be on one filesystem. Training and prediction workers are never the same process.
    """

    def __init__(self, root, files, source_limit, venv, limits, devices):
        self.root = Path(root).resolve()
        self.sources, self.state = self.root / "source", self.root / "state"
        self.sources.mkdir()
        self.state.mkdir()
        materialize(files, self.sources, source_limit)
        self.venv, self.limits, self.devices = venv, limits, tuple(devices)
        if not self.devices:
            raise ValueError("Need a device or an explicit CPU preflight")

    def open(self, stack, phase, rank):
        w = Worker(
            self.root / f"{phase}-{rank}",
            self.sources,
            self.state,
            self.venv,
            self.devices[rank],
            self.limits,
        )
        stack.callback(w.close)
        return w

    def fit(self, plan, seed, training, *, context=None, updates=None, expected_schema=None):
        import torch

        if plan.data_parallel_ranks != len(self.devices) or len(training) != len(self.devices):
            raise ValueError("Fit plan does not match the device allocation")
        count = plan.optimizer_steps if updates is None else updates
        if not 1 <= count <= plan.optimizer_steps:
            raise ValueError("Invalid optimizer updates")
        with ExitStack() as stack:
            workers = [self.open(stack, "fit", r) for r in range(len(self.devices))]
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=len(workers)))
            layouts = list(
                pool.map(
                    lambda i: initialize(workers[i], seed, i, self.limits.parameters, i == 0),
                    range(len(workers)),
                )
            )
            if any(layout != layouts[0] for layout in layouts):
                raise RejectedFit("Parameter layout or optimizer differs across ranks")
            self.schema, n, opts = layouts[0]
            if expected_schema is not None and self.schema != expected_schema:
                raise RejectedFit("Parameter layout changed after precheck")
            bound = n * 4 + 1024
            initial = workers[0].returned({"flat": (n,)}, bound)["flat"]
            weight = torch.nn.Parameter(torch.from_numpy(initial.copy()))
            del initial
            opt = make_optimizer(weight, opts)
            observed = 0
            rate = None
            for u in range(count):
                weight.detach().numpy().tofile(self.state / "weights.f32")

                def calculate(r):
                    draws = plan.rank_draws(u, r)
                    if not draws:
                        return None
                    w = workers[r]
                    w.call("load", training=True)
                    for _ in draws:
                        w.issue(next(training[r]))
                        w.call("grad", context=context or {})
                    out = w.call("finish", step=u + 1, steps=plan.optimizer_steps)
                    lr = out.get("lr")
                    if type(lr) not in (int, float) or not math.isfinite(lr) or lr < 0:
                        raise RejectedFit("Invalid candidate learning rate")
                    return len(draws), lr, w.returned({"flat": (n,)}, bound)["flat"]

                # Reduce in rank order. Only host-issued calls count, never a candidate step counter.
                total = torch.zeros_like(weight)
                rates = set()
                for result in pool.map(calculate, range(len(workers))):
                    if result is not None:
                        issued, lr, grad = result
                        total.add_(torch.from_numpy(grad.copy()))
                        rates.add(lr)
                        observed += issued
                plan.check_progress(u + 1, observed)
                if len(rates) != 1:
                    raise RejectedFit("Learning rate differs between active ranks")
                rate = rates.pop()
                weight.grad = total.div_(plan.effective_batch)
                norm = torch.nn.utils.clip_grad_norm_([weight], 1.0)
                if not torch.isfinite(norm):
                    raise RejectedFit("Nonfinite aggregate gradient norm")
                opt.param_groups[0]["lr"] = rate
                opt.step()
                if not torch.isfinite(weight).all():
                    raise RejectedFit("Nonfinite trained parameters")
            weight.detach().numpy().tofile(self.state / "weights.f32")
        return {
            "parameters": n,
            "optimizer": opts,
            "updates": count,
            "examples": observed,
            "last_lr": rate,
        }

    def predict(self, seed, validation):
        from itertools import islice
        from shutil import rmtree

        items, results = iter(validation), []
        with ThreadPoolExecutor(max_workers=len(self.devices)) as pool:
            # New PID namespace per case, so even module globals cannot carry state across validation cases.
            while batch := list(islice(items, len(self.devices))):

                def one(pair):
                    rank, (packet, shapes, score) = pair
                    bound = 4096 + sum(math.prod(shape) * 4 for shape in shapes.values())
                    if bound > self.limits.response_bytes:
                        raise ValueError("Trusted prediction schema exceeds configured IPC cap")
                    with ExitStack() as stack:
                        w = self.open(stack, "predict", rank)
                        schema, _, _ = initialize(w, seed, rank, self.limits.parameters, False)
                        if schema != self.schema:
                            raise RejectedFit("Prediction layout differs from frozen fit")
                        w.call("load", training=False)
                        w.issue(packet)
                        w.call("predict")
                        tensors = w.returned(shapes, bound)
                    rmtree(w.root)
                    return score(tensors)

                results.extend(pool.map(one, enumerate(batch)))
        if not results:
            raise ValueError("No validation cases")
        return results
