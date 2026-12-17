"""Synchronous trusted fit jobs; no LM commands, detached batch submission, credentials or implicit retries."""

from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys


def srun_argv(
    cmd, *, gpus, node=None, partition=None, account=None, cpus=None, memory=None, time_limit=None
):
    if type(gpus) is not int or gpus < 1:
        raise ValueError("Invalid single-node GPU allocation")
    options = {
        "nodelist": node,
        "partition": partition,
        "account": account,
        "cpus-per-task": cpus,
        "mem": memory,
        "time": time_limit,
    }
    return [
        "srun",
        "--nodes=1",
        "--ntasks=1",
        "--kill-on-bad-exit=1",
        "--quit-on-interrupt",
        f"--gres=gpu:{gpus}",
        *(f"--{k}={v}" for k, v in options.items() if v is not None),
        *map(str, cmd),
    ]


def run_job(argv, *, log, timeout, cpu_only=False):
    """Controller waits for this step. The watchdog also terminates it if the controller is killed.

    In Slurm mode this wraps the foreground srun, not sbatch. Only a completed trusted result is publishable.
    """
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        in {
            "PATH",
            "HOME",
            "USER",
            "LOGNAME",
            "LANG",
            "LD_LIBRARY_PATH",
            "CUDA_VISIBLE_DEVICES",
            "CUDA_DEVICE_ORDER",
            "TMPDIR",
            "XDG_RUNTIME_DIR",
        }
        or k.startswith("SLURM_")
    }
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    if cpu_only:
        env["CUDA_VISIBLE_DEVICES"] = ""
    # A dedicated watchdog avoids unsafe preexec_fn work in a multi-threaded evaluator.
    read, write = os.pipe()
    try:
        with Path(log).open("xb") as handle:
            guard = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    str(Path(__file__).resolve()),
                    str(read),
                    str(timeout),
                    *map(str, argv),
                ],
                pass_fds=(read,),
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=handle,
                stderr=subprocess.STDOUT,
                env=env,
            )
        try:
            return guard.wait()
        finally:
            os.close(write)
            write = -1
            if guard.poll() is None:
                guard.wait(timeout=30)
    finally:
        os.close(read)
        if write >= 0:
            os.close(write)


def _guard(fd, timeout, command):
    import select
    import time

    deadline = time.monotonic() + timeout
    p = subprocess.Popen(command, start_new_session=True)
    try:
        while p.poll() is None:
            if time.monotonic() >= deadline or select.select([fd], [], [], 0.25)[0]:
                return 124
        return p.returncode
    finally:
        # srun propagates TERM to the job step. No job is submitted in the background.
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait(timeout=10)


if __name__ == "__main__":
    sys.exit(_guard(int(sys.argv[1]), float(sys.argv[2]), sys.argv[3:]))
