"""Shared full-pass CPU/wall accounting for independent sandbox subprocesses."""
from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import threading
import time


class BudgetExceeded(Exception):
    def __init__(self, reason, stage, **details):
        super().__init__(reason)
        self.stage, self.details = stage, details


class Cancellation:
    def __init__(self):
        self.event = threading.Event()
        self.error = None
        self.lock = threading.Lock()

    def cancel(self, error=None):
        with self.lock:
            if self.error is None:
                self.error = error
            self.event.set()


class PassBudget:
    """One CPU/wall allowance for ALL chunks of one pass.

    /proc samples account for active descendants; the bootstrap's final report
    supplements them (outer bubblewrap wait4 can omit descendant usage).
    Enforcement is sampled and does not trust a report to lower observed usage.
    Memory retains the per-process address-space limit inside the sandbox.
    """
    def __init__(self, cancellation, *, cpu_seconds, wall_seconds, result_bytes):
        self.cancellation = cancellation
        self.cpu_seconds, self.wall_seconds, self.result_bytes = cpu_seconds, wall_seconds, result_bytes
        self.started = None
        self.spent = 0.0
        self.output_bytes = 0
        self.active = {}
        self.lock = threading.Lock()
        self.ticks = os.sysconf("SC_CLK_TCK")

    def _check(self):
        if self.cancellation.event.is_set():
            raise BudgetExceeded("Isolated execution cancelled", "cancelled")
        with self.lock:
            elapsed = time.monotonic() - self.started
            cpu = self.spent + sum(self.active.values())
        if cpu >= self.cpu_seconds:
            raise BudgetExceeded("Isolated execution exceeded its shared CPU budget", "cpu_budget",
                                 cpu_seconds=cpu, cpu_budget_seconds=self.cpu_seconds)
        if elapsed >= self.wall_seconds:
            raise BudgetExceeded("Isolated execution timed out", "timeout",
                                 timeout_seconds=self.wall_seconds)

    def _sample(self, pid, seen):
        # Keep each observed process's own CPU time after it exits, without
        # double-counting its parent's cumulative child CPU fields.
        pending = [(pid, None)]
        while pending:
            current, parent = pending.pop()
            try:
                fields = Path(f"/proc/{current}/stat").read_text().rsplit(")", 1)[1].split()
                if parent is not None and int(fields[1]) != parent:
                    continue
                seen[current] = max(seen.get(current, 0), (int(fields[11]) + int(fields[12])) / self.ticks)
                for task in Path(f"/proc/{current}/task").glob("*/children"):
                    children = task.read_text().split()
                    pending.extend((int(child), current) for child in children)
            except (FileNotFoundError, ProcessLookupError):
                continue  # Linux can report ENOENT or ESRCH when a sampled process exits.
        return sum(seen.values())

    def charge_output(self, size):
        with self.lock:
            self.output_bytes += size
            if self.output_bytes > self.result_bytes:
                raise BudgetExceeded("Oversized result across isolated chunks", "output_validation",
                                     result_bytes=self.output_bytes)

    def charge_cpu(self, reported, accounted):
        with self.lock:
            self.spent += max(0.0, reported - accounted)
        self._check()

    def run(self, command, *, stdout):
        with self.lock:
            if self.started is None:
                self.started = time.monotonic()
        self._check()
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stdout)
        seen = {}
        final_cpu = 0.0
        with self.lock:
            self.active[process.pid] = 0.0
        try:
            while True:
                pid, status, usage = os.wait4(process.pid, os.WNOHANG)
                if pid:
                    process.returncode = os.waitstatus_to_exitcode(status)
                    final_cpu = usage.ru_utime + usage.ru_stime
                    break
                sample = self._sample(process.pid, seen)
                with self.lock:
                    self.active[process.pid] = max(self.active[process.pid], sample)
                self._check()
                time.sleep(.05)
        finally:
            if process.returncode is None:
                try:
                    os.kill(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                _, status, usage = os.wait4(process.pid, 0)
                process.returncode = os.waitstatus_to_exitcode(status)
                final_cpu = usage.ru_utime + usage.ru_stime
            with self.lock:
                accounted = max(final_cpu, self.active.pop(process.pid))
                self.spent += accounted
        self._check()  # include final CPU usage, even for short-lived jobs
        result = subprocess.CompletedProcess(command, process.returncode)
        result.accounted_cpu = accounted
        return result
