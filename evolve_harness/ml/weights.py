"""Per-run, content-addressed inference weights. Trial logs/results are never garbage-collected.

Requires POSIX shared storage with working flock and atomic rename. Staging leases are held
by both controller and job. Time, PID and hostname are never used to infer abandonment.
"""

from contextlib import contextmanager
import errno
import fcntl
import json
from pathlib import Path
import re
import shutil
import tempfile
import time

from evolve_harness.storage.records import save_json, sha256


def _try_lock(fd, mode):
    try:
        fcntl.flock(fd, mode | fcntl.LOCK_NB)
        return True
    except OSError as error:
        if error.errno not in (errno.EAGAIN, errno.EACCES, errno.ENOLCK):
            raise
        return False  # uncertain/busy: never proceed or reclaim without the lock


def _acquire(fd, mode):
    # Some NFS servers refuse a blocking lock during contention (ENOLCK), but support polling.
    deadline = time.monotonic() + 60
    while not _try_lock(fd, mode):
        if time.monotonic() >= deadline:
            raise TimeoutError('Shared weight-store lock unavailable; no ownership assumed')
        time.sleep(0.05)


def _claim(stage):
    fd = (stage / "lease").open("rb")
    try:
        _acquire(fd, fcntl.LOCK_SH)
    except BaseException:
        fd.close()
        raise
    return fd


@contextmanager
def stage_lease(stage):
    # Open the lease under the same gate used by GC. A delayed job may not resurrect a stage.
    stage = Path(stage)
    with (stage.parent.parent / "lock").open("rb") as gate:
        _acquire(gate, fcntl.LOCK_SH)
        lease = _claim(stage)
    with lease:
        yield


class WeightStore:
    def __init__(self, root, k=None):
        if k is not None and (type(k) is not int or k < 0):
            raise ValueError("keep_top_k_weights must be unset or a nonnegative integer")
        self.root, self.k = Path(root), k
        self.stage_root = self.root / "staging"
        self.objects = self.root / "objects"
        self.stage_root.mkdir(parents=True, exist_ok=True)
        self.objects.mkdir(exist_ok=True)

    @contextmanager
    def _lock(self):
        with (self.root / "lock").open("ab") as lock:
            _acquire(lock, fcntl.LOCK_EX)
            yield

    def _index(self):
        index = self.root / "index.json"
        if not index.exists():
            return {"keep_top_k": self.k, "search": {}, "final": {}, "winner": None}
        data = json.loads(index.read_text())
        if data["keep_top_k"] != self.k:
            raise ValueError("Weight retention policy changed")
        return data

    def _collect(self, data):
        keep = {
            entry["weights_sha256"]
            for group in ("search", "final")
            for entry in data[group].values()
        }
        if data["winner"]:
            keep.add(data["winner"]["weights_sha256"])
        if self.k is not None:
            for p in self.objects.glob("*.f32"):
                if re.fullmatch("[0-9a-f]{64}", p.stem) and p.stem not in keep:
                    p.unlink()
        for tomb in self.stage_root.glob(".gc-trial-*"):
            shutil.rmtree(tomb)  # prior controller stopped after retiring the directory
        for stage in self.stage_root.glob("trial-*"):
            tomb = stage.with_name(".gc-" + stage.name)
            if (stage / "lease").is_file():
                with (stage / "lease").open("r+b") as fd:
                    if not _try_lock(fd, fcntl.LOCK_EX):
                        continue
                    stage.rename(tomb)
            else:
                stage.rename(tomb)  # controller stopped between mkdtemp and lease publication
            # Close the lease before unlinking it. NFS otherwise leaves an open .nfs file and rmdir fails.
            shutil.rmtree(tomb)

    @contextmanager
    def stage(self):
        with self._lock():
            self._collect(self._index())
            path = Path(tempfile.mkdtemp(prefix="trial-", dir=self.stage_root))
            (path / "lease").touch()
            lease = _claim(path)
        try:
            yield path
        finally:
            with self._lock():
                lease.close()
                self._collect(self._index())

    def commit(self, source, entries, score, *, final=False):
        """A fit's first predeclared seed is its deployment representative, not the luckiest seed."""
        import os

        with self._lock():
            data = self._index()
            group = data["final" if final else "search"]
            if not entries:
                raise ValueError("No completed fit weights to retain")
            for i, (stage_file, facts) in enumerate(entries):
                if i and self.k is not None:
                    continue
                h = facts["weights_sha256"]
                if not re.fullmatch("[0-9a-f]{64}", h) or sha256(stage_file) != h:
                    raise RuntimeError("Staged weight digest mismatch")
                obj = self.objects / (h + ".f32")
                if obj.exists():
                    if sha256(obj) != h:
                        raise RuntimeError("Stored weight digest mismatch")
                else:
                    os.replace(stage_file, obj)
                    obj.chmod(0o400)
                if not i and (final or source not in group or score > group[source]["score"]):
                    group[source] = {**facts, "score": score, "source_sha256": source}
            if not final and self.k is not None:
                ranked = sorted(group, key=lambda s: (-group[s]["score"], s))[: self.k]
                data["search"] = {s: group[s] for s in ranked}
            save_json(
                self.root / "index.json", data
            )  # publish new ownership before removing displaced objects
            self._collect(data)

    def select(self, source):
        with self._lock():
            data = self._index()
            winner = None
            if source is not None:
                winner = data["final"].get(source) or data["winner"]
                if not winner or winner["source_sha256"] != source:
                    raise RuntimeError("Winner has no final fit")
            if (
                winner
                and sha256(self.objects / (winner["weights_sha256"] + ".f32"))
                != winner["weights_sha256"]
            ):
                raise RuntimeError("Final weight payload changed")
            data.update(winner=winner, final={})
            save_json(self.root / "index.json", data)
            self._collect(data)
            return (
                {**winner, "file": str(self.objects / (winner["weights_sha256"] + ".f32"))}
                if winner
                else None
            )
