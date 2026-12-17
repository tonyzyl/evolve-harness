"""Fixed-batch training exposure and single-node launch commands for trusted ML evaluators.

Pure planning: no torch, scheduler, device discovery, job submission or filesystem writes.
The problem owns the unit of exposure and calls check_progress from its trusted data/step loop.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shlex
import sys


def _positive(name, value):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class TrainingExposure:
    data_parallel_ranks: int
    microbatch_per_rank: int
    accumulation_steps: int
    optimizer_steps: int
    max_examples: int
    # If set, the last accumulation round is partial; there is no padding or divisibility requirement.
    last_round_examples: int | None = None

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name != "last_round_examples" or value is not None:
                _positive(name, value)
        if self.last_round_examples is not None and self.last_round_examples >= self.round_size:
            raise ValueError("A partial round must be smaller than a full round")
        if self.planned_examples > self.max_examples:
            raise ValueError(f"Planned {self.planned_examples} training examples exceeds cap {self.max_examples}")

    @classmethod
    def for_batch(cls, batch_size, optimizer_steps, *, data_parallel_ranks, max_examples):
        """One example at a time per active rank; accumulate exactly the requested global batch."""
        _positive("batch_size", batch_size)
        _positive("data_parallel_ranks", data_parallel_ranks)
        rounds, remainder = divmod(batch_size, data_parallel_ranks)
        return cls(data_parallel_ranks, 1, rounds + bool(remainder), optimizer_steps, max_examples,
                   last_round_examples=remainder or None)

    @classmethod
    def from_submission(cls, reply, *, data_parallel_ranks, max_examples):
        """Strict data-only LM contract. Allocation, cap, paths and executable are operator-owned."""
        def unique_fields(pairs):
            result = dict(pairs)
            if len(result) != len(pairs):
                raise ValueError("Duplicate training submission field")
            return result

        if len(reply) > 4096:
            raise ValueError("Training submission exceeds 4096 bytes")
        try:
            fields = json.loads(reply, object_pairs_hook=unique_fields)
        except RecursionError as error:
            raise ValueError("Invalid nested training submission") from error
        if not isinstance(fields, dict) or fields.keys() != {"batch_size", "optimizer_steps"}:
            raise ValueError('Submit exactly {"batch_size": integer, "optimizer_steps": integer}')
        return cls.for_batch(**fields, data_parallel_ranks=data_parallel_ranks, max_examples=max_examples)

    @property
    def round_size(self):
        return self.data_parallel_ranks * self.microbatch_per_rank

    @property
    def effective_batch(self):
        return self.round_size * (self.accumulation_steps - 1) + (self.last_round_examples or self.round_size)

    def rank_draws(self, completed_updates, rank):
        """Local ordinals for the next update. Global draw j belongs to rank j % ranks."""
        if not 0 <= rank < self.data_parallel_ranks or not 0 <= completed_updates < self.optimizer_steps:
            raise ValueError("Rank or update outside the training plan")
        start = completed_updates * self.effective_batch + self.data_parallel_ranks - 1 - rank
        return range(start // self.data_parallel_ranks, (start + self.effective_batch) // self.data_parallel_ranks)

    @property
    def planned_examples(self):
        return self.effective_batch * self.optimizer_steps

    def check_progress(self, updates, examples):
        """Check observed global consumption at an update boundary (including checkpoint restore)."""
        if type(updates) is not int or not 0 <= updates <= self.optimizer_steps:
            raise ValueError(f"Update {updates!r} outside the training plan")
        if type(examples) is not int or examples != updates * self.effective_batch:
            raise ValueError(f"Training exposure {examples!r} inconsistent with {updates} updates")

    def describe(self):
        # Preserve uniform plan/checkpoint identity for existing runs.
        return {**{k: v for k, v in asdict(self).items() if v is not None},
                "effective_batch": self.effective_batch, "planned_examples": self.planned_examples}


def torchrun_argv(training_argv, *, processes):
    """Use the calling Python environment, one process per GPU on a single node."""
    _positive("processes", processes)
    return [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={processes}",
            *map(str, training_argv)]


def slurm_argv(command, *, gpus, cwd, gpu_type=None, node=None, partition=None, account=None,
               cpus=None, memory=None, time_limit=None, output=None):
    """Wrap the same command in a one-node allocation. No site defaults or template interpolation."""
    _positive("gpus", gpus)
    if cpus is not None:
        _positive("cpus", cpus)
    gres = f"gpu:{gpu_type}:{gpus}" if gpu_type else f"gpu:{gpus}"
    args = ["sbatch", "--parsable", "--nodes=1", "--ntasks=1", f"--gres={gres}", f"--chdir={Path(cwd).resolve()}"]
    options = {"nodelist": node, "partition": partition, "account": account, "cpus-per-task": cpus,
               "mem": memory, "time": time_limit, "output": output}
    args.extend(f"--{name}={value}" for name, value in options.items() if value is not None)
    return [*args, "--wrap", "exec " + shlex.join(list(map(str, command)))]
