"""Island-agnostic frozen opponent snapshots, independent of validation draws.

At each configured league boundary, crown distinct eligible sources evaluated
against the closing snapshot. Freeze recent champions, a seeded draw of older
champions and population sources before any optional rescoring. Initialization
and snapshots without eligible generated opponents use trusted bootstrap code.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random

from evolve_harness.campaign import elites
from evolve_harness.storage.records import digest, save_json

# Optional evaluator metric: 0.0 keeps a valid program out of every league.
ELIGIBILITY_METRIC = "opponent_eligible"
FINAL = "final"


@dataclass(frozen=True)
class LeagueSettings:
    recent_champions: int = 4
    older_champions: int = 2
    population_draws: int = 2
    champions_per_round: int = 2

    def __post_init__(self):
        values = asdict(self)
        if (any(type(value) is not int or value < 0 for value in values.values())
                or self.champions_per_round < 1 or self.recent_champions + self.older_champions < 1):
            raise ValueError("League counts must be non-negative integers, with champions_per_round >= 1 "
                             "and at least one champion slot")


def eligible_metrics(metrics):
    return metrics.get("valid") == 1.0 and metrics.get(ELIGIBILITY_METRIC, 1.0) == 1.0


def eligible(program):
    return eligible_metrics(program.metrics)


def _name(key):
    return FINAL if key == FINAL else f"round_{int(key):03d}"


class League:
    """Champion archive plus every frozen snapshot; JSON state for checkpoints."""
    def __init__(self, settings, bootstrap, state=None):
        if not bootstrap or not all(isinstance(code, str) and code for code in bootstrap):
            raise ValueError("A league problem needs at least one bootstrap opponent source")
        self.settings = settings
        self.bootstrap = list(bootstrap)
        state = state or {}
        self.sources = dict(state.get("sources", {}))
        self.champions = {key: [list(entry) for entry in rounds] for key, rounds in state.get("champions", {}).items()}
        self.snapshots = dict(state.get("snapshots", {}))
        self.eligibility = {key: dict(value) for key, value in state.get("eligibility", {}).items()}

    def state(self):
        return {"sources": self.sources, "champions": self.champions, "snapshots": self.snapshots,
                "eligibility": self.eligibility}

    def observe(self, programs=(), *, iteration=None, source_status=None):
        """Retain latest source health even after eviction; stale migrants cannot heal it.

        Equal-age disagreements are conservatively ineligible. A newer clean
        evaluation can restore eligibility; absent/legacy clocks use -1.
        """
        def record(key, age, allowed):
            age = int(age)
            previous = self.eligibility.get(key)
            if previous is None or age > previous["iteration"]:
                self.eligibility[key] = {"iteration": age, "eligible": bool(allowed)}
            elif age == previous["iteration"]:
                self.eligibility[key] = {"iteration": age, "eligible": previous["eligible"] and bool(allowed)}
        for program in programs:
            context = program.metadata.get("evaluation_context", {})
            age = (iteration if iteration is not None else
                   program.metrics.get("evaluation_iteration", context.get("proposal_index", -1)))
            record(digest(program.code), age, eligible(program))
        for key, observation in (source_status or {}).items():
            record(key, observation["iteration"], observation["eligible"])

    def source_eligible(self, key):
        return self.eligibility.get(key, {}).get("eligible", True)

    def crown(self, round_index, programs, *, source_status=None):
        """Crown eligible sources once; new health observations still take effect."""
        programs = list(programs)
        self.observe(programs, source_status=source_status)
        if any(entry[0] == round_index for rounds in self.champions.values() for entry in rounds):
            return
        crowned = {}
        for program in elites.ranked(p for p in programs if eligible(p) and self.source_eligible(digest(p.code))):
            crowned.setdefault(digest(program.code), program.code)
            if len(crowned) == self.settings.champions_per_round:
                break
        for rank, (key, code) in enumerate(crowned.items()):
            self.sources[key] = code
            self.champions.setdefault(key, []).append([round_index, rank])

    def freeze(self, key, population, draw_seed, *, include_champions=True, source_status=None):
        """Freeze membership once; apply current source health before filling new slots."""
        key = str(key)
        population = list(population)
        self.observe(population, source_status=source_status)
        if key in self.snapshots:
            return self.snapshots[key]
        settings, rng = self.settings, random.Random(draw_seed)
        latest = {source: max(rounds, key=lambda entry: (entry[0], -entry[1]))
                  for source, rounds in self.champions.items() if self.source_eligible(source)}
        order = sorted(latest, key=lambda source: (-latest[source][0], latest[source][1], source))
        recent = order[:settings.recent_champions] if include_champions else []
        older = (rng.sample(sorted(order[settings.recent_champions:]), min(settings.older_champions, len(order) - len(recent)))
                 if include_champions else [])
        chosen = set(recent) | set(older)
        pool = sorted({digest(p.code): p.code for p in population
                       if eligible(p) and self.source_eligible(digest(p.code)) and digest(p.code) not in chosen}.items())
        drawn = rng.sample(pool, min(settings.population_draws, len(pool)))
        self.sources.update(drawn)
        entries = ([{"slot": "recent_champion", "source_sha256": source} for source in recent]
                   + [{"slot": "older_champion", "source_sha256": source} for source in older]
                   + [{"slot": "population", "source_sha256": source} for source, _ in drawn])
        if not entries:
            bootstrap = [code for code in self.bootstrap if self.source_eligible(digest(code))]
            if not bootstrap:
                raise RuntimeError("No eligible league opponents remain")
            self.sources.update((digest(code), code) for code in bootstrap)
            entries = [{"slot": "bootstrap", "source_sha256": digest(code)} for code in bootstrap]
        snapshot = {"key": key, "draw_seed": draw_seed, "entries": entries}
        snapshot["snapshot_id"] = digest(json.dumps(snapshot, sort_keys=True))
        self.snapshots[key] = snapshot
        return snapshot

    def opponents(self, key):
        return [{"source_sha256": entry["source_sha256"], "code": self.sources[entry["source_sha256"]]}
                for entry in self.snapshots[str(key)]["entries"]]

    def publish(self, directory, key):
        """Write-once snapshot file for workers; a rerun must reproduce it exactly."""
        path = Path(directory) / f"{_name(str(key))}.json"
        payload = {**self.snapshots[str(key)], "opponents": self.opponents(key)}
        if not path.exists():
            save_json(path, payload)
        elif json.loads(path.read_text()) != payload:
            raise ValueError(f"League snapshot {path.name} differs from the frozen record")
        return path


class LeagueEvaluator:
    """Bind an explicit frozen opponent snapshot, independently of validation seeds."""
    def __init__(self, evaluator, league, key):
        self.evaluator = evaluator
        self.opponents = league.opponents(key)

    def evaluate(self, code, seeds):
        return self.evaluator.evaluate(code, seeds, [dict(opponent) for opponent in self.opponents])

    def __getattr__(self, name):  # optional problem hooks such as inherit()
        if name == "evaluator":
            raise AttributeError(name)
        return getattr(self.evaluator, name)
