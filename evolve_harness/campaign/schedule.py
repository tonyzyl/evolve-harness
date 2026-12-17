"""Proposal budgets, validation draws and league clocks, independent of problem semantics.

Legacy round/IID flags normalize here; the search loop consumes only Schedule.
Seeds are opaque inputs to the problem, not map IDs or league identifiers.
"""
from dataclasses import asdict, dataclass

ROTATION_SEED_BASE = 42
FINAL_SEED_BASE = 100_042


def rotation_seeds(rounds):
    return [ROTATION_SEED_BASE + i for i in range(rounds)]


def final_seeds(count):
    return [FINAL_SEED_BASE + i for i in range(count)]


def round_of(seeds):
    """Legacy score label only. Never use this to select a league snapshot."""
    return seeds[0] - ROTATION_SEED_BASE if len(seeds) == 1 else -1


@dataclass(frozen=True)
class Schedule:
    iterations: int
    validation_seed_interval: int
    validation_seed_base: int
    rescore_on: str
    league_refresh_interval: int | None = None
    archive_ties: str = "incumbent"
    # Preserve old artifact groupings/shortlist cadence, without driving execution.
    legacy_mode: str | None = None
    legacy_epochs: int = 1
    legacy_width: int = 1

    def __post_init__(self):
        counts = [self.iterations, self.validation_seed_interval, self.legacy_epochs, self.legacy_width]
        if self.league_refresh_interval is not None:
            counts.append(self.league_refresh_interval)
        if any(type(value) is not int or value < 1 for value in counts):
            raise ValueError("Schedule counts must be positive integers")
        if self.rescore_on not in ("none", "validation", "league", "both"):
            raise ValueError("Unknown rescoring trigger")
        if self.rescore_on in ("league", "both") and self.league_refresh_interval is None:
            raise ValueError("League rescoring requires a league")
        if self.archive_ties not in ("incumbent", "source"):
            raise ValueError("Unknown archive tie policy")

    def to_dict(self):
        return asdict(self)

    def context(self, iteration):
        """Unbound evaluation context; search attaches a frozen league reference."""
        if not 0 <= iteration <= self.iterations:
            raise ValueError("Proposal index outside the schedule")
        draw = (iteration - 1) // self.validation_seed_interval if iteration else 0
        seed = self.validation_seed_base + draw if iteration else ROTATION_SEED_BASE
        key = ((iteration - 1) // self.league_refresh_interval if iteration else 0) if self.league_refresh_interval else None
        return {"seeds": [seed], "sample_index": seed - ROTATION_SEED_BASE,
                "proposal_index": iteration, "league_key": None if key is None else str(key)}

    def search_seeds(self):
        return list(dict.fromkeys([ROTATION_SEED_BASE, *(self.context(i)["seeds"][0]
                                  for i in range(1, self.iterations + 1))]))

    def batch(self, start, parallel):
        """Only rescoring or league changes create evaluation barriers."""
        stop = min(self.iterations + 1, start + parallel)
        barriers = []
        if self.rescore_on in ("validation", "both"):
            barriers.append(self.validation_seed_interval)
        if self.league_refresh_interval:
            barriers.append(self.league_refresh_interval)
        # An uncapped legacy archive collected a shortlist at each old round end.
        if self.legacy_mode == "round":
            barriers.append(self.legacy_width)
        for width in barriers:
            stop = min(stop, ((start - 1) // width + 1) * width + 1)
        return list(range(start, stop))

    def needs_rescore(self, previous, current):
        validation_changed = previous["seeds"] != current["seeds"]
        league_changed = previous.get("league_key") != current.get("league_key")
        return ((self.rescore_on in ("validation", "both") and validation_changed)
                or (self.rescore_on in ("league", "both") and league_changed))

    def group(self, iteration):
        return (iteration - 1) // self.legacy_width if self.legacy_mode == "round" else 0

    def group_finished(self, completed):
        return completed == self.iterations or (self.legacy_mode == "round" and completed % self.legacy_width == 0)

    def currency(self):
        text = ("Validation draws and opponent snapshots have separate schedules. "
                "fitness_epoch identifies a validation sample, not a league round. ")
        if self.rescore_on == "none":
            text += ("Retained fitness and feedback are not re-scored. Assuming IID instances of a fixed objective, "
                     "different draws estimate the same expected fitness; differences are noisy, not paired improvements. ")
        else:
            text += f"Retained programs are re-scored on {self.rescore_on} changes; partial refresh can leave older scores. "
        if self.league_refresh_interval:
            text += ("The opponent league changes separately. Scores against different leagues are not estimates of the same objective; "
                     "fitness_is_stale=1 identifies an older opponent context. ")
        return text + "Stale programs remain eligible; score context is recorded with each evaluation."


def resolve(args, *, league=False):
    """Normalize either explicit scheduling controls or compatible legacy commands."""
    explicit = getattr(args, "explicit_options", ())
    total = getattr(args, "iterations", None)
    interval = getattr(args, "validation_seed_interval", None)
    trigger = getattr(args, "rescore_on", None)
    league_interval = getattr(args, "league_refresh_interval", None)
    ties = getattr(args, "archive_ties", None)
    if total is not None:
        if {"--epochs", "--iterations-per-epoch", "--validation-mode"} & set(explicit):
            raise ValueError("Use --iterations or legacy epoch/mode flags, not both")
        if league and league_interval is None:
            raise ValueError("Explicit schedules for a league require --league-refresh-interval")
        if not league and league_interval is not None:
            raise ValueError("--league-refresh-interval requires a league problem")
        result = Schedule(total, interval if interval is not None else 1, ROTATION_SEED_BASE + 1,
                          trigger or "none", league_interval, ties or "incumbent")
    else:
        if any(value is not None for value in (interval, trigger, league_interval)):
            raise ValueError("Explicit schedule options require --iterations")
        mode = getattr(args, "validation_mode", "round")
        if mode == "iid" and league:
            raise ValueError("Legacy IID mode has no league; use explicit scheduling controls")
        width, epochs = args.iterations_per_epoch, args.epochs
        result = Schedule(epochs * width, 1 if mode == "iid" else width,
                          ROTATION_SEED_BASE + int(mode == "iid"),
                          "none" if mode == "iid" else "both" if league else "validation",
                          width if league else None, ties or ("incumbent" if mode == "iid" else "source"),
                          mode, epochs, width)
    if result.rescore_on == "none" and getattr(args, "refresh_elites_per_island", None) is not None:
        raise ValueError("Elite refresh limits conflict with --rescore-on none")
    return result


def from_manifest(manifest):
    """Old frozen manifests remain readable; no old artifact is rewritten."""
    if "evaluation_schedule" in manifest:
        return Schedule(**manifest["evaluation_schedule"])
    from types import SimpleNamespace
    return resolve(SimpleNamespace(epochs=len(manifest["rotation_seeds"]),
                                   iterations_per_epoch=manifest["iterations_per_epoch"],
                                   validation_mode=manifest.get("validation_mode", "round")),
                   league=manifest.get("league") is not None)
