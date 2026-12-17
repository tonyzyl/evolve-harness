"""Per-island last-known-fitness elites; partial refresh explicitly permits stale scores."""
from functools import partial

from openevolve.population import ArchiveDecision, PopulationStrategy

from evolve_harness.storage.records import digest
from .schedule import round_of


def validate(maximum, refresh):
    if maximum is None:
        if refresh is not None:
            raise ValueError("refresh_elites_per_island requires max_elites_per_island")
    elif maximum < 1 or (refresh is not None and not 1 <= refresh <= maximum):
        raise ValueError("Require 1 <= refresh_elites_per_island <= max_elites_per_island")


def ranked(programs, *, incumbents=()):
    return sorted(programs, key=lambda p: (-p.metrics["combined_score"], p.id not in incumbents, digest(p.code), p.id))


def per_island(database, limit, *, preserve_ties=False):
    """Distinct source codes per island; never fill a quota with migrant copies."""
    result = []
    for members in database.islands:
        distinct = {}
        for p in ranked((database.programs[key] for key in members),
                        incumbents=database.archive if preserve_ties else ()):
            distinct.setdefault(digest(p.code), p)
            if len(distinct) == limit:
                break
        result.append(list(distinct.values()))
    return result


def slate(database, limit, *, preserve_ties=False):
    if limit is None:
        return list(database.programs.values())
    return [p for island in per_island(database, limit, preserve_ties=preserve_ties) for p in island]


def archive_decision(snapshot, candidate, *, maximum, strict_improvement=False):
    if candidate.id in snapshot.archive:
        return ArchiveDecision(True)
    island = candidate.metadata["island"]
    # A cell owner can be displaced just before this hook; its archive entry
    # still occupies this island's quota until the replacement decision.
    retained = [snapshot.programs[key] for key in snapshot.archive
                if snapshot.programs[key].metadata.get("island") == island]
    duplicate = next((p for p in retained if p.code == candidate.code), None)
    if duplicate is not None:
        better = (candidate.metrics["combined_score"] > duplicate.metrics["combined_score"] if strict_improvement
                  else ranked([candidate, duplicate])[0].id == candidate.id)
        return ArchiveDecision(better, duplicate.id if better else None)
    if len(retained) < maximum:
        return ArchiveDecision(True)
    worst = ranked(retained)[-1]
    better = (candidate.metrics["combined_score"] > worst.metrics["combined_score"] if strict_improvement
              else ranked([candidate, worst])[0].id == candidate.id)
    return ArchiveDecision(better, worst.id if better else None)


def retain_elite(snapshot, program, island):
    return program.id in snapshot.archive


def evictions(snapshot, required, protected):
    """Preserve capped elites before cell diversity; otherwise keep backend ordering."""
    cells = {key for grid in snapshot.feature_maps for key in grid.values()}
    candidates = (p for p in snapshot.programs.values() if p.id not in protected)
    ordered = sorted(candidates, key=lambda p: (p.id in snapshot.archive,
                     p.id in cells and p.id not in snapshot.archive, p.metrics["combined_score"]))
    return tuple(p.id for p in ordered[:required])


def strategy(admit, maximum, *, strict_improvement=False):
    return PopulationStrategy(admit=admit, archive=partial(archive_decision, maximum=maximum,
                              strict_improvement=strict_improvement) if maximum else None,
                              retain_displaced=retain_elite if maximum else None,
                              evict=evictions if maximum else None)


def rebuild_archive(database, maximum, *, preserve_ties=False):
    database.archive = {p.id for island in per_island(database, maximum, preserve_ties=preserve_ties) for p in island}


def final_sources(database, maximum, *, preserve_ties=False):
    return {digest(p.code): p.code for island in per_island(database, maximum, preserve_ties=preserve_ties) for p in island}


def mark_currency(database, seeds, epoch, *, new_ids=()):
    """Only public round/age tags, never losses, split indices, labels or private logs."""
    for key, p in database.programs.items():
        if key in new_ids:
            p.metadata["validation_seeds"] = list(seeds)
        previous = p.metadata.get("validation_seeds", [])
        p.metrics["fitness_epoch"] = round_of(previous) if previous else -1
        p.metrics["fitness_is_stale"] = float(previous != list(seeds))
