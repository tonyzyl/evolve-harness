"""Problem-agnostic pair jobs and private, validated game records.

No source is executed here. The trusted evaluator owns sandbox execution;
termination and evidence belong to the private ledger, never fitness metrics.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import hashlib
import json
import math
from numbers import Real

from evolve_harness.storage.attempts import retry_call
from evolve_harness.problem import InvalidCandidate

_IDENTITY = {"players", "case", "protocol_id"}
_OUTCOME = {"score", "termination", "player_metrics"}
_RESERVED = {"combined_score", "fitness_epoch", "fitness_is_stale", "rating_revision", "rating_games",
             "rating_pending", "evaluation_iteration", "error", "timeout"}
_FLAGS = {"valid", "opponent_eligible"}


def _json(value):
    """Strict JSON, without lossy coercion of object keys or non-JSON values."""
    def check(item):
        if item is None or type(item) in (str, bool, int):
            return
        if type(item) is float and math.isfinite(item):
            return
        if isinstance(item, list):
            for child in item:
                check(child)
            return
        if isinstance(item, dict) and all(isinstance(key, str) for key in item):
            for child in item.values():
                check(child)
            return
        raise RuntimeError("Pair data must contain only finite JSON values")

    try:
        check(value)
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (ValueError, TypeError, RecursionError) as error:
        raise RuntimeError("Invalid pair JSON data") from error


def _hash(text):
    try:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
    except (AttributeError, UnicodeError) as error:
        raise RuntimeError("Pair sources and identities must be UTF-8 strings") from error


def identity(value):
    return _hash(_json(value))


def source(code):
    return {"source_sha256": _hash(code), "code": code}


def cases_for(problem, settings, seeds, *, phase="search"):
    cases = problem.rating_cases(settings, tuple(seeds), phase=phase)
    if not isinstance(cases, list) or not cases or any(not isinstance(case, dict) for case in cases):
        raise ValueError("rating_cases must return a nonempty list of JSON objects")
    if len({identity(case) for case in cases}) != len(cases):
        raise ValueError("rating_cases must have distinct identities")
    return cases


def seat_count(problem, settings, case):
    """Source-independent declared count, shared by job validation and previews."""
    count = 2 if problem is None else problem.rating_seat_count(settings, deepcopy(case))
    if type(count) is not int or count not in (1, 2):
        raise ValueError("rating_seat_count must return the integer 1 or 2")
    return count


def games_per_pair(problem, settings, cases):
    """Number of scheduled games before source/game deduplication or cache reuse."""
    return sum(seat_count(problem, settings, case) for case in cases)


def group_pairs(jobs):
    groups = {}
    for job in jobs:
        groups.setdefault(tuple(sorted(job["players"])), []).append(job)
    return list(groups.values())


def play_groups(groups, evaluator, context, attempts, ordered_map, workers, *, cache=None):
    """Bounded execution, independent of schedule/scorer; publish no partial batch."""
    seen, work = set(), []
    cache = {} if cache is None else cache
    for jobs in groups:
        unique = [job for job in jobs if job["game_id"] not in seen and job["game_id"] not in cache]
        seen.update(job["game_id"] for job in jobs)
        if unique:
            work.append(unique)
    def run(jobs):
        result, invocation_ids = retry_call(attempts, phase=context["phase"], code=None,
            context={**context, "game_ids": [job["game_id"] for job in jobs]},
            call=lambda: {"games": play_games(evaluator, jobs, context)},
            max_attempts=context["infrastructure_attempts"])
        return result["games"], invocation_ids
    bundles = ordered_map(run, work, workers)
    records = [row for rows, _ in bundles for row in rows]
    sources = {key: code for jobs in work for job in jobs for key, code in job["sources"].items()}
    return {"sources": sources, "games": records}, [key for _, ids in bundles for key in ids]


def _source(entry):
    if (not isinstance(entry, Mapping) or not isinstance(entry.get("code"), str)
            or not isinstance(entry.get("source_sha256"), str)
            or _hash(entry["code"]) != entry["source_sha256"]):
        raise RuntimeError("Pair source does not match its SHA-256 identity")
    return entry["source_sha256"], entry["code"]


def _identity(row):
    if not isinstance(row, dict) or not _IDENTITY <= row.keys():
        raise RuntimeError("Missing pair game identity")
    players = row["players"]
    if (not isinstance(players, list) or len(players) != 2
            or any(not isinstance(player, str) or len(player) != 64
                   or any(char not in "0123456789abcdef" for char in player) for player in players)
            or players[0] == players[1] or not isinstance(row["case"], dict)
            or not isinstance(row["protocol_id"], str)):
        raise RuntimeError("Invalid pair game identity")
    identity = {key: row[key] for key in _IDENTITY}
    game_id = _hash(_json(identity))
    if row.get("game_id") != game_id:
        raise RuntimeError("Pair game ID does not match its identity")
    return identity


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise RuntimeError("Pair metrics and scores must be finite scalar numbers")
    try:
        number = float(value)
    except (ValueError, OverflowError) as error:
        raise RuntimeError("Pair metrics and scores must be finite scalar numbers") from error
    if not math.isfinite(number):
        raise RuntimeError("Pair metrics and scores must be finite scalar numbers")
    return number


def _outcome(row, *, record=False):
    allowed = _OUTCOME | {"game_id", "evidence"} | (_IDENTITY if record else set())
    if not isinstance(row, dict) or not _OUTCOME <= row.keys() or row.keys() - allowed:
        raise RuntimeError("Malformed pair game outcome")
    score = _number(row["score"])
    metrics = row["player_metrics"]
    if (score not in (0.0, 0.5, 1.0) or not isinstance(row["termination"], str)
            or not isinstance(metrics, list) or len(metrics) != 2):
        raise RuntimeError("Malformed pair game outcome")
    validated = []
    for player in metrics:
        if (not isinstance(player, dict) or not all(isinstance(key, str) for key in player)
                or player.keys() & _RESERVED):
            raise RuntimeError("Invalid or reserved pair player metric")
        numbers = {key: _number(value) for key, value in player.items()}
        if any(numbers[key] not in (0.0, 1.0) for key in numbers.keys() & _FLAGS):
            raise RuntimeError("Pair validity and eligibility metrics must be 0 or 1")
        validated.append(numbers)
    outcome = {"score": score, "termination": row["termination"], "player_metrics": validated}
    if "evidence" in row:
        # Copy evaluator-owned mutable JSON before publishing a canonical record.
        outcome["evidence"] = json.loads(_json(row["evidence"]))
    return outcome


def game_jobs(pairs, cases, protocol_id, *, problem=None, settings=None):
    """Materialize problem-declared seats; default to both orders for compatibility.

    Each pair contains two ``{source_sha256, code}`` entries. The seating hook
    receives their sorted hashes and an isolated case copy, never source code or
    caller direction. IDs still hash ordered players/case/protocol_id exactly as
    before. Repeated pairs/cases deduplicate; self-play is skipped. All source and
    case inputs are validated even when no jobs result.
    """
    if not isinstance(protocol_id, str):
        raise RuntimeError("Pair protocol_id must be a string")
    try:
        case_specs = {}
        for case in cases:
            if not isinstance(case, dict):
                raise RuntimeError("Pair cases must be JSON objects")
            encoded = _json(case)
            if encoded not in case_specs:
                case_specs[encoded] = (json.loads(encoded), seat_count(problem, settings, case))
        jobs, seen_pairs = {}, set()
        for pair in pairs:
            pair = list(pair)
            if len(pair) != 2:
                raise RuntimeError("A pair must contain exactly two sources")
            first, second = (_source(entry) for entry in pair)
            keys = tuple(sorted((first[0], second[0])))
            if first[0] == second[0] or keys in seen_pairs:
                continue
            seen_pairs.add(keys)
            codes = dict((first, second))
            for case, count in case_specs.values():
                orders = ([keys, keys[::-1]] if problem is None else
                          problem.rating_seat_orders(settings, keys, deepcopy(case)))
                if (not isinstance(orders, (list, tuple)) or len(orders) != count
                        or any(not isinstance(order, (list, tuple)) or len(order) != 2
                               or any(not isinstance(key, str) for key in order)
                               or set(order) != set(keys) for order in orders)
                        or len({tuple(order) for order in orders}) != count):
                    raise RuntimeError("rating_seat_orders must return the declared number of distinct pair permutations")
                for order in orders:
                    identity = {"players": list(order), "case": case, "protocol_id": protocol_id}
                    encoded = _json(identity)
                    game_id = _hash(encoded)
                    jobs[game_id] = {"game_id": game_id, **json.loads(encoded),
                                     "sources": {key: codes[key] for key in order}}
        return [jobs[key] for key in sorted(jobs)]
    except (TypeError, ValueError) as error:
        raise RuntimeError("Malformed pair job inputs") from error


def play_games(evaluator, jobs, context, cache=None):
    """Validate jobs/cache and play only missing games, returning records in order.

    ``play_pairs(missing_jobs, context)`` must return a list covering each missing
    ID exactly once, in any order. Cached records are validated, but returned as
    the original objects, unchanged. This function does not mutate the cache.
    Any contract violation is a trusted infrastructure failure (RuntimeError).
    """
    if cache is None:
        cache = {}
    if not isinstance(cache, Mapping):
        raise RuntimeError("Pair cache must map game IDs to canonical records")
    try:
        jobs = list(jobs)
    except TypeError as error:
        raise RuntimeError("Pair jobs must be iterable") from error
    identities, records, missing = {}, {}, []
    for job in jobs:
        identity = _identity(job)
        game_id = job["game_id"]
        if game_id in identities:
            raise RuntimeError("Repeated pair game ID")
        if job.keys() != _IDENTITY | {"game_id", "sources"}:
            raise RuntimeError("Malformed pair job fields")
        sources = job["sources"]
        if not isinstance(sources, dict) or sources.keys() != set(identity["players"]):
            raise RuntimeError("Pair job sources do not match its players")
        for source, code in sources.items():
            _source({"source_sha256": source, "code": code})
        identities[game_id] = json.loads(_json(identity))
        if game_id in cache:
            record = cache[game_id]
            cached_identity = _identity(record)
            _outcome(record, record=True)
            if record["game_id"] != game_id or _json(cached_identity) != _json(identity):
                raise RuntimeError("Cached pair game has a different identity")
            records[game_id] = record
        else:
            # Do not let evaluator mutation change the caller's jobs or identities.
            missing.append(json.loads(_json(job)))
    if missing:
        expected = {job["game_id"] for job in missing}
        try:
            results = evaluator.play_pairs(missing, context)
        except InvalidCandidate as error:
            # A batch exception cannot identify which participant failed. Keep
            # private diagnostics, but never charge it to the scheduled candidate.
            failure = RuntimeError("Pair evaluator failed without an attributable player result")
            failure.details = getattr(error, "details", {})
            failure.worker_output = getattr(error, "worker_output", None)
            raise failure from error
        if not isinstance(results, list):
            raise RuntimeError("Pair evaluator must return a list of game results")
        seen = set()
        for result in results:
            if (not isinstance(result, dict) or not isinstance(result.get("game_id"), str)
                    or result["game_id"] not in expected or result["game_id"] in seen):
                raise RuntimeError("Pair results have repeated or unexpected game IDs")
            game_id = result["game_id"]
            outcome = _outcome(result)
            seen.add(game_id)
            records[game_id] = {"game_id": game_id, **identities[game_id], **outcome}
        if seen != expected:
            raise RuntimeError("Pair evaluator did not cover every missing game exactly once")
    return [records[job["game_id"]] for job in jobs]


def source_metrics(records, source):
    """Game-weighted means of a source's observed metrics, never game metadata.

    Validity and opponent eligibility are minima, with missing flags equal to
    one. Other metrics average the games reporting that metric. No appearances
    returns an empty dict; no score, termination or evidence is ever exported.
    """
    values = {}
    flags = {key: 1.0 for key in _FLAGS}
    appearances = 0
    seen = set()
    for record in records:
        identity = _identity(record)
        outcome = _outcome(record, record=True)
        if record["game_id"] in seen:
            raise RuntimeError("Repeated pair record ID")
        seen.add(record["game_id"])
        if source not in identity["players"]:
            continue
        appearances += 1
        metrics = outcome["player_metrics"][identity["players"].index(source)]
        for key in flags:
            flags[key] = min(flags[key], metrics.get(key, 1.0))
        for key, value in metrics.items():
            if key not in _FLAGS:
                values.setdefault(key, []).append(value)
    if not appearances:
        return {}
    # Divide before summing to avoid overflow when finite large metrics repeat.
    return {**{key: math.fsum(value / len(samples) for value in samples)
               for key, samples in values.items()}, **flags}
