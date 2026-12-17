"""Schedule-independent source ratings and ordered population finalization.

The scheduler supplies opponents/pools. This module owns the retained game graph,
Bradley-Terry fitting and fitness projection, not champion or match selection.
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path

from evolve_harness.campaign import elites
from evolve_harness.problem import InvalidCandidate
from evolve_harness.storage.records import digest, save_json, sha256
from .frozen import eligible_metrics
from .pairwise import cases_for, game_jobs, identity, play_games, source, source_metrics
from .ratings import fit_ratings, project_scores

CURRENCY = (
    "Fitness is a Bradley-Terry expected match score against a common rated pool, not an absolute win rate. "
    "All live fitness values use the same rating revision. New games can change an old program's inferred "
    "fitness without replaying it. rating_revision identifies that fit; fitness_epoch is the last directly "
    "played validation sample, and rating_games counts distinct direct games. fitness_is_stale=0 means "
    "the rating is current, not that its games are fresh. Opponent membership and the comparison pool "
    "follow the selected league schedule; frozen membership does not freeze ratings. Scores across "
    "revisions are not a stationary learning curve."
)


class EntryEvaluator:
    """Read-only worker view. A provisional bridge score never reaches admission."""
    def __init__(self, evaluator, problem, settings, snapshot, opponents, context):
        self.evaluator, self.problem, self.settings = evaluator, problem, settings
        self.snapshot, self.opponents, self.context = snapshot, opponents, context
        self.last_result = None

    def evaluate(self, code, seeds):
        if self.problem.max_source_bytes is not None and len(code.encode("utf-8")) > self.problem.max_source_bytes:
            raise InvalidCandidate(f"Candidate source exceeds {self.problem.max_source_bytes} bytes")
        candidate = source(code)
        cases = cases_for(self.problem, self.settings, seeds)
        jobs = game_jobs(((candidate, opponent) for opponent in self.opponents), cases,
                         self.snapshot["protocol_id"], problem=self.problem, settings=self.settings)
        records = play_games(self.evaluator, jobs, self.context, self.snapshot["games"])
        key = candidate["source_sha256"]
        metrics = source_metrics(records, key) or self.snapshot["measures"].get(key, {})
        if not metrics:
            raise InvalidCandidate("No distinct opponent was available to validate this source")
        if metrics.get("valid", 1.0) != 1.0:
            raise InvalidCandidate("Pair evaluator rejected candidate source", details={"games": records})
        for opponent in self.opponents:
            if source_metrics(records, opponent["source_sha256"]).get("valid", 1.0) != 1.0:
                raise RuntimeError("Previously accepted pair opponent became invalid")
        self.last_result = {"sources": {item["source_sha256"]: item["code"]
                                       for item in [candidate, *self.opponents]}, "games": records}
        return {**metrics, "combined_score": 0.5, "rating_pending": 1.0}, {"rating": self.last_result}


def worker_entry(evaluator, problem, settings, reference, context):
    path = Path(reference["file"])
    if sha256(path) != reference["sha256"]:
        raise RuntimeError("Rating scheduling snapshot changed")
    snapshot = json.loads(path.read_text())
    opponents = [source(snapshot["sources"][key]) for key in reference["opponents"]]
    return EntryEvaluator(evaluator, problem, settings, snapshot, opponents, context)


class RatingScorer:
    def __init__(self, prior_sigma, protocol_id, state=None):
        if not math.isfinite(prior_sigma) or prior_sigma <= 0:
            raise ValueError("rating_prior_sigma must be finite and positive")
        self.prior_sigma, self.protocol_id = prior_sigma, protocol_id
        state = state or {}
        # Legacy island checkpoints embedded scoring and scheduling in one object.
        if state and (state["protocol_id"] != protocol_id or state["settings"]["prior_sigma"] != prior_sigma):
            raise ValueError("Rating protocol/settings changed on continuation")
        self.sources = dict(state.get("sources", {}))
        self.games = dict(state.get("games", {}))
        self.measures = dict(state.get("measures", {}))
        self.last_played = dict(state.get("last_played", {}))
        self.ratings = dict(state.get("ratings", {}))
        self.pool = list(state.get("pool", []))
        self.revision = state.get("revision", 0)

    def state(self):
        return {"settings": {"prior_sigma": self.prior_sigma}, "protocol_id": self.protocol_id,
                "sources": self.sources, "games": self.games, "measures": self.measures,
                "last_played": self.last_played, "ratings": self.ratings, "pool": self.pool,
                "revision": self.revision}

    def source_status(self):
        """Latest direct health observations, including evicted and bootstrap sources."""
        return {key: {"iteration": self.last_played[key].get("proposal_index", -1),
                      "eligible": eligible_metrics(metrics)} for key, metrics in self.measures.items()}

    def entry(self, evaluator, problem, settings, context, opponents):
        return EntryEvaluator(evaluator, problem, settings, self.state(), opponents, context)

    def publish(self, directory):
        payload = self.state()
        path = Path(directory) / f"{identity(payload)}.json"
        if not path.exists():
            save_json(path, payload)
        elif json.loads(path.read_text()) != payload:
            raise RuntimeError("Rating snapshot collision")
        return {"file": str(path), "sha256": sha256(path)}

    def ingest(self, bundle, context, *, pool=None):
        sources = {**self.sources, **bundle["sources"]}
        if any(digest(code) != key for key, code in sources.items()):
            raise RuntimeError("Rating source identity mismatch")
        records = bundle["games"]
        jobs = [{**{key: row[key] for key in ("game_id", "players", "case", "protocol_id")},
                 "sources": {key: sources[key] for key in row["players"]}} for row in records]
        play_games(None, jobs, context, {row["game_id"]: row for row in records})
        games = dict(self.games)
        new = []
        for row in records:
            if row["protocol_id"] != self.protocol_id:
                raise RuntimeError("Game belongs to another rating protocol")
            old = games.get(row["game_id"])
            if old is not None:
                if any(old[field] != row[field] for field in ("score", "termination", "player_metrics")):
                    raise RuntimeError("Duplicate game identity produced conflicting outcomes")
            else:
                games[row["game_id"]] = row
                new.append(row)
        played = {key for row in new for key in row["players"]}
        nodes = sorted({key for row in games.values() for key in row["players"]})
        if not nodes:
            raise RuntimeError("Rating scorer has no scored comparison games")
        ratings = (fit_ratings(nodes, [games[key] for key in sorted(games)],
                               prior_sigma=self.prior_sigma, initial=self.ratings)
                   if new else dict(self.ratings))
        comparison = list(dict.fromkeys(pool if pool is not None else self.pool or nodes))
        project_scores(ratings, comparison)
        measures = dict(self.measures)
        for key in played:
            measures[key] = source_metrics(records, key)
        self.sources = {key: sources[key] for key in nodes}
        self.games, self.ratings, self.measures = games, ratings, measures
        self.last_played.update({key: dict(context) for key in played})
        if new or comparison != self.pool:
            self.revision += 1
        self.pool = comparison
        return [row["game_id"] for row in new]

    def set_pool(self, pool):
        """Reproject an already connected graph; changing a pool plays no games."""
        pool = sorted(set(pool))
        project_scores(self.ratings, pool)
        if pool != self.pool:
            self.pool = pool
            self.revision += 1

    def predictions(self, jobs):
        return {job["game_id"]: project_scores(self.ratings, [job["players"][1]])[job["players"][0]]
                for job in jobs if job["game_id"] not in self.games
                and all(player in self.ratings for player in job["players"])}

    def program_metrics(self, code, *, scores=None, counts=None):
        key = digest(code)
        scores = project_scores(self.ratings, self.pool) if scores is None else scores
        count = sum(key in row["players"] for row in self.games.values()) if counts is None else counts[key]
        last = self.last_played[key]
        return {**self.measures[key], "combined_score": scores[key],
                "rating_revision": float(self.revision), "rating_games": float(count),
                "fitness_epoch": float(last.get("sample_index", -1)), "fitness_is_stale": 0.0,
                "evaluation_iteration": last.get("proposal_index", 0)}

    def update_program(self, program, *, scores=None, counts=None):
        key = digest(program.code)
        program.metrics = self.program_metrics(program.code, scores=scores, counts=counts)
        program.metadata.update(evaluation_context=dict(self.last_played[key]),
                                validation_seeds=list(self.last_played[key]["seeds"]),
                                rating_context={"revision": self.revision, "pool_id": identity(self.pool)})

    def update_population(self, database, rebuild, maximum, preserve_ties):
        scores = project_scores(self.ratings, self.pool)
        counts = Counter(key for row in self.games.values() for key in row["players"])
        for program in database.programs.values():
            self.update_program(program, scores=scores, counts=counts)
        rebuild(database, preserve_ties=preserve_ties)
        if maximum is not None:
            elites.rebuild_archive(database, maximum, preserve_ties=preserve_ties)

    def prepare_child(self, iteration, child, artifacts, *, database, attempts, rebuild, maximum, preserve_ties):
        if child.metrics.get("valid") == 0.0:
            return
        attempt = artifacts.get("evaluation_attempt", "")
        directory = Path(attempts) / attempt
        if not attempt or directory.parent != Path(attempts) or not directory.is_dir():
            raise RuntimeError("Missing rating invocation evidence")
        request = json.loads((directory / "request.json").read_text())
        outcome = json.loads((directory / "outcome.json").read_text())
        if (request["code_sha256"] != digest(child.code) or outcome["status"] != "complete"
                or request["context"]["proposal_index"] != iteration):
            raise RuntimeError("Rating invocation does not match the completed proposal")
        self.ingest(outcome["result"]["details"]["rating"], request["context"])
        self.update_population(database, rebuild, maximum, preserve_ties)
        self.update_program(child)
