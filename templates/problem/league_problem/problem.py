"""League template: evolve move(history) for repeated rock-paper-scissors.

A CPU-only template for two-player league search. Each program plays every
opponent of the round's frozen league; a seeded tremble sometimes replaces a
chosen move, so seeds matter. No strategy beats every other, which is why the
league keeps older champions. Copy this package, then replace the game, worker
and task text with your own.
Run: python -m evolve_harness --problem league_problem.problem:PROBLEM --output runs/league
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from evolve_harness.evaluation.sandbox import SandboxLimits, run_isolated
from evolve_harness.league import LeagueSettings
from evolve_harness.problem import InvalidCandidate, Problem
from evolve_harness.storage.records import digest, save_json

WORKER = Path(__file__).with_name("worker.py")
PAIR_WORKER = Path(__file__).with_name("pair_worker.py")
PAIR_DECISION_SECONDS = 0.1
LIMITS = SandboxLimits(cpu_seconds=30, wall_seconds=60, address_bytes=2 * 1024**3)
MATCH_ROUNDS = 60
TREMBLE = 0.1
BOOTSTRAP = ("def move(history):\n    return 0\n",
             "def move(history):\n    return len(history) % 3\n")
# Held-out final-test panel, never a search opponent.
FINAL_TEST = ("def move(history):\n    return (history[-1][1] + 1) % 3 if history else 1\n",
              "def move(history):\n    return history[-1][1] if history else 2\n",
              "def move(history):\n    counts = [0, 0, 0]\n    for _, theirs in history:\n        counts[theirs] += 1\n"
              "    return (counts.index(max(counts)) + 1) % 3\n")
FINAL_TEST_SEEDS = (900_042, 900_043, 900_044)


def parse(data):
    results = data["results"]
    if (not isinstance(results, list) or any(len(row) != 3 or any(type(n) is not int or n < 0 for n in row)
                                             for row in results) or not 0 <= data["rock_share"] <= 1):
        raise ValueError("Malformed match result")
    return data


def score(results):
    """Laplace-smoothed points rate in (0, 1): a win is 1 point, a draw 1/2."""
    wins, draws, losses = (sum(column) for column in zip(*results))
    return (wins + draws / 2 + 1) / (wins + draws + losses + 2)


def play(code, opponents, seeds):
    payload = {"opponents": list(opponents), "seeds": list(seeds), "rounds": MATCH_ROUNDS, "tremble": TREMBLE}
    return run_isolated(WORKER, code, payload, limits=LIMITS, max_source_bytes=LeagueProblem.max_source_bytes,
                        parse=parse)


class MatchEvaluator:
    """Trusted match scoring against the opponents the harness supplies."""
    def __init__(self, evidence):
        self.evidence = Path(evidence)

    def play_pairs(self, jobs, context):
        """Canonical match wins, with one disposable sandbox per scheduled game.

        Attributed policy faults forfeit. An outer sandbox failure cannot safely
        identify either player and therefore remains an infrastructure failure.
        """
        results = []
        for job in jobs:
            payload = {"job": job, "rounds": MATCH_ROUNDS, "tremble": TREMBLE,
                       "decision_seconds": PAIR_DECISION_SECONDS}
            try:
                result = run_isolated(PAIR_WORKER, job["sources"][job["players"][0]], payload,
                                      limits=LIMITS, max_source_bytes=LeagueProblem.max_source_bytes)
            except InvalidCandidate as error:
                failure = RuntimeError("Pair sandbox failed without an attributable player result")
                failure.details = {"sandbox_failure": error.details, "completed_games": results}
                failure.worker_output = error.worker_output
                raise failure from error
            results.append(result)
        return results

    def evaluate(self, code, seeds, opponents):
        seeds = tuple(seeds)
        if not seeds or len(set(seeds)) != len(seeds) or not opponents:
            raise ValueError("Need distinct seeds and at least one opponent")
        result = play(code, [item["code"] for item in opponents], seeds)
        combined = score(result["results"])
        key = digest(json.dumps({"code": digest(code), "seeds": list(seeds),
                                 "opponents": [item["source_sha256"] for item in opponents]}))
        # Per-opponent results stay in local evidence; only the score and coordinates reach prompts.
        save_json(self.evidence / key / "result.json", {
            "code_sha256": digest(code), "seeds": list(seeds), "combined_score": combined,
            "opponents": [{"source_sha256": item["source_sha256"], "wins_draws_losses": row}
                          for item, row in zip(opponents, result["results"])],
            "opponent_faults": result["opponent_faults"],
        })
        return {"combined_score": combined, "rock_share": result["rock_share"]}, {"evaluation": key}


class LeagueProblem(Problem):
    name = "rps_league"
    entrypoint = "move(history)"
    candidate_noun = "strategy"
    max_source_bytes = 8_000
    archive_dimensions = {"rock_share": 4}
    reference_score = None  # league selection has no fixed reference gate
    reference_label = "none"
    evaluation_timeout = LIMITS.wall_seconds + 60
    league = LeagueSettings()
    supports_rating_league = True

    def describe(self, settings, seeds):
        return {"match_rounds": MATCH_ROUNDS, "tremble": TREMBLE,
                "score": "(wins + draws/2 + 1) / (moves + 2), pooled over league opponents and seeds",
                "final_test": f"{len(FINAL_TEST)} held-out scripted strategies on seeds {list(FINAL_TEST_SEEDS)}"}

    def provenance(self, settings):
        return {"game_sha256": digest(json.dumps([MATCH_ROUNDS, TREMBLE, BOOTSTRAP, FINAL_TEST, FINAL_TEST_SEEDS]))}

    def bootstrap_opponents(self, settings):
        return list(BOOTSTRAP)

    def rating_protocol(self, settings):
        return {"outcome": "match_win_draw_loss", "rounds": MATCH_ROUNDS, "tremble": TREMBLE,
                "decision_seconds": PAIR_DECISION_SECONDS, "sandbox_limits": asdict(LIMITS)}

    def system_message(self, currency):
        objective = ("Rating fitness estimates match-winning strength; a match is won by scoring more points over its rounds."
                     if "Bradley-Terry" in currency else "Higher scores mean more points against this round's league of opponent strategies.")
        return f"""Evolve a deterministic strategy for repeated rock-paper-scissors (0 rock, 1 paper, 2 scissors). {objective}

The program API is move(history) -> 0, 1 or 2. history is a list of [your_move, their_move] pairs from earlier rounds of the current match, oldest first. Each match lasts {MATCH_ROUNDS} rounds. With probability {TREMBLE} a played move is replaced by a random one, and history records the moves actually played.

Opponents are other strategies, mostly evolved in this run; they change between rounds. A win scores 1 point and a draw 1/2. Source must fit within {self.max_source_bytes} UTF-8 bytes. Only the standard library can be imported. No I/O, randomness, introspection of other players, or stored answers.

{currency} The final test is inaccessible."""

    def make_evaluator(self, settings, evidence, *, attempts=None):
        return MatchEvaluator(evidence)

    def assess(self, output, manifest, code):
        if code is None:
            return {"note": "No candidate was selected"}
        try:
            result = play(code, FINAL_TEST, FINAL_TEST_SEEDS)
        except InvalidCandidate as error:
            return {"valid": False, "reason": str(error)}
        return {"valid": True, "combined_score": score(result["results"]),
                "wins_draws_losses": result["results"]}


PROBLEM = LeagueProblem()
