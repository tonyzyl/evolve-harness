"""Toy problem: evolve features(x) for least-squares regression of a 1-D signal.

A CPU-only template for the evolve_harness Problem contract. Copy this package,
then replace the data, evaluator, task text and sandbox worker with your own.
Run: python -m evolve_harness --problem toy_problem.problem:PROBLEM --output runs/toy
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from evolve_harness.evaluation.sandbox import SandboxLimits, map_records
from evolve_harness.problem import InvalidCandidate, Problem
from evolve_harness.storage.records import digest, save_json

WORKER = Path(__file__).with_name("worker.py")
LIMITS = SandboxLimits(cpu_seconds=60, wall_seconds=120, address_bytes=2 * 1024**3)
MAX_FEATURES = 32
MAX_MAGNITUDE = 1e6
N_SPLITS = 3


def dataset(points):
    """Fixed synthetic data; every fifth point is the final test, never searched."""
    x = np.linspace(-3, 3, points)
    y = np.sin(2 * x) + 0.3 * x**2 + 0.05 * np.random.default_rng(0).standard_normal(points)
    return x, y, np.arange(points) % 5 == 0


def validate(names, X, rows):
    if (not isinstance(names, list) or not 1 <= len(names) <= MAX_FEATURES
            or any(not isinstance(name, str) or not name or len(name) > 64 for name in names)
            or len(set(names)) != len(names) or X.shape != (rows, len(names))
            or not np.isfinite(X).all() or np.max(np.abs(X)) > MAX_MAGNITUDE):
        raise ValueError("Invalid feature matrix or schema")


def fit_predict(X_train, y_train, X_test):
    design = np.column_stack([np.ones(len(X_train)), X_train])
    coefficients, *_ = np.linalg.lstsq(design, y_train, rcond=None)
    return np.column_stack([np.ones(len(X_test)), X_test]) @ coefficients


def splits(rows, seed):
    order = np.random.default_rng(seed).permutation(rows)
    return [(np.setdiff1d(order, part), part) for part in np.array_split(order, N_SPLITS)]


def rmse(y, prediction):
    return float(np.sqrt(np.mean((y - prediction) ** 2)))


class ToyEvaluator:
    """Trusted scoring on development points only; the final test is never loaded here."""
    def __init__(self, x, y, evidence, workers):
        self.x, self.y, self.evidence, self.workers = x, y, Path(evidence), workers
        self.features = {}

    def extract(self, code, x):
        return map_records(WORKER, code, [{"x": float(value)} for value in x], validate=validate,
                           workers=self.workers, chunk_rows=32, limits=LIMITS,
                           max_source_bytes=ToyProblem.max_source_bytes)

    def evaluate(self, code, seeds):
        seeds = tuple(seeds)
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("Need distinct validation repetition seeds")
        code_hash = digest(code)
        if code_hash not in self.features:
            self.features[code_hash] = self.extract(code, self.x)
        names, X = self.features[code_hash]
        candidate, reference, truth = [], [], []
        for seed in seeds:
            for train, validation in splits(len(self.y), seed):
                candidate.append(fit_predict(X[train], self.y[train], X[validation]))
                reference.append(fit_predict(self.x[train, None], self.y[train], self.x[validation, None]))
                truth.append(self.y[validation])
        truth = np.concatenate(truth)
        loss, reference_loss = rmse(truth, np.concatenate(candidate)), rmse(truth, np.concatenate(reference))
        if not np.isfinite(loss):
            raise InvalidCandidate("Features produced a non-finite fit")
        score = 1 / (1 + loss / reference_loss)
        key = digest(json.dumps({"code": code_hash, "seeds": list(seeds)}))
        # Losses stay in local evidence; only the score and coordinates reach prompts.
        save_json(self.evidence / key / "result.json", {
            "code_sha256": code_hash, "seeds": list(seeds), "feature_names": names,
            "rmse": loss, "reference_rmse": reference_loss, "combined_score": score,
        })
        return {"combined_score": score, "feature_count": float(len(names))}, {"evaluation": key}


class ToyProblem(Problem):
    name = "toy"
    entrypoint = "features(x)"
    candidate_noun = "feature program"
    max_source_bytes = 16_000
    archive_dimensions = {"feature_count": 8}
    reference_score = 0.5  # 1 / (1 + 1): the x-only linear model
    reference_label = "x_only"
    evaluation_timeout = 2 * LIMITS.wall_seconds + 60

    def add_arguments(self, parser):
        parser.add_argument("--toy-points", type=int, default=240, help="Synthetic grid size (default 240)")
        parser.add_argument("--toy-workers", type=int, default=2, help="Concurrent sandbox jobs (default 2)")

    def check_settings(self, settings):
        if settings["toy_points"] < 60 or not 1 <= settings["toy_workers"] <= 16:
            raise ValueError("Require --toy-points >= 60 and 1 <= --toy-workers <= 16")

    def describe(self, settings, seeds):
        _, _, test = dataset(settings["toy_points"])
        return {"development_points": int((~test).sum()), "test_indices": np.flatnonzero(test).tolist(),
                "score": f"1 / (1 + RMSE / RMSE_x_only), pooled over {N_SPLITS}-fold splits per seed",
                "model": "ordinary least squares with intercept"}

    def provenance(self, settings):
        x, y, test = dataset(settings["toy_points"])
        return {"data_sha256": digest(json.dumps([x.tolist(), y.tolist(), test.tolist()]))}

    def system_message(self, currency):
        return f"""Evolve a deterministic feature program for least-squares regression of a smooth 1-D signal. Higher scores reward more accurate held-out predictions.

The program API is features(x) -> (list of unique names, list of floats) for one float x. A linear model with intercept is fitted on your features; you cannot change the model, splits or scoring.

Return 1..{MAX_FEATURES} finite features with magnitudes <= {MAX_MAGNITUDE:g}, with the same names for every x. Source must fit within {self.max_source_bytes} UTF-8 bytes. numpy and the standard library can be imported. No I/O, randomness, network or stored answers.

{currency} The final test is inaccessible."""

    def make_evaluator(self, settings, evidence, *, attempts=None):
        x, y, test = dataset(settings["toy_points"])
        return ToyEvaluator(x[~test], y[~test], evidence, settings["toy_workers"])

    def assess(self, output, manifest, code):
        x, y, test = dataset(manifest["problem_settings"]["toy_points"])
        if np.flatnonzero(test).tolist() != manifest["problem_description"]["test_indices"]:
            raise ValueError("Final test split changed")
        reference = rmse(y[test], fit_predict(x[~test, None], y[~test], x[test, None]))
        if code is None:
            return {"test_rmse": reference, "reference_test_rmse": reference, "combined_score": 0.5}
        evaluator = ToyEvaluator(x, y, Path(output) / "outer_evidence", manifest["problem_settings"]["toy_workers"])
        # Separate extraction batches: no test context enters fitting.
        names, X_train = evaluator.extract(code, x[~test])
        test_names, X_test = evaluator.extract(code, x[test])
        if names != test_names:
            raise InvalidCandidate("Final-test feature schema differs")
        loss = rmse(y[test], fit_predict(X_train, y[~test], X_test))
        return {"test_rmse": loss, "reference_test_rmse": reference, "combined_score": 1 / (1 + loss / reference)}


PROBLEM = ToyProblem()
