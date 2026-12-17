"""Regularized Bradley–Terry strengths and fixed-pool expected scores.

Source IDs are opaque identities supplied by the caller. Games are counted as
provided; deduplication and source migration belong to the upstream ledger.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
from numbers import Real

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def _sources(values, name):
    values = list(values)
    try:
        unique = set(values)
    except TypeError as exc:
        raise ValueError(f"{name} must contain hashable source IDs") from exc
    if not values or len(unique) != len(values):
        raise ValueError(f"{name} must be a nonempty collection of unique source IDs")
    return values


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    try:
        value = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def fit_ratings(sources, games, *, prior_sigma=2.0, initial=None):
    """Fit MAP latent strengths with a fixed independent N(0, prior_sigma²) prior.

    Each game has two distinct known ``players`` and a ``score`` of 0, 0.5, or 1
    for player zero. The comparison graph must connect every source, regardless
    of the prior. A lone source without games has strength zero. ``initial`` is
    an optional warm-start mapping; missing sources start at zero, and unused
    keys are ignored. Invalid observations raise ValueError; a failed optimizer
    raises RuntimeError rather than returning provisional ratings.
    """
    sources = _sources(sources, "sources")
    sigma = _finite(prior_sigma, "prior_sigma")
    if sigma <= 0:
        raise ValueError("prior_sigma must be positive")
    if initial is not None and not isinstance(initial, Mapping):
        raise ValueError("initial must be a mapping of source IDs to finite strengths")
    start = np.array([_finite(initial.get(source, 0.0), f"initial[{source!r}]")
                      if initial is not None else 0.0 for source in sources])
    indices = {source: index for index, source in enumerate(sources)}
    neighbors = [set() for _ in sources]
    left, right, scores = [], [], []
    for row, game in enumerate(games):
        if not isinstance(game, Mapping):
            raise ValueError(f"Game {row} must be a mapping with players and score")
        players = game.get("players")
        if not isinstance(players, (list, tuple)) or len(players) != 2:
            raise ValueError(f"Game {row} must have exactly two players")
        try:
            first, second = (indices[player] for player in players)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Game {row} references an unknown source ID") from exc
        if first == second:
            raise ValueError(f"Game {row} must have distinct players")
        score = _finite(game.get("score"), f"Game {row} score")
        if score not in (0.0, 0.5, 1.0):
            raise ValueError(f"Game {row} score must be 0, 0.5, or 1")
        left.append(first)
        right.append(second)
        scores.append(score)
        neighbors[first].add(second)
        neighbors[second].add(first)

    seen, pending = {0}, [0]
    while pending:
        for neighbor in neighbors[pending.pop()] - seen:
            seen.add(neighbor)
            pending.append(neighbor)
    if len(seen) != len(sources):
        raise ValueError("Comparison graph must be connected and cover every source")
    if len(sources) == 1:
        return {sources[0]: 0.0}

    left, right = np.array(left), np.array(right)
    scores = np.array(scores)

    def objective(strengths):
        difference = strengths[left] - strengths[right]
        scaled = strengths / sigma
        loss = np.sum(scores * np.logaddexp(0.0, -difference)
                      + (1.0 - scores) * np.logaddexp(0.0, difference))
        loss += 0.5 * np.dot(scaled, scaled)
        residual = expit(difference) - scores
        gradient = scaled / sigma
        np.add.at(gradient, left, residual)
        np.add.at(gradient, right, -residual)
        return loss, gradient

    result = minimize(objective, start, jac=True, method="L-BFGS-B",
                      options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 1000})
    if (not result.success or not np.isfinite(result.fun)
            or not np.all(np.isfinite(result.x)) or not np.all(np.isfinite(result.jac))):
        raise RuntimeError(f"Bradley–Terry fitting did not converge: {result.message}")
    return {source: float(strength) for source, strength in zip(sources, result.x)}


def project_scores(ratings, pool):
    """Mean expected score against one nonempty unique pool, for every rating.

    Every player uses the same denominator, including the 0.5 self-comparison
    when present in the pool. Exact logistic expectations lie in (0, 1); endpoint
    rounding/underflow is clipped to the nearest representable interior float
    so even extreme strengths satisfy the backend's positive metric contract.
    """
    if not isinstance(ratings, Mapping):
        raise ValueError("ratings must be a mapping of source IDs to finite strengths")
    pool = _sources(pool, "pool")
    strengths = {source: _finite(value, f"ratings[{source!r}]")
                 for source, value in ratings.items()}
    if any(source not in strengths for source in pool):
        raise ValueError("Every pool source must have a rating")
    opponents = np.array([strengths[source] for source in pool])
    lower, upper = np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0)
    projected = {}
    for source, strength in strengths.items():
        # Infinite differences of finite extreme strengths have well-defined
        # logistic limits, even when subtraction exceeds float range.
        with np.errstate(over="ignore"):
            expected = expit(strength - opponents).mean()
        projected[source] = float(np.clip(expected, lower, upper))
    return projected
