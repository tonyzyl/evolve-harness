"""Search progress, and how much of the in-loop gain survives final selection.

Measurement only: these records change no score, prompt, admission or selection.
"""
from __future__ import annotations

import json
from pathlib import Path

from .records import digest, save_json, timestamp

PROGRESS_FILE = "progress.json"
DEFINITION = ("One row per committed batch: the highest last-known in-loop combined_score in the population, "
              "its source hash and scoring context, and the cumulative provider-reported API cost of this output directory, "
              "which for a continuation includes the inherited ancestor calls.")


def in_loop_scores(programs):
    """Last-known search score per source; migrant copies share a source, so keep the highest."""
    scores = {}
    for program in programs:
        key, score = digest(program.code), program.metrics["combined_score"]
        scores[key] = max(score, scores.get(key, score))
    return scores


def rows(output):
    path = Path(output) / PROGRESS_FILE
    return json.loads(path.read_text())["rows"] if path.exists() else []


def record(output, programs, completed, usage):
    """Write the row for ``completed`` proposals; a batch re-run after a failure replaces its rows."""
    best = max(programs, key=lambda p: (p.metrics["combined_score"], digest(p.code),
                                        p.metrics.get("evaluation_iteration", -1), p.id))
    evaluation = best.metadata.get("evaluation_context", {})
    context = {key: evaluation[key] for key in ("seeds", "proposal_index", "league_key", "league_snapshot_id")
               if key in evaluation}
    # Ratings can change without replaying a source: distinguish the current projection
    # from the seeds/opponents of its last direct evaluation.
    if "rating_context" in best.metadata:
        context["rating_projection"] = dict(best.metadata["rating_context"])
    kept = [row for row in rows(output) if row["completed_proposals"] < completed]
    kept.append({"completed_proposals": completed, "best_score": best.metrics["combined_score"], "best_sha256": digest(best.code),
                 "score_context": context, "fitness_is_stale": best.metrics.get("fitness_is_stale"),
                 "reported_cost_usd": usage["reported_cost_usd"], "cost_status": usage["cost_status"],
                 "recorded_at": timestamp()})
    save_json(Path(output) / PROGRESS_FILE, {"definition": DEFINITION, "rows": kept})


def summary(output, total):
    """Mean of the best-so-far curve over the proposals the ledger covers, and where the curve peaked.

    A proposal's value is the best score recorded at or before it; proposals inside a batch see the
    previous batch's value until the batch commits.
    """
    ledger = rows(output)
    if not ledger:
        return None
    frontier, steps = None, {}
    for row in ledger:
        frontier = row["best_score"] if frontier is None else max(frontier, row["best_score"])
        steps[row["completed_proposals"]] = frontier
    start = ledger[0]["completed_proposals"]
    current, area = steps[start], 0.0
    for proposal in range(start + 1, total + 1):
        current = steps.get(proposal, current)
        area += current
    peak = next(row for row in ledger if steps[row["completed_proposals"]] == frontier)
    mean_peak = area / (total - start) if total > start else None
    return {"file": PROGRESS_FILE, "from_proposal": start, "to_proposal": total,
            "interpretation": "Running peak of last-known search scores; not a common-schedule improvement measure.",
            "peak_score_context": peak.get("score_context"),
            "last_known_peak_auc": mean_peak, "best_so_far_auc": mean_peak,  # compatibility alias
            "best_score": frontier, "proposals_to_best": peak["completed_proposals"],
            "cost_to_best_usd": peak["reported_cost_usd"],
            "reported_cost_usd": ledger[-1]["reported_cost_usd"], "cost_status": ledger[-1]["cost_status"]}


def _gain(value, base):
    return None if value is None or base is None else value - base


def selection_report(candidates, in_loop, seed_hash, seed_final, output, total):
    """Annotate ``candidates`` (best final score first) with in-loop scores and compare them with the seed.

    Retention follows the in-loop leader, the finalist the search ranked first, because the best
    final score is itself chosen on the held-back seeds. ``seed_final`` is the initial program's
    final-selection row, or None when it was not scored.
    """
    for row in candidates:
        row["in_loop_score"] = in_loop.get(row["code_sha256"])
    ledger = rows(output)
    if seed_hash in in_loop:
        seed_in_loop, source = in_loop[seed_hash], "final_population"
    elif ledger and ledger[0]["completed_proposals"] == 0:
        seed_in_loop, source = ledger[0]["best_score"], "initialization"
    else:
        seed_in_loop, source = None, None
    seed_score = seed_final["combined_score"] if seed_final is not None else None
    leader = max((row for row in candidates if row["in_loop_score"] is not None),
                 key=lambda row: (row["in_loop_score"], row["code_sha256"]), default=None)
    best = next((row for row in candidates if row["valid"]), None)
    in_loop_gain = _gain(leader["in_loop_score"] if leader else None, seed_in_loop)
    final_gain = _gain(leader["combined_score"] if leader else None, seed_score)
    retained = final_gain / in_loop_gain if final_gain is not None and in_loop_gain is not None and in_loop_gain > 0 else None
    return {"gain_interpretation": "Compare final scores on the common held-back schedule; in-loop gain and retention are descriptive only.",
            "seed": {"code_sha256": seed_hash, "finalist": any(row["code_sha256"] == seed_hash for row in candidates),
                     "in_loop_score": seed_in_loop, "in_loop_source": source, "final": seed_final},
            "in_loop_leader": None if leader is None else {"code_sha256": leader["code_sha256"],
                                                           "final_rank": candidates.index(leader) + 1},
            "gain_over_seed": {"in_loop": in_loop_gain, "final": final_gain, "retained": retained,
                               "best_final": _gain(best["combined_score"] if best else None, seed_score)},
            "progress": summary(output, total)}
