"""Held-back round-robin selection, independent of the search schedule/scorer."""
from itertools import combinations

from evolve_harness.storage.records import digest, save_json, sha256
from .pairwise import cases_for, game_jobs, group_pairs, play_groups, source
from .ratings import project_scores
from .scoring import RatingScorer


def round_robin(shortlist, evaluator, problem, settings, seeds, output, attempts, context, *, bootstrap,
                prior_sigma, protocol_id, workers, ordered_map, reference_code=None):
    """Fit held-back games only; never accept a search scorer or its old strengths."""
    candidates = dict(shortlist)
    participants = dict(candidates)
    reference = digest(reference_code) if reference_code is not None else None
    if reference is not None:
        participants[reference] = reference_code
    support = {}
    if len(participants) < 2:
        support = {digest(code): code for code in bootstrap if digest(code) not in participants}
        participants.update(support)
    if len(participants) < 2:
        raise RuntimeError("Final rating selection needs a distinct comparison source")
    cases = cases_for(problem, settings, seeds, phase="final")
    jobs = game_jobs(combinations([source(code) for code in participants.values()], 2), cases, protocol_id,
                     problem=problem, settings=settings)
    fresh = RatingScorer(prior_sigma, protocol_id)
    bundle, invocation_ids = play_groups(group_pairs(jobs), evaluator, {**context, "phase": "rating_final"},
                                        attempts, ordered_map, workers)
    fresh.ingest(bundle, context, pool=sorted(participants))
    scores = project_scores(fresh.ratings, fresh.pool)
    results = [{"code_sha256": key, **fresh.program_metrics(code),
                "valid": fresh.measures[key].get("valid", 1.0) == 1.0}
               for key, code in candidates.items()]
    results.sort(key=lambda row: (-row["combined_score"], row["code_sha256"]))
    winner = next((row for row in results if row["valid"]), None)
    valid_reference = reference is not None and fresh.measures[reference].get("valid", 1.0) == 1.0
    kind = ("candidate" if winner is not None and (not valid_reference or winner["combined_score"] > scores[reference])
            else "reference" if valid_reference else "none")
    if kind == "candidate":
        (output / "selected_policy.py").write_text(candidates[winner["code_sha256"]])
    else:
        (output / "selected_policy.py").unlink(missing_ok=True)
    state_path = output / "rating" / "final.json"
    save_json(state_path, fresh.state())
    return {"kind": kind, "code_sha256": winner["code_sha256"] if kind == "candidate" else None,
            "combined_score": winner["combined_score"] if kind == "candidate" else scores[reference] if valid_reference else None,
            "reference_label": problem.reference_label if reference else "none", "reference_source_sha256": reference,
            "support_sources": sorted(support), "candidates": results, "outer_evaluated": False,
            "final_selection": "round-robin",
            "rating": {"file": str(state_path.relative_to(output)), "sha256": sha256(state_path),
                       "evaluation_attempts": invocation_ids, "fresh_final_games": len(fresh.games)}}
