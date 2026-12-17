"""Island opponent scheduling, independent of the retained rating scorer.

The original rating mode is now a preset combining this scheduler, RatingScorer,
and the independently selectable held-back round-robin selector.
"""
from dataclasses import asdict, dataclass
from itertools import combinations, product

from evolve_harness.campaign import elites
from evolve_harness.storage.records import digest
from .frozen import League, eligible
from .pairwise import cases_for, game_jobs, group_pairs, play_groups, source


@dataclass(frozen=True)
class IslandSettings:
    top_k: int = 2
    history: bool = True

    def __post_init__(self):
        if type(self.top_k) is not int or self.top_k < 1:
            raise ValueError("rating_top_k must be a positive integer")


class RatingLeague:
    """Local entry opponents and staged tournaments; does not own rating state."""
    def __init__(self, options, league_settings, bootstrap, state=None):
        self.options = options
        self.bootstrap = list(dict.fromkeys(bootstrap))
        state = state or {}
        if state and any(state["settings"][key] != value for key, value in asdict(options).items()):
            raise ValueError("Island schedule settings changed on continuation")
        self.history = League(league_settings, bootstrap, state.get("history"))
        self.stages = dict(state.get("stages", {}))

    def state(self):
        return {"settings": asdict(self.options), "history": self.history.state(), "stages": self.stages}

    def opponents(self, scorer, database, island, maximum, *, preserve_ties=False):
        self.history.observe(database.programs.values() if database is not None else (), source_status=scorer.source_status())
        if database is not None:
            candidates = [p for p in elites.per_island(database, maximum, preserve_ties=preserve_ties)[island]
                          if eligible(p) and self.history.source_eligible(digest(p.code))]
            if candidates:
                return [source(p.code) for p in candidates]
            candidates = elites.ranked(p for p in database.programs.values()
                                      if eligible(p) and self.history.source_eligible(digest(p.code)))
            if candidates:
                return [source(candidates[0].code)]
        available = [code for code in self.bootstrap if self.history.source_eligible(digest(code))]
        if not available:
            raise RuntimeError("No eligible rating opponents remain")
        return [source(code) for code in available]

    def refresh(self, scorer, database, evaluator, problem, settings, context, attempts, *, maximum,
                workers, ordered_map, rebuild, preserve_ties):
        key = context["league_key"]
        if key in self.stages:
            return
        cases = cases_for(problem, settings, context["seeds"])
        self.history.observe(database.programs.values(), source_status=scorer.source_status())
        slates = [[p for p in island if eligible(p) and self.history.source_eligible(digest(p.code))]
                  for island in elites.per_island(database, maximum, preserve_ties=preserve_ties)]
        local = [game_jobs(combinations([source(p.code) for p in island], 2), cases, scorer.protocol_id,
                           problem=problem, settings=settings)
                 for island in slates]
        within, within_attempts = play_groups(local, evaluator, {**context, "phase": "rating_local"},
                                             attempts, ordered_map, workers, cache=scorer.games)
        if any(metrics.get("valid", 1.0) != 1.0 for row in within["games"] for metrics in row["player_metrics"]):
            raise RuntimeError("Previously accepted tournament source became structurally invalid")
        if within["games"]:
            scorer.ingest(within, context)
            scorer.update_population(database, rebuild, maximum, preserve_ties)
        representatives = [elites.ranked(p for p in island if eligible(p))[:self.options.top_k] for island in slates]
        live = {digest(p.code): p for island in representatives for p in island}
        if not live:
            raise RuntimeError("No eligible cross-island representatives remain")
        population = [p for p in database.programs.values() if digest(p.code) not in live]
        self.history.freeze(key, population, 42 + int(key), include_champions=self.options.history,
                            source_status=scorer.source_status())
        backgrounds = [source(self.history.sources[item["source_sha256"]])
                       for item in self.history.snapshots[key]["entries"]
                       if item["source_sha256"] not in live]
        pairs = [(source(left.code), source(right.code))
                 for a, b in combinations(representatives, 2) for left, right in product(a, b)]
        pairs += [(source(p.code), background) for p in live.values() for background in backgrounds]
        cross = game_jobs(pairs, cases, scorer.protocol_id, problem=problem, settings=settings)
        predictions = scorer.predictions(cross)
        played, cross_attempts = play_groups(group_pairs(cross), evaluator, {**context, "phase": "rating_cross"},
                                            attempts, ordered_map, workers, cache=scorer.games)
        if any(metrics.get("valid", 1.0) != 1.0 for row in played["games"] for metrics in row["player_metrics"]):
            raise RuntimeError("Previously accepted tournament source became structurally invalid")
        pool = sorted(set(live) | {item["source_sha256"] for item in backgrounds})
        scorer.ingest(played, context, pool=pool)
        scorer.update_population(database, rebuild, maximum, preserve_ties)
        self.history.crown(int(key), live.values(), source_status=scorer.source_status())
        self.stages[key] = {"context": dict(context), "representatives": [list(dict.fromkeys(digest(p.code) for p in island))
                                                                 for island in representatives],
                            "pool": pool, "rating_revision": scorer.revision,
                            "local_games": sorted({job["game_id"] for jobs in local for job in jobs}),
                            "cross_games": [job["game_id"] for job in cross],
                            "new_games": [row["game_id"] for row in [*within["games"], *played["games"]]],
                            "pre_cross_predictions": predictions,
                            "evaluation_attempts": [*within_attempts, *cross_attempts]}
