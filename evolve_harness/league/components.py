"""Independent league choices, with the original modes retained as presets."""
from dataclasses import dataclass


@dataclass(frozen=True)
class LeagueComponents:
    schedule: str = "frozen"
    score: str = "points"
    final_selection: str = "native"

    def __post_init__(self):
        if (self.schedule, self.score) not in (("frozen", "points"), ("frozen", "rating"), ("island", "rating")):
            raise ValueError("Supported league combinations are frozen+points, frozen+rating, and island+rating; "
                             "island+points lacks a common comparison basis")
        if self.final_selection not in ("native", "round-robin"):
            raise ValueError("Unknown final selection method")

    @property
    def needs_pairs(self):
        return self.score == "rating" or self.final_selection == "round-robin"


def preset(mode):
    if mode == "frozen":
        return LeagueComponents()
    if mode == "rating":
        return LeagueComponents("island", "rating", "round-robin")
    raise ValueError(f"Unknown league mode {mode!r}")


def resolve(args):
    defaults = preset(getattr(args, "league_mode", "frozen"))
    return LeagueComponents(getattr(args, "league_schedule", None) or defaults.schedule,
                            getattr(args, "league_score", None) or defaults.score,
                            getattr(args, "final_selection", None) or defaults.final_selection)


def from_manifest(manifest):
    """Old manifests encode complete presets; never rewrite ancestor artifacts."""
    if "league_components" in manifest:
        return LeagueComponents(**manifest["league_components"])
    return preset(manifest.get("league_mode", "frozen"))


def final_budget(calendar, *, islands, maximum, retain, per_island_initialization):
    """Bound the source shortlist and native calls, including a non-finalist baseline when capped."""
    starts = islands if per_island_initialization else 1
    finalists = (islands * maximum if maximum is not None else
                 starts + retain * (calendar.legacy_epochs if calendar.legacy_mode == "round" else 1))
    return finalists, finalists + int(maximum is not None)


def preview(problem, settings, calendar, components, league_settings, *, islands, maximum, population_size,
            retain, top_k, history, final_seeds, reference=False, per_island_initialization=True):
    """Canonical-game upper bounds, without guessing opaque native evaluator work."""
    import math
    from .pairwise import cases_for, games_per_pair

    bootstrap = len(set(problem.bootstrap_opponents(settings)))
    search_cases = ({str(seed): cases_for(problem, settings, [seed]) for seed in calendar.search_seeds()}
                    if components.score == "rating" else {})
    counts = {key: len(cases) for key, cases in search_cases.items()}
    games = {key: games_per_pair(problem, settings, cases) for key, cases in search_cases.items()}
    count = max(games.values(), default=0)
    finalists, native_calls = final_budget(calendar, islands=islands, maximum=maximum, retain=retain,
                                          per_island_initialization=per_island_initialization)
    result = {"counting": "Upper bounds before source/game deduplication; includes declared seat orders (default both). Retries are extra executions.",
              "cases_per_search_seed": counts, "games_per_pair_per_search_seed": games}
    if components.schedule == "island":
        representatives = islands * min(top_k, maximum)
        historical = league_settings.recent_champions + league_settings.older_champions if history else 0
        result.update(entry_games_per_proposal_max=count * max(maximum, bootstrap),
                      local_elite_entry_games_max=count * maximum,
                      within_island_games_per_refresh_max=count * islands * math.comb(maximum, 2),
                      cross_island_games_per_refresh_max=count * math.comb(islands, 2) * min(top_k, maximum)**2,
                      background_games_per_refresh_max=count * representatives
                          * max(historical + league_settings.population_draws, bootstrap),
                      refreshes=(calendar.iterations - 1) // calendar.league_refresh_interval)
    elif components.score == "rating":
        opponents = max(league_settings.recent_champions + league_settings.older_champions
                        + league_settings.population_draws, bootstrap)
        retained = islands * maximum if maximum is not None else population_size + 1
        result.update(entry_games_per_proposal_max=count * opponents,
                      within_island_games_per_refresh_max=0, cross_island_games_per_refresh_max=0,
                      background_games_per_refresh_max=0,
                      retained_refresh_games_max=count * retained * opponents,
                      retained_refresh_events=sum(calendar.needs_rescore(calendar.context(i - 1), calendar.context(i))
                                                  for i in range(1, calendar.iterations + 1)))
    else:
        result["native_search_game_counts"] = "Problem-owned aggregate evaluator; not inferred from rating cases"
    if components.score == "rating":
        result["bootstrap_games_per_initialization_max"] = games_per_pair(problem, settings, cases_for(problem, settings, [42])) * bootstrap
    if components.final_selection == "round-robin":
        finalists += int(reference)
        # The realized (deduplicated) field can be a singleton even when its upper bound is larger.
        finalists = max(finalists, 1 + bootstrap)
        result["final_selection_games_max"] = games_per_pair(problem, settings, cases_for(problem, settings, final_seeds, phase="final")) * math.comb(finalists, 2)
    else:
        result["native_final_evaluations_max"] = native_calls
        result["native_final_game_counts"] = "Problem-owned aggregate evaluator; not inferred from rating cases"
    return result
