"""Proposal-centric OpenEvolve orchestration with independent evaluation clocks.

python -m evolve_harness --problem package.module:PROBLEM --output RUN_DIR [options]
previews the frozen settings without inference; add --run to start billable
evolution, --pause to stop a live run at its next boundary, or --assess for the
one-time final test of a completed run.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys

from evolve_harness.llm.config import DEFAULT_CONFIG, PROFILES
from evolve_harness.problem import load_problem
from evolve_harness.prompting.compact import DEFAULT_DUPLICATE_REGENERATIONS
from evolve_harness.prompting.rationale import DEFAULT_RATIONALE_INCLUSION_PROBABILITY, inclusion_probability
from evolve_harness.storage import resume
from evolve_harness.storage.attempts import DEFAULT_INFRASTRUCTURE_ATTEMPTS
from evolve_harness.storage.records import save_json
from . import elites
from .initialization import REQUEST_ORDERS
from .runner import assess, search

LEAGUE_OPTIONS = {
    "recent_champions": "Most recent champions in each league",
    "older_champions": "Older champions drawn at random into each league",
    "population_draws": "Current population sources outside the league drawn at random",
    "champions_per_round": "Top distinct sources crowned champion at each round boundary, across all islands",
}


def llm_profile(value):
    """A profile YAML path, or the bare name of a bundled profile such as "sol"."""
    path = Path(value)
    return PROFILES / f"{value}.yaml" if not path.suffix and len(path.parts) == 1 else path


def build_parser(problem=None):
    """Harness options plus the problem's own options, whose values become frozen settings."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--problem", required=True, help="Problem instance as package.module:ATTRIBUTE")
    parser.add_argument("--league-mode", choices=("frozen", "rating"), default="frozen",
                        help="Compatibility preset: frozen= frozen/points/native; rating= island/rating/round-robin")
    parser.add_argument("--league-schedule", choices=("frozen", "island"),
                        help="Opponent scheduling; overrides the preset without changing scorer or selector")
    parser.add_argument("--league-score", choices=("points", "rating"),
                        help="Problem-native aggregate points or source-level Bradley-Terry ratings")
    parser.add_argument("--final-selection", choices=("native", "round-robin"),
                        help="Independent final selector: problem-native frozen pool, or fresh pairwise rating tournament")
    parser.add_argument("--rating-top-k", type=int, default=2, help="Representatives per island with the island schedule (default 2)")
    parser.add_argument("--rating-prior-sigma", type=float, default=2.0,
                        help="Symmetric Bradley-Terry Gaussian prior standard deviation (default 2)")
    parser.add_argument("--rating-history", action=argparse.BooleanOptionalAction, default=True,
                        help="Include historical champions in island stages; population draws remain (default enabled)")
    parser.add_argument("--iterations", type=int, help="Total proposal slots; use explicit independent scheduling controls")
    parser.add_argument("--validation-seed-interval", type=int,
                        help="Proposals sharing validation seeds (with --iterations; default 1)")
    parser.add_argument("--rescore-on", choices=("none", "validation", "league", "both"),
                        help="Retained-program evaluation trigger (default none); rating fits always consume new games")
    parser.add_argument("--league-refresh-interval", type=int,
                        help="Proposals per frozen snapshot or rating tournament; required for explicit league schedules")
    parser.add_argument("--archive-ties", choices=("incumbent", "source"),
                        help="Archive tie rule, independent of schedule (explicit default incumbent; legacy defaults preserved)")
    parser.add_argument("--epochs", type=int, default=2,
                        help="Legacy budget/schedule grouping; use --iterations for independent controls")
    parser.add_argument("--iterations-per-epoch", type=int, default=3,
                        help="Proposals per common-seed round; in IID mode only multiplies --epochs to set the total budget")
    parser.add_argument("--validation-mode", choices=("round", "iid"), default="round",
                        help="round: rotate seeds and re-score retained programs; iid: fresh seed per proposal, no re-scoring, independent draws within parallel batches")
    parser.add_argument("--final-repetitions", type=int, default=3,
                        help="Validation seeds in the final common-schedule selection (default 3)")
    parser.add_argument("--num-islands", type=int, default=2,
                        help="Round-robin proposal islands (default 2)")
    parser.add_argument("--parallel-proposals", type=int, default=1,
                        help="Proposals evaluated at once, on distinct islands (default 1: strictly sequential); "
                             "also bounds concurrent refresh and final-selection evaluations")
    parser.add_argument("--population-size", type=int, default=24,
                        help="Total live population capacity, not a per-island quota (default 24)")
    parser.add_argument("--max-elites-per-island", type=int,
                        help="Per-island distinct-code elite/archive and final-candidate cap; island schedule defaults to ceil(12/islands)")
    parser.add_argument("--refresh-elites-per-island", type=int,
                        help="Refresh top last-known elites per island; others retain eligible, marked stale fitness")
    parser.add_argument("--retain", type=int, default=4,
                        help="Uncapped-archive shortlist leaders at finish (and each legacy round); does not truncate the live population")
    parser.add_argument("--initialization-attempts", type=int, default=3,
                        help="Maximum LM-generated initialization/repair attempts before aborting")
    parser.add_argument("--infrastructure-attempts", type=int, default=DEFAULT_INFRASTRUCTURE_ATTEMPTS,
                        help="Total evaluator attempts on infrastructure failure, including the initial attempt "
                             "(default 3); candidate faults are not retried")
    parser.add_argument("--duplicate-regenerations", type=int, default=DEFAULT_DUPLICATE_REGENERATIONS,
                        help="Shared allowance for duplicate and (when enabled) parser-rejected single-file replies "
                             "per proposal (default 1; 0 disables corrections); frozen on resume")
    parser.add_argument("--repair-malformed-replies", action=argparse.BooleanOptionalAction, default=True,
                        help="Use the duplicate correction allowance for single-file parser rejections (default on for new campaigns)")
    parser.add_argument("--attach-sibling-feedback", action=argparse.BooleanOptionalAction, default=True,
                        help="Show later siblings all valid observations explicitly published by their evaluator (default on)")
    parser.add_argument("--attach-failed-offspring", action=argparse.BooleanOptionalAction, default=True,
                        help="Show later siblings the direct parent's rejected edits and evaluator reasons (default on for new campaigns)")
    parser.add_argument("--feedback-max-bytes", type=int,
                        help="UTF-8 evaluation-feedback allowance; defaults to the problem's setting (12,000 bytes unless overridden), frozen on resume")
    parser.add_argument("--rationale-inclusion-probability", type=inclusion_probability,
                        default=DEFAULT_RATIONALE_INCLUSION_PROBABILITY,
                        help="One all-or-none draw for inherited design notes per proposal (default 0.5); every response still requests its own note")
    parser.add_argument("--initial-from", type=Path,
                        help="Share a start: re-score a prior run's initialization directory (policy and note); no initialization inference")
    parser.add_argument("--per-island-initialization", action=argparse.BooleanOptionalAction, default=True,
                        help="Each island starts from its own LM-written program, an independent draw of the same request "
                             "(default enabled; the --no- form shares one start); frozen on resume")
    parser.add_argument("--initialization-requests", choices=REQUEST_ORDERS, default="warm-first",
                        help="warm-first: the first island's request goes alone so the others can reuse the provider's "
                             "prompt cache, then the rest go at once (default); sequential: one request at a time")
    parser.add_argument("--llm-config", type=llm_profile, default=DEFAULT_CONFIG,
                        help="OpenRouter/direct OpenAI/Pi subscription profile YAML or bundled profile name (luna, sol, deepseek, codex, ...); "
                             "applies to initialization and every proposal")
    parser.add_argument("--resume-from", type=Path,
                        help="Continue a stopped search in a new output directory; inherit its frozen settings")
    parser.add_argument("--resume-in-place", action="store_true", help="Keep the run directory; publish a new immutable manifest revision")
    parser.add_argument("--resume-checkpoint", type=Path, help="Explicit checkpoint directory for an audited rollback")
    parser.add_argument("--accept-backbone-upgrade", action="store_true",
                        help="Resume an OpenEvolve 0.4.0 checkpoint on 0.4.1 in a new run directory")
    parser.add_argument("--accept-protocol-change", action="store_true", help="Explicitly record changed elite/refresh/final-selection/execution policy")
    parser.add_argument("--accept-code-change", action="append", default=[], metavar="PROVENANCE_PATH",
                        help="Deprecated compatibility option; source changes are recorded without acknowledgement")
    parser.add_argument("--output", type=Path, required=True, help="Run directory (created by --run)")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--run", action="store_true", help="Explicitly start billable LM evolution")
    action.add_argument("--assess", action="store_true", help="Assess the frozen winner once on the problem's final test")
    action.add_argument("--pause", action="store_true", help="Request cooperative pause before the next proposal; no new inference")
    options = {}
    if problem is not None and problem.league is not None:
        league = parser.add_argument_group("league options (frozen per campaign)")
        for name, text in LEAGUE_OPTIONS.items():
            default = getattr(problem.league, name)
            league.add_argument(f"--league-{name.replace('_', '-')}", type=int, default=default,
                                help=f"{text} (default {default})")
    if problem is not None:
        group = parser.add_argument_group(f"{problem.name} problem options")
        problem.add_arguments(group)
        for item in group._group_actions:
            if not item.option_strings:
                raise ValueError("Problem arguments must be --options, not positionals")
            options[item.dest] = item.option_strings[0]
    return parser, options


def _json_value(value):
    return str(value) if isinstance(value, Path) else list(value) if isinstance(value, tuple) else value


def _problem_spec(argv):
    """Pre-parse --problem so its options join the full parser and --help."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--problem")
    return pre.parse_known_args(argv)[0].problem


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    spec = _problem_spec(argv)
    parser, options = build_parser(load_problem(spec) if spec else None)
    args = parser.parse_args(argv)
    args.explicit_options = {value.split("=", 1)[0] for value in argv if value.startswith("--")}
    args.problem_options = options
    args.problem_settings = {key: _json_value(getattr(args, key)) for key in options}
    if args.resume_in_place:
        if not args.resume_from:
            parser.error("--resume-in-place requires --resume-from")
        if args.output.resolve() != args.resume_from.resolve():
            parser.error("In-place output must equal the source run")
    if args.accept_backbone_upgrade and (not args.resume_from or args.resume_in_place):
        parser.error("--accept-backbone-upgrade requires --resume-from into a new output directory")
    if (args.resume_checkpoint or args.accept_protocol_change) and not args.resume_from:
        parser.error("Checkpoint/protocol migration requires --resume-from")
    try:
        if not args.resume_from:
            elites.validate(args.max_elites_per_island, args.refresh_elites_per_island)
    except ValueError as error:
        parser.error(str(error))
    if args.initial_from and (args.resume_from or args.assess):
        parser.error("--initial-from applies only to a fresh --run")
    if "--initialization-requests" in args.explicit_options and (
            args.resume_from or args.assess or args.initial_from or not args.per_island_initialization):
        parser.error("--initialization-requests applies only to LM-written per-island starts in a fresh --run")
    if args.resume_from and args.assess:
        parser.error("--resume-from cannot be combined with final assessment")
    if args.accept_code_change and not args.resume_from:
        parser.error("--accept-code-change requires --resume-from")
    if min(args.epochs, args.iterations_per_epoch, args.retain, args.initialization_attempts,
           args.infrastructure_attempts, args.final_repetitions) < 1:
        parser.error("Counts must be positive")
    if not 1 <= args.num_islands <= args.population_size:
        parser.error("Island count must be positive and no greater than population capacity")
    if args.pause:
        json.loads(resume.manifest_path(args.output).read_text())  # require an existing valid run
        save_json(args.output / "pause_requested.json", {"reason": "Explicit user cooperative pause"})
        print("Pause requested; the running campaign will stop at its next safe boundary")
    elif args.assess:
        assess(args.output)
    else:
        asyncio.run(search(args))
