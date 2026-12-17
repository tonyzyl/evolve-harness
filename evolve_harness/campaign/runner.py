"""Proposal-centric OpenEvolve orchestration with independent evaluation clocks."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext, suppress
from copy import copy
from dataclasses import asdict, fields, replace
from functools import partial
from itertools import product
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import uuid

import numpy as np
import openevolve
from openevolve import OpenEvolve
from openevolve.database import Program, ProgramDatabase

from evolve_harness.evaluation import callback
from evolve_harness.league import FINAL, League, LeagueEvaluator, LeagueSettings, components as league_components
from evolve_harness.league.pairwise import cases_for, game_jobs, group_pairs, identity, play_groups, source
from evolve_harness.llm.accounting import USAGE_DIRECTORY, write_usage_summary
from evolve_harness.llm.config import DEFAULT_CONFIG, PROFILE_FILE, describe_llm_config, load_llm_config, profile_bytes
from evolve_harness.problem import InvalidCandidate, load_problem
from evolve_harness.prompting.compact import (
    CompactPromptSampler, DEFAULT_DUPLICATE_REGENERATIONS, FEEDBACK_MAX_BYTES, LEGACY_FEEDBACK_BYTES,
    duplicate_regenerations as validate_duplicate_regenerations, feedback_artifacts, feedback_limit,
)
from evolve_harness.prompting.offspring_notes import LIMITS as OFFSPRING_NOTE_LIMITS, OffspringNotes, SiblingFeedback
from evolve_harness.prompting.rationale import DEFAULT_RATIONALE_INCLUSION_PROBABILITY, inclusion_probability
from evolve_harness.storage import progress, resume
from evolve_harness.storage.attempts import (
    DEFAULT_INFRASTRUCTURE_ATTEMPTS, RecordedEvaluator, infrastructure_attempts as validate_infrastructure_attempts,
    retry_call, score_violation,
)
from evolve_harness.storage.journal import controller_logs, record_generations
from evolve_harness.storage.records import digest, record_failure, save_json, sha256
from . import elites, schedule
from .batch import PauseRequested, ordered_map, run_batch
from .initialization import Start, initialize, reuse as reuse_initialization

HERE = Path(__file__).resolve().parents[1]  # package root for assets and source provenance
TEMPLATES = HERE / "templates"
# Backend modules this fork changes; hashed with harness and problem sources.
BACKEND_FILES = ("config.py", "controller.py", "database.py", "llm/base.py", "llm/ensemble.py", "llm/openai.py",
                 "population.py", "process_parallel.py", "prompt/sampler.py", "utils/code_utils.py")


def admit_valid(snapshot, program, island):
    """Reject failed evaluations, including upstream exception fallback metrics."""
    return bool(program.metrics.get("valid") == 1.0 and score_violation(program.metrics) is None)


def admit_evaluated(snapshot, program, island):
    """Only explicit candidate invalidity is a normal rejection; fail closed otherwise."""
    metrics = program.metrics
    if not ({"error", "timeout"} & metrics.keys()):
        if metrics.get("valid") == 0.0 and metrics.get("combined_score") == 0.0:
            return False
        if admit_valid(snapshot, program, island):
            return True
    # The backend marks strategy exceptions and propagates them to our runner.
    raise RuntimeError("Trusted evaluator returned a timeout, error, or malformed metrics")


def currency(*, partial_refresh=False, league=False, iid=False):
    """Score-comparability sentence each problem places in its system message."""
    if iid:
        return ("Each proposal is evaluated on a fresh validation seed, assuming IID instances from the same problem distribution. "
                "Retained fitness and feedback are not re-scored. Scores are noisy estimates, not paired improvements. "
                "fitness_epoch identifies the original draw (0 for initialization); fitness_is_stale stays 0 because the objective has not changed.")
    text = ("Scores are last-known fitness and may come from different validation schedules. "
            "fitness_epoch identifies the evaluation round; fitness_is_stale=1 marks an older round. "
            "Stale programs remain eligible; score differences across rounds are not paired improvements."
            if partial_refresh else "All displayed candidates are evaluated on the current common validation schedule. Prior epoch scores are not comparable.")
    if league:
        text += " Each round also plays a newly frozen league of opponents, so fitness is relative to that round's league."
    return text


def advance_league(league, database, previous_key, key, draw_seed, *, source_status=None):
    """Crown programs scored against the closing snapshot, independent of their seeds."""
    league.observe(database.programs.values(), source_status=source_status)
    snapshot_id = league.snapshots[str(previous_key)]["snapshot_id"]
    league.crown(int(previous_key), [p for p in database.programs.values()
                 if p.metadata.get("evaluation_context", {}).get("league_snapshot_id") == snapshot_id])
    league.freeze(key, database.programs.values(), draw_seed)


def mark_score_context(database, current, calendar):
    """Draw provenance is separate from objective drift; never change stored fitness."""
    for program in database.programs.values():
        context = program.metadata["evaluation_context"]
        program.metrics["fitness_epoch"] = context["sample_index"]  # legacy public label
        changed = context.get("league_snapshot_id") != current.get("league_snapshot_id")
        if calendar.rescore_on in ("validation", "both"):
            changed |= context["seeds"] != current["seeds"]
        program.metrics["fitness_is_stale"] = float(changed)


def provenance(problem):
    backend = Path(openevolve.__file__).resolve().parent
    files = {}
    for directory, children, names in os.walk(HERE):
        children[:] = sorted(name for name in children if name not in {"__pycache__", "node_modules"})
        for name in sorted(names):
            path = Path(directory) / name
            if path.suffix in (".py", ".txt", ".mjs") or name in {"package.json", "package-lock.json"}:
                files[f"evolve_harness/{path.relative_to(HERE)}"] = path
    files.update({f"openevolve/{name}": backend / name for name in BACKEND_FILES})
    files.update(problem.source_files())
    return {key: sha256(path) for key, path in sorted(files.items())}


def sequential_island(context):
    """Visit islands round-robin using global proposal IDs, including invalid slots."""
    return (context.iteration - 1) % len(context.islands)


def _rewrite_probability(config, problem):
    """Resolve the native profile's proposal mode; never silently replace a problem's custom template."""
    if config.prompt.programs_as_changes_description:
        raise ValueError("Compact harness prompts do not support programs_as_changes_description")
    probability = config.full_rewrite_probability if config.diff_based_evolution else 1.0
    if probability and problem.template_dir and not (Path(problem.template_dir) / "mixed_user.txt").is_file():
        raise ValueError("Rewrites with a custom template_dir require a mode-neutral mixed_user.txt; "
                         "copy evolve_harness/templates/mixed_user.txt to get started")
    return probability


def make_config(seed, *, problem, generation_directory=None, usage_directory=None, session_id=None,
                llm_config=DEFAULT_CONFIG, num_islands=2, population_size=24,
                max_elites_per_island=None, refresh_elites_per_island=None, validation_mode="round", score_currency=None,
                rationale_inclusion_probability=DEFAULT_RATIONALE_INCLUSION_PROBABILITY,
                infrastructure_attempts=DEFAULT_INFRASTRUCTURE_ATTEMPTS, feedback_max_bytes=None,
                duplicate_regenerations=DEFAULT_DUPLICATE_REGENERATIONS, repair_malformed_replies=True,
                workspace=None, legacy_authoring=False, workspace_router_replay=True):
    infrastructure_attempts = validate_infrastructure_attempts(infrastructure_attempts)
    duplicate_regenerations = validate_duplicate_regenerations(duplicate_regenerations)
    feedback_max_bytes = feedback_limit(problem.feedback_max_bytes if feedback_max_bytes is None else feedback_max_bytes)
    rationale_inclusion_probability = inclusion_probability(rationale_inclusion_probability)
    if not 1 <= num_islands <= population_size:
        raise ValueError("Island count must be positive and no greater than population capacity")
    elites.validate(max_elites_per_island, refresh_elites_per_island)
    config = load_llm_config(llm_config, usage_directory=usage_directory, session_id=session_id)
    config.random_seed = seed
    config.language = "python"
    config.prompt.system_message = problem.system_message(score_currency or currency(
        partial_refresh=max_elites_per_island is not None, league=problem.league is not None, iid=validation_mode == "iid"))
    config.prompt.template_dir = str(problem.template_dir or TEMPLATES)
    config.prompt.init_sampler = partial(CompactPromptSampler, seed=seed, source_limit_bytes=problem.max_source_bytes,
                                        mixed_layout=_rewrite_probability(config, problem) > 0,
                                        archive_dimensions=tuple(problem.archive_dimensions),
                                        rationale_inclusion_probability=rationale_inclusion_probability,
                                        feedback_max_bytes=feedback_max_bytes, legacy=legacy_authoring)
    config.prompt.use_template_stochasticity = False
    config.llm.update_model_params({"system_message": config.prompt.system_message})
    config.enforce_evolve_blocks = False  # the whole module may evolve; the evaluator's isolation is the boundary
    config.max_code_length = problem.max_source_bytes if legacy_authoring else None
    config.max_code_bytes = None if legacy_authoring else problem.max_source_bytes
    # A child identical to an existing program is never evaluated: the model is asked again
    # in the same conversation this many times, then the proposal is spent.
    config.duplicate_regenerations = duplicate_regenerations
    config.repair_malformed_replies = repair_malformed_replies and workspace is None
    # A non-None child-task limit makes ProcessPoolExecutor use spawn on Python
    # 3.12. Forking after the parent has initialized CUDA is unsafe.
    config.max_tasks_per_child = 16
    # A dead worker or failed submission stops the campaign instead of silently consuming the slot.
    config.raise_on_iteration_failure = True
    config.evaluator.parallel_evaluations = 1
    config.evaluator.cascade_evaluation = False
    config.evaluator.use_llm_feedback = False
    # Corrections share one reply allowance; provider attempts are a separate layer. Keep
    # the duplicate-only envelope for frozen campaigns, including its original timing policy.
    generation_seconds = ((config.llm.retries + 1) * config.llm.timeout if not config.repair_malformed_replies else
                          max((m.retries + 1) * m.timeout + m.retries * m.retry_delay for m in config.llm.models))
    config.evaluator.timeout = (infrastructure_attempts * problem.evaluation_timeout
                                + (duplicate_regenerations + 1) * generation_seconds)
    config.evaluator.max_retries = 0
    config.database.population_size = population_size
    config.database.archive_size = num_islands * max_elites_per_island if max_elites_per_island else 12
    # Explicit bins avoid archive-size-derived resolution.
    config.database.feature_bins = dict(problem.archive_dimensions)
    config.database.num_islands = num_islands
    config.database.migration_interval = 10
    config.database.feature_dimensions = list(problem.archive_dimensions)
    config.database.embedding_model = None
    config.evolution_trace.enabled = True
    config.evolution_trace.include_code = True
    config.checkpoint_interval = 5
    if workspace is not None:
        from evolve_harness.llm.openai import DirectOpenAILLM
        from evolve_harness.llm.openrouter import OpenRouterLLM
        from evolve_harness.workspace.sampler import WorkspaceSampler
        for model in config.llm.models:
            if isinstance(model.init_client, partial):
                if model.init_client.func is DirectOpenAILLM:
                    model.init_client = partial(model.init_client, workspace_responses=True)
                elif model.init_client.func is OpenRouterLLM and workspace_router_replay:
                    model.init_client = partial(model.init_client, workspace_replay=True)
        config.language = "json"
        config.prompt.init_sampler = partial(WorkspaceSampler, spec=workspace, limit=problem.max_source_bytes,
                                             directory=str(generation_directory) if generation_directory else None)
        # The evaluator still has a deadline. Unbounded tool batches have no finite generation deadline.
        config.evaluator.derive_result_timeout = legacy_authoring
        config.evaluator.timeout = infrastructure_attempts * problem.evaluation_timeout
        if legacy_authoring:
            model_deadline = max((m.retries + 1) * m.timeout + m.retries * m.retry_delay for m in config.llm.models)
            config.evaluator.timeout += workspace.max_turns * (model_deadline + 4 * (workspace.shell_seconds + 2))
    if generation_directory is not None:
        record_generations(config, generation_directory)
    return config


def score_final_candidate(evaluator, code_hash, code, seeds, output):
    """Reject explicit candidate faults, retaining private diagnostics; propagate infrastructure faults."""
    try:
        metrics, details = evaluator.evaluate(code, seeds)
        candidate = Program(id=code_hash, code=code, metrics={"valid": 1.0, **metrics})
        if not admit_valid(None, candidate, None):
            raise RuntimeError("Trusted final evaluator returned malformed metrics")
    except Exception as error:
        directory = output / "final_selection" / code_hash / "failure"
        record_failure(directory, error)
        if not isinstance(error, InvalidCandidate):
            raise
        return {"code_sha256": code_hash, "valid": False, "combined_score": 0.0,
                "evaluation": None, "evaluation_attempt": getattr(error, "evaluation_attempt", None),
                "failure_stage": error.stage, "failure_record": str(directory.relative_to(output))}
    return {"code_sha256": code_hash, **metrics, "valid": True, "evaluation": details.get("evaluation"),
            "evaluation_attempt": details.get("evaluation_attempt")}


def refresh_population(database, evaluator, seeds, *, progress=None, verify_only=False,
                       refresh_limit=None, fitness_epoch=None, workers=1, evaluation_context=None, preserve_ties=False,
                       feedback_max_bytes=FEEDBACK_MAX_BYTES):
    """Refresh live fitness without re-adding programs or resetting island state.

    Use the pinned database's scoring/index helpers, not add(): add() is an
    evolutionary admission operation that can evict programs and change islands.
    Stage all evaluations first so a failure cannot leave mixed-schedule fitness.
    ``workers`` evaluations run at a time; results apply in slate order.
    """
    refreshed, feedback = {}, {}
    selected = elites.slate(database, refresh_limit, preserve_ties=preserve_ties)
    def evaluation_seeds(program):
        return tuple(program.metadata.get("validation_seeds", seeds)) if verify_only else tuple(seeds)
    def evaluation_key(program):
        return (digest(program.code), evaluation_seeds(program)) if verify_only else digest(program.code)
    unique = {}
    for program in selected:
        unique.setdefault(evaluation_key(program), program)
    def score(program):
        metrics, details = evaluator.evaluate(program.code, evaluation_seeds(program))
        candidate = Program(id=program.id, code=program.code, metrics={**metrics, "valid": 1.0})
        if not admit_valid(None, candidate, None):
            raise RuntimeError("Invalid refreshed fitness; population was not updated")
        return candidate.metrics, feedback_artifacts(details, max_bytes=feedback_max_bytes)
    report = None if progress is None else (lambda done: progress(done, len(unique)))
    for key, (metrics, artifacts) in zip(unique, ordered_map(score, unique.values(), workers, progress=report)):
        refreshed[key], feedback[key] = metrics, artifacts
    for program in selected:
        if verify_only and any(program.metrics.get(k) != v for k, v in refreshed[evaluation_key(program)].items()):
            raise RuntimeError("Continuation verification changed stored fitness; refusing mixed implementation scores")
    if verify_only:
        return  # preserve all saved indexes, scaling history, artifacts and lineage
    for program in database.programs.values():
        # Historical feedback remains in the preceding epoch's snapshots/traces,
        # not in the new epoch's prompt context; refreshed programs get this round's.
        current = feedback.get(digest(program.code))
        if digest(program.code) in refreshed:
            program.metrics = refreshed[digest(program.code)].copy()
            program.metadata["validation_seeds"] = list(seeds)
            if evaluation_context is not None:
                program.metadata["evaluation_context"] = dict(evaluation_context)
        program.artifacts_json = json.dumps(current) if current else None
        program.artifact_dir = None
        program.prompts = None
    if fitness_epoch is not None:
        elites.mark_currency(database, seeds, fitness_epoch)
    for program in database.programs.values():
        parent = database.programs.get(program.parent_id)
        if parent is None:
            program.metadata.pop("parent_metrics", None)
        else:
            program.metadata["parent_metrics"] = parent.metrics.copy()
    database.prompts_by_program = None

    rebuild_population_indexes(database, preserve_ties=preserve_ties)


def refresh_rated_population(rating, database, evaluator, problem, settings, opponents, context, attempts, *,
                             refresh_limit, maximum, workers, preserve_ties):
    """Play the configured retained slate against a frozen pool, then refit once."""
    selected = [source(program.code) for program in elites.slate(database, refresh_limit, preserve_ties=preserve_ties)]
    jobs = game_jobs(product(selected, opponents), cases_for(problem, settings, context["seeds"]), rating.protocol_id,
                     problem=problem, settings=settings)
    bundle, _ = play_groups(group_pairs(jobs), evaluator, {**context, "phase": "rating_frozen_refresh"},
                            attempts, ordered_map, workers, cache=rating.games)
    if any(metrics.get("valid", 1.0) != 1.0 for row in bundle["games"] for metrics in row["player_metrics"]):
        raise RuntimeError("Previously accepted frozen-pool source became structurally invalid")
    if bundle["games"]:
        rating.ingest(bundle, context)
    rating.update_population(database, rebuild_population_indexes, maximum, preserve_ties)


def rebuild_population_indexes(database, *, preserve_ties=False):
    """Reindex existing metrics without playing games or re-admitting programs."""
    incumbents = set(database.archive)
    # Program objects, islands, scaling history and migration counters survive.
    database.archive.clear()
    database.best_program_id = None
    database.island_best_programs = [None for _ in database.islands]
    database.island_feature_maps = [{} for _ in database.islands]
    ordered = sorted(database.programs.values(), key=lambda p: p.id)
    cells = {p.id: database._feature_coords_to_key(database._calculate_feature_coords(p)) for p in ordered}
    archive_order = sorted(ordered, key=lambda p: p.id not in incumbents) if preserve_ties else ordered
    for program in archive_order:
        database._update_archive(program)
    for program in ordered:
        database._update_best_program(program)
    for island, members in enumerate(database.islands):
        grid = database.island_feature_maps[island]
        for program_id in sorted(members):
            program = database.programs[program_id]
            cell = cells[program_id]
            if cell not in grid or database._is_better(program, database.programs[grid[cell]]):
                grid[cell] = program_id
            database._update_island_best_program(program, island)


async def search(args):
    # Reserve exclusively BEFORE the failure/finally handlers: an attempted
    # duplicate launch must never rewrite an existing run's status/accounting.
    in_place = getattr(args, "resume_in_place", False)
    if in_place and (not getattr(args, "resume_from", None) or args.output.resolve() != args.resume_from.resolve()):
        raise ValueError("In-place resume requires --output to equal --resume-from")
    created = args.run and not in_place
    if created:
        args.output.resolve().mkdir(parents=True, exist_ok=False)
    try:
        lock = resume.continuation_lock(args.resume_from) if args.run and getattr(args, "resume_from", None) else nullcontext()
        with lock:
            return await _search(args)
    except BaseException:
        if created:
            with suppress(OSError):
                args.output.resolve().rmdir()  # validation failed before publication
        raise


@contextmanager
def campaign_status(output):
    """Publish terminal status/accounting only for the run revision we own."""
    try:
        yield
    except PauseRequested as error:
        path = output / "status.json"
        status = json.loads(path.read_text())
        pointer = json.loads((output / "checkpoint.json").read_text())
        state = json.loads((output / pointer["directory"] / "state.json").read_text())
        save_json(path, {**status, "stage": "paused", "completed_proposals": state["completed_proposals"], "reason": str(error)})
    except BaseException as error:
        path = output / "status.json"
        status = json.loads(path.read_text())
        save_json(path, {**status, "stage": "failed", "failed_stage": status["stage"],
                         "exception_type": type(error).__name__})
        raise
    finally:
        write_usage_summary(output)


async def _search(args):
    problem = copy(load_problem(args.problem))
    parent = resume.inherit_settings(args) if getattr(args, "resume_from", None) else None
    settings = dict(getattr(args, "problem_settings", {}))
    policy = parent.get('authoring_policy', 'bounded') if parent else 'explicit-limits'
    if policy not in ('bounded', 'explicit-limits'):
        raise ValueError('Unknown frozen authoring policy')
    legacy_authoring = policy == 'bounded'
    if legacy_authoring and problem.max_source_bytes is None and parent.get('max_source_bytes') == 64_000:
        problem.max_source_bytes = 64_000
    requested_feedback_limit = getattr(args, "feedback_max_bytes", None)
    feedback_max_bytes = feedback_limit(requested_feedback_limit if parent or requested_feedback_limit is not None
                                        else problem.feedback_max_bytes)
    problem.feedback_max_bytes = feedback_max_bytes
    attach_failed_offspring = getattr(args, 'attach_failed_offspring', True)
    attach_sibling_feedback = getattr(args, 'attach_sibling_feedback', True)
    note_limits = parent['offspring_note_limits'] if parent and attach_failed_offspring else OFFSPRING_NOTE_LIMITS
    infrastructure_attempts = validate_infrastructure_attempts(getattr(
        args, "infrastructure_attempts", DEFAULT_INFRASTRUCTURE_ATTEMPTS))
    problem.check_settings(settings)
    rationale_probability = inclusion_probability(getattr(
        args, "rationale_inclusion_probability", DEFAULT_RATIONALE_INCLUSION_PROBABILITY))
    prompt_options = {"rationale_inclusion_probability": rationale_probability,
                      'repair_malformed_replies': getattr(args, 'repair_malformed_replies', True),
                      "feedback_max_bytes": feedback_max_bytes,
                      "duplicate_regenerations": validate_duplicate_regenerations(getattr(
                          args, "duplicate_regenerations", DEFAULT_DUPLICATE_REGENERATIONS))}
    database_options = {"num_islands": getattr(args, "num_islands", 2),
                        "population_size": getattr(args, "population_size", 24)}
    parallel = getattr(args, "parallel_proposals", 1)
    if not 1 <= parallel <= database_options["num_islands"]:
        raise ValueError("Parallel proposals must be between 1 and the island count")
    components = league_components.resolve(args)
    explicit = set(getattr(args, "explicit_options", ()))
    if problem.league is None and (components != league_components.LeagueComponents()
                                  or explicit & {"--league-schedule", "--league-score"}):
        raise ValueError("League components require a league problem")
    island_options = None
    reference_code = None
    if components.needs_pairs:
        if problem.league is None or not problem.supports_rating_league:
            raise ValueError("Rating scores/round-robin selection require canonical pair-result support")
        try:
            from evolve_harness.league import scoring as rating_scoring, selection as league_selection
        except ModuleNotFoundError as error:
            if error.name.startswith("scipy"):
                raise ValueError("Install the optional rating extra: uv sync --extra dev --extra rating") from error
            raise
        if not np.isfinite(args.rating_prior_sigma) or args.rating_prior_sigma <= 0:
            raise ValueError("rating_prior_sigma must be finite and positive")
    elif "--rating-prior-sigma" in explicit:
        raise ValueError("rating_prior_sigma requires rating scores or round-robin selection")
    if components.schedule == "island":
        from evolve_harness.league import islands as rating_league
        island_options = rating_league.IslandSettings(args.rating_top_k, args.rating_history)
        if getattr(args, "rescore_on", None) not in (None, "none") or getattr(args, "refresh_elites_per_island", None) is not None:
            raise ValueError("Island tournaments own retained play; --rescore-on must be none and partial refresh is unsupported")
    elif explicit & {"--rating-top-k", "--rating-history", "--no-rating-history"}:
        raise ValueError("Top-K/history controls require the island schedule")
    if components.final_selection == "round-robin":
        reference_code = problem.rating_reference(settings)
        if reference_code is not None and (not isinstance(reference_code, str) or not reference_code):
            raise ValueError("rating_reference must return actual source code or None")
        if problem.reference_score is not None and reference_code is None:
            raise ValueError("Round-robin selection needs an actual rating_reference instead of a numeric reference_score")
    calendar = schedule.resolve(args, league=problem.league is not None)
    if island_options is not None:
        calendar = replace(calendar, rescore_on="none")
    validation_mode = calendar.legacy_mode or "explicit"
    preserve_ties = calendar.archive_ties == "incumbent"
    maximum = getattr(args, "max_elites_per_island", None)
    refresh_limit = getattr(args, "refresh_elites_per_island", None)
    if island_options is not None and maximum is None:
        maximum = max(1, (12 + database_options["num_islands"] - 1) // database_options["num_islands"])
    elites.validate(maximum, refresh_limit)
    if maximum is not None:
        refresh_limit = None if calendar.rescore_on == "none" else (refresh_limit or maximum)
        database_options.update(max_elites_per_island=maximum, refresh_elites_per_island=refresh_limit)
    population_strategy = elites.strategy(admit_evaluated, maximum, strict_improvement=preserve_ties)
    in_place = getattr(args, "resume_in_place", False)
    llm_config = Path(getattr(args, "llm_config", DEFAULT_CONFIG)).resolve()
    # Validate without constructing clients, resolving credentials, or sending requests.
    payload, profile_source_hash = profile_bytes(llm_config, parent,
        resume.manifest_path(args.resume_from).parent if parent else None)
    # Never change a frozen profile's bytes. Only the old runtime interpreted an omitted token cap as 4,096.
    runtime_profile = payload
    if legacy_authoring:
        data = json.loads(payload)
        if data['llm'].get('provider') != 'pi_codex' and 'max_tokens' not in data['llm']:
            data['llm']['max_tokens'] = 4096
            runtime_profile = json.dumps(data).encode()
    selected = load_llm_config(runtime_profile)
    rewrite_probability = _rewrite_probability(selected, problem)
    workspace = problem.workspace(settings)
    if workspace is not None:
        from evolve_harness.workspace import WorkspaceSpec, check_adapters
        check_adapters(selected)
        # Only bridge the former shared default; explicit problem options were checked by inherit_settings.
        # Pin the actual sampler and its deadline, not just the manifest shown in the preview.
        frozen_workspace = (parent or {}).get("workspace") or {}
        if workspace.service is not None and 'development_service' in frozen_workspace:
            workspace = replace(workspace, service=workspace.service.for_continuation(frozen_workspace['development_service']))
        if frozen_workspace and 'submission_contract' not in frozen_workspace:
            workspace = replace(workspace, legacy_submission=True)
        if parent and 'tool_visibility' not in frozen_workspace:
            workspace = replace(workspace, legacy_tool_windows=True)
        if legacy_authoring:
            workspace = replace(workspace, legacy_limits=True,
                                shell_seconds=20 if workspace.shell_seconds is None else workspace.shell_seconds)
        frozen_turns = frozen_workspace.get("max_turns")
        if frozen_turns == 12 and type(workspace.max_turns) is int and workspace.max_turns == WorkspaceSpec.max_turns:
            workspace = replace(workspace, max_turns=frozen_turns)
        if problem.league is not None or rewrite_probability or getattr(args, "initial_from", None):
            raise ValueError("Workspace proposals use their own supplied seed and editing protocol (non-league only)")
    workspace_protocol = workspace.protocol(problem.max_source_bytes) if workspace is not None else None
    llm_description = describe_llm_config(selected)
    if workspace_protocol is not None and llm_description['llm_api_kind'] == 'openai':
        workspace_protocol['openai_tool_transport'] = 'responses-stateless-v1'
    # Old checkpoints retain the exact prior request policy and history representation.
    router_replay = workspace_protocol is not None and llm_description['llm_api_kind'] == 'openrouter' and (
        not parent or 'openrouter_reasoning_replay' in frozen_workspace)
    if router_replay:
        workspace_protocol['openrouter_reasoning_replay'] = 'returned-blocks-v1'
        exclude = selected.llm.models[0].init_client.keywords['workspace_exclude_reasoning']
        llm_description['llm_reasoning'] = {**llm_description['llm_reasoning'], 'exclude': exclude}
    if parent and parent.get("workspace") != workspace_protocol:
        raise ValueError("Continuation must retain its workspace protocol, seed, fixtures and environment")
    if selected.database.island_initial_programs or selected.prompt.island_system_messages:
        raise ValueError("The harness owns island initialization and system messages; do not set these in the LLM profile")
    initial_from = getattr(args, "initial_from", None)
    per_island = getattr(args, "per_island_initialization", True)
    requests = getattr(args, "initialization_requests", "warm-first")
    island_names = [f"island_{index}" for index in range(database_options["num_islands"])]
    if initial_from:
        held = {path.name for path in Path(initial_from).glob("island_*") if path.is_dir()}
        if per_island and held != set(island_names):
            raise ValueError(f"--initial-from needs per-island starts island_0..{island_names[-1]}; "
                             "use --no-per-island-initialization to reuse a single shared start")
        if not per_island and held:
            raise ValueError("--initial-from holds per-island starts; drop --no-per-island-initialization to reuse them")
        initialization = (f"Reused valid {'per-island ' if per_island else ''}initialization from "
                          f"{Path(initial_from).resolve()}; re-scored, no inference")
    elif workspace is not None:
        initialization = (f"One scored supplied workspace baseline, then {len(island_names)} independently authored "
                          f"distinct source trees ({requests}); each valid start is scored before admission"
                          if per_island and workspace.distinct_island_starts else
                          "Supplied workspace seed; scored once, no initialization inference")
    elif per_island:
        order = "the first alone, then the rest at once" if requests == "warm-first" else "one at a time"
        initialization = (f"LM-generated per island: an independent draw of the same request for each of "
                          f"{len(island_names)} islands, requests sent {order}; no seed program")
    else:
        initialization = "LM-generated from the problem API; no seed program"
    evaluation_seeds = calendar.search_seeds()
    final_seeds = schedule.final_seeds(getattr(args, "final_repetitions", 3))
    if set(evaluation_seeds) & set(final_seeds):
        raise ValueError("Search and final-selection seeds must be disjoint")
    league_settings = bootstrap = None
    if problem.league is not None:
        league_settings = LeagueSettings(**{field.name: getattr(args, f"league_{field.name}") for field in fields(LeagueSettings)})
        bootstrap = problem.bootstrap_opponents(settings)
    common = {"problem": args.problem, "problem_settings": settings, "authoring_policy": policy,
              "problem_description": problem.describe(settings, evaluation_seeds + final_seeds),
              **({"execution_protocol": problem.execution_protocol(settings)} if problem.execution_protocol(settings) else {}),
              "final_selection_seeds": final_seeds, "evaluation_schedule": calendar.to_dict(),
              "validation_mode": validation_mode, "parallel_proposals": parallel,
              **({"rotation_seeds": schedule.rotation_seeds(calendar.legacy_epochs),
                  "iterations_per_epoch": calendar.legacy_width} if calendar.legacy_mode else {}),
              **({"proposal_seeds": [calendar.context(i)["seeds"][0] for i in range(1, calendar.iterations + 1)],
                  "validation_seed_interval": calendar.validation_seed_interval} if validation_mode != "round" else {}),
              **database_options, **prompt_options, 'attach_failed_offspring': attach_failed_offspring,
              'attach_sibling_feedback': attach_sibling_feedback,
              **({'offspring_note_limits': note_limits} if attach_failed_offspring else {}),
              "evolution_proposals": calendar.iterations, "full_rewrite_probability": rewrite_probability,
              "initialization": initialization, "per_island_initialization": per_island,
              **({"workspace": workspace_protocol} if workspace is not None else {}),
              "initialization_attempts": args.initialization_attempts,
              "infrastructure_attempts": infrastructure_attempts,
              "max_source_bytes": problem.max_source_bytes, "archive_dimensions": problem.archive_dimensions,
              "reference_score": problem.reference_score, "reference_label": problem.reference_label,
              "llm_config": str(llm_config), "llm_models": [model.name for model in selected.llm.models],
              **llm_description}
    if not legacy_authoring:
        common['configured_completion_tokens'] = {model.name: model.max_tokens for model in selected.llm.models}
    if league_settings is not None:
        common["league"] = {**asdict(league_settings), "bootstrap_sha256": [digest(code) for code in bootstrap],
                            "membership": "Island-agnostic: recent champions, seeded older-champion and population draws",
                            "selection": "Highest final-seed score against the final frozen league"}
    if league_settings is not None:
        common.update(league_mode=getattr(args, "league_mode", "frozen"), league_components=asdict(components))
        if island_options is not None:
            common["league"]["membership"] = "Local elites, cross-island top-K, and rated historical/population opponents"
        if components.final_selection == "round-robin":
            common["league"]["selection"] = "Fresh held-back round-robin; no search-game or rating carryover"
    if components.needs_pairs:
        common["rating"] = {"prior_sigma": args.rating_prior_sigma,
                            **(asdict(island_options) if island_options is not None else {}),
                            "execution_protocol": problem.rating_protocol(settings),
                            "reference_sha256": digest(reference_code) if reference_code is not None else None,
                            "game_budget": league_components.preview(problem, settings, calendar, components, league_settings,
                                islands=database_options["num_islands"], maximum=maximum,
                                population_size=database_options["population_size"], retain=args.retain,
                                top_k=args.rating_top_k, history=args.rating_history, final_seeds=final_seeds,
                                reference=reference_code is not None, per_island_initialization=per_island)}
    preview = {"mode": "dry-run; no model inference or API calls", **common}
    if components.final_selection == "native":
        _, preview["native_final_evaluations_max"] = league_components.final_budget(
            calendar, islands=len(island_names), maximum=maximum, retain=args.retain, per_island_initialization=per_island)
    output = args.output.resolve()
    # A continuation is the same logical campaign, not an independent search.
    session_id = parent["session_id"] if parent else f"{problem.name}-{uuid.uuid4().hex}"
    manifest = {**common, "session_id": session_id, "shortlist_per_epoch": args.retain,
                "rotation": "Re-score every surviving program; preserve IDs, lineage, islands and counters",
                "scheduling": "Strictly sequential: select next parent only after the prior evaluation/population update; round-robin islands"
                if parallel == 1 else
                f"Batches of up to {parallel} proposals on distinct islands, round-robin: parents chosen from the population "
                f"at batch start, results applied in proposal order; refresh and final selection evaluate {parallel} at a time",
                "llm_config_sha256": profile_source_hash, "llm_profile_sha256": hashlib.sha256(payload).hexdigest(),
                "problem_provenance": problem.provenance(settings), "code_provenance": provenance(problem),
                "versions": {name: importlib.metadata.version(name) for name in ("openevolve", "numpy", "openai")}}
    if maximum is not None:
        manifest.update(rotation="Refresh capped top last-known elites per island; unrefreshed fitness remains eligible and explicitly stale",
                        final_candidate_policy="Top max_elites_per_island distinct sources per island at finish; no epoch-shortlist extras")
    if validation_mode == "iid":
        manifest["rotation"] = "Fresh validation seed per proposal; retained scores and feedback unchanged under the IID assumption; no re-scoring"
        manifest["archive_replacement"] = "Strictly higher stored score replaces the worst distinct elite on that island; ties keep incumbents" if maximum else "Default MAP-Elites cell/archive policy"
        manifest["scheduling"] += "; independent validation draws within a batch; budget epoch boundaries do not split IID batches"
    elif validation_mode == "explicit":
        manifest["rotation"] = f"Validation seeds change every {calendar.validation_seed_interval} proposals; rescore on {calendar.rescore_on}"
        manifest["archive_replacement"] = f"Per-island measured-score elites; ties: {calendar.archive_ties}"
    if components.score == "rating":
        manifest["rotation"] = ("Local round-robins then cross-island stages; refit all live fitness after new games"
                                if island_options is not None else
                                f"Frozen opponents; refit after new games; retained evaluations on {calendar.rescore_on}")
        manifest["archive_replacement"] = (f"Per-island fitted-score elites; ties: {calendar.archive_ties}" if maximum is not None
                                           else "Global fitted-score archive; default population/diversity rules")
    if components.needs_pairs:
        manifest["versions"]["scipy"] = importlib.metadata.version("scipy")
    restored = None
    if parent is not None:
        restored = resume.prepare(args.resume_from, manifest, getattr(args, "accept_code_change", []),
                                  checkpoint=getattr(args, "resume_checkpoint", None),
                                  accept_protocol_change=getattr(args, "accept_protocol_change", False),
                                  accept_backbone_upgrade=getattr(args, "accept_backbone_upgrade", False))
        manifest["continuation"] = restored["lineage"]
        manifest["initialization"] = "Continuation of the original initialization; no new seed"
        preview["continuation"] = restored["lineage"]
    if not args.run:
        print(json.dumps(preview, indent=2))
        return
    if workspace is not None:
        workspace.preflight(problem.max_source_bytes)  # before any paid calls or expensive seed fit
    with resume.active_run(output), ExitStack() as owned:
        (output / USAGE_DIRECTORY).mkdir(exist_ok=in_place)
        active_manifest = resume.publish_manifest(output, manifest, restored, profile_payload=payload, in_place=in_place)
        if (output / "pause_requested.json").exists():
            target = active_manifest.parent / "source" / "pause_requested.json"
            target.parent.mkdir(exist_ok=True)
            (output / "pause_requested.json").rename(target)
        completed = restored["completed_proposals"] if restored else 0
        save_json(output / "status.json", {"stage": "resuming" if restored else "initializing",
                                          "completed_proposals": completed})
        owned.enter_context(campaign_status(output))
        if restored:
            resume.inherit_accounting(restored, output)
            write_usage_summary(output)
        evidence_directory = active_manifest.parent / "evidence"
        attempt_directory = active_manifest.parent / "evaluation_attempts"
        evaluator = problem.make_evaluator(settings, evidence_directory)
        notes = None
        if attach_failed_offspring:
            notes = (OffspringNotes.load(restored['offspring_notes'], completed, limits=note_limits) if restored
                     else OffspringNotes(limits=note_limits))
        siblings = None
        if attach_sibling_feedback:
            siblings = SiblingFeedback.load(restored['sibling_feedback'], completed) if restored else SiblingFeedback()
        track_parents = notes is not None or siblings is not None
        league = islands = rating = None
        if components.needs_pairs:
            protocol_id = identity({"problem": args.problem, "settings": settings,
                                    "provenance": manifest["problem_provenance"],
                                    "execution_protocol": manifest["rating"]["execution_protocol"]})
        if components.score == "rating":
            if not callable(getattr(evaluator, "play_pairs", None)):
                raise ValueError("Rating evaluator must implement play_pairs(jobs, context)")
            rating = rating_scoring.RatingScorer(args.rating_prior_sigma, protocol_id,
                                                 restored["rating"] if restored else None)
        if island_options is not None:
            islands = rating_league.RatingLeague(island_options, league_settings, bootstrap,
                                                  restored["league"] if restored else None)
        elif league_settings is not None:
            league = League(league_settings, bootstrap, restored["league"] if restored else None)
            league.freeze(0, (), schedule.ROTATION_SEED_BASE)
        if restored:
            resume.inherit_evidence(restored, evaluator)
            resume.inherit_attempts(restored, attempt_directory)

        def bind_context(context, *, bind_opponents=True):
            context = {**context, "problem": args.problem, "manifest_sha256": sha256(active_manifest)}
            if league is not None and bind_opponents:
                snapshot = league.snapshots[context["league_key"]]
                context.update(league_snapshot_id=snapshot["snapshot_id"],
                               opponent_sha256=[entry["source_sha256"] for entry in snapshot["entries"]])
            if components.needs_pairs:
                context["infrastructure_attempts"] = infrastructure_attempts
            if rating is not None:
                context.update(rating_revision=rating.revision, rating_pool_id=identity(rating.pool))
            return context

        def recorded(phase, context, base=None, *, bind_opponents=True):
            base = evaluator if base is None else base
            if league is not None and bind_opponents:
                base = LeagueEvaluator(base, league, context["league_key"])
            return RecordedEvaluator(base, attempt_directory, phase, context, max_attempts=infrastructure_attempts)

        initial_context = bind_context(calendar.context(0))
        active_context = initial_context
        initial_evaluator = evaluator
        if rating is not None and not restored:
            opponents = (league.opponents(initial_context["league_key"]) if league is not None else
                         islands.opponents(rating, None, 0, maximum, preserve_ties=preserve_ties))
            initial_evaluator = rating.entry(evaluator, problem, settings, initial_context, opponents)
        options = dict(problem=problem, llm_config=runtime_profile, session_id=session_id, workspace=workspace,
                       legacy_authoring=legacy_authoring, workspace_router_replay=router_replay,
                       score_currency=rating_scoring.CURRENCY if rating is not None else calendar.currency(),
                       infrastructure_attempts=infrastructure_attempts,
                       **database_options, **prompt_options)
        initial_path = output / "initialization" / ("initial_workspace.json" if workspace else "initial_policy.py")
        if restored:
            initial_code = restored["initial_code"]
            initial_path.parent.mkdir(exist_ok=in_place)
            if initial_path.exists():
                if initial_path.read_text() != initial_code:
                    raise ValueError("Existing initialization differs from restored policy")
            else:
                initial_path.write_text(initial_code)
            shortlist = restored["shortlist"]
            database = resume.load_database(restored, make_config(42, **options), admit_evaluated,
                                            population_strategy=population_strategy)
            active_context = restored.get("evaluation_context")
            if active_context is None:  # Legacy checkpoint upgrade; only legacy leagues encoded their key in seeds.
                seed = restored["validation_seed"]
                active_context = bind_context({**calendar.context(min(completed, calendar.iterations)),
                    "seeds": [seed], "sample_index": schedule.round_of([seed]),
                    "league_key": str(schedule.round_of([seed])) if league else None})
            for program in database.programs.values():
                if "evaluation_context" not in program.metadata:
                    seeds = program.metadata.get("validation_seeds", active_context["seeds"])
                    context = {**active_context, "seeds": seeds, "sample_index": schedule.round_of(seeds)}
                    if league:
                        context["league_key"] = str(schedule.round_of(seeds))
                    program.metadata["evaluation_context"] = bind_context(context)
            # A legacy checkpoint at a round end may precede shortlist publication.
            if (calendar.legacy_mode == "round" and completed and calendar.group_finished(completed)
                    and active_context["seeds"] == calendar.context(completed)["seeds"]):
                resume.shortlist_programs(shortlist, database.programs.values(), args.retain, admit_valid)
        else:
            # Start i belongs to island i; without per-island starts, one start seeds island 0 as before.
            directories = ([output / "initialization" / name for name in island_names] if per_island
                           else [output / "initialization"])
            if initial_from:
                starts = await reuse_initialization(
                    [initial_from / directory.name for directory in directories] if per_island else [initial_from],
                    recorded("initialization_reuse", initial_context, initial_evaluator, bind_opponents=rating is None),
                    directories, initial_context["seeds"], feedback_max_bytes=feedback_max_bytes, workers=parallel)
            elif workspace is not None:
                code = workspace.seed(problem.max_source_bytes)
                metrics, details = recorded("initialization", initial_context).evaluate(code, initial_context["seeds"])
                artifacts = feedback_artifacts(details, max_bytes=feedback_max_bytes)
                initial_path.parent.mkdir(parents=True, exist_ok=True)
                if per_island and workspace.distinct_island_starts:
                    from evolve_harness.workspace.starts import initialize_workspaces
                    (initial_path.parent / 'supplied_workspace.json').write_text(code)
                    save_json(initial_path.parent / 'supplied_result.json', {'code_sha256': digest(code), 'metrics': metrics,
                              'evaluation_attempt': details.get('evaluation_attempt')})
                    starts = await initialize_workspaces(
                        make_config(42, usage_directory=output / USAGE_DIRECTORY, **options), workspace,
                        parent=code, metrics=metrics, artifacts=artifacts, limit=problem.max_source_bytes,
                        evaluator=recorded('island_initialization', initial_context), directories=directories,
                        seeds=initial_context['seeds'], max_attempts=args.initialization_attempts, requests=requests,
                        workers=parallel, feedback_max_bytes=feedback_max_bytes)
                    write_usage_summary(output)
                else:
                    starts = [Start(code, metrics, {}, artifacts, details)] * len(directories)
            else:
                starts = await initialize(
                    make_config(42, usage_directory=output / USAGE_DIRECTORY, **options),
                    recorded("initialization", initial_context, initial_evaluator, bind_opponents=rating is None),
                    directories, initial_context["seeds"], problem=problem, max_attempts=args.initialization_attempts,
                    feedback_max_bytes=feedback_max_bytes, workers=parallel, requests=requests,
                )
                write_usage_summary(output)
            # A start with no valid program is None: its island begins empty, and upstream copies the
            # best program into it when the island is first sampled.
            shortlist = {digest(start.code): start.code for start in starts if start is not None}
            database = None

        if rating is not None and not restored:
            # Identical starts share one evaluation, so each source's games enter the fit once.
            for start in {digest(start.code): start for start in starts if start is not None}.values():
                rating.ingest(start.details["rating"], initial_context,
                              pool=[item["source_sha256"] for item in opponents] if league is not None else None)
            database = ProgramDatabase(make_config(42, **options).database, population_strategy=population_strategy)
            for island, start in enumerate(starts):
                if start is None:
                    continue
                seed_program = Program(id=str(uuid.uuid4()), code=start.code, metrics=rating.program_metrics(start.code),
                                       metadata=dict(start.metadata),
                                       artifacts_json=json.dumps(start.artifacts) if start.artifacts else None)
                rating.update_program(seed_program)
                database.add(seed_program, target_island=island)
            active_context = bind_context(initial_context)
        if not restored:
            # Search diagnostics measure gain over the best start, chosen by the rule progress.record uses.
            def start_score(start):
                return (rating.program_metrics(start.code) if rating is not None else start.metrics)["combined_score"]
            initial_code = max((start for start in starts if start is not None),
                               key=lambda start: (start_score(start), digest(start.code))).code
            initial_path.write_text(initial_code)

        def checkpoint():
            health = league if league is not None else islands.history if islands is not None else None
            if health is not None:
                health.observe(database.programs.values(), source_status=rating.source_status() if rating is not None else None)
            resume.save_checkpoint(output, database, shortlist, initial_code, completed, active_context["seeds"][0],
                                   manifest_file=active_manifest, league=league or islands, rating=rating,
                                   evaluation_context=active_context, offspring_notes=notes, sibling_feedback=siblings)

        def checkpoint_and_pause():
            if database is not None and (output / "pause_requested.json").exists():
                checkpoint()
                raise PauseRequested("Cooperative pause at a completed proposal boundary")

        def snapshot(path):
            if path.exists():
                path = active_manifest.parent / "snapshots" / path.relative_to(output)
            database.save(str(path), iteration=database.last_iteration)

        def record_progress(usage=None):
            progress.record(output, database.programs.values(), completed,
                            write_usage_summary(output) if usage is None else usage)

        if rating is not None:
            checkpoint()
        if database is not None:  # restored, or a rated seed; an unrated seed enters with the first batch
            record_progress()
        visited_groups = set()
        while completed < calendar.iterations:
            checkpoint_and_pause()
            iterations = calendar.batch(completed + 1, parallel)
            group = calendar.group(iterations[0])
            directory = output / f"epoch_{group}"  # compatibility artifact label, not an execution loop
            directory.mkdir(exist_ok=True)
            next_context = calendar.context(iterations[0])
            if league is not None:
                key = next_context["league_key"]
                if key not in league.snapshots:
                    advance_league(league, database, active_context["league_key"], key,
                                   schedule.ROTATION_SEED_BASE + int(key),
                                   source_status=rating.source_status() if rating is not None else None)
                league_file = league.publish(output / "league", key)
            next_context = bind_context(next_context)
            if rating is not None:
                if islands is not None and next_context["league_key"] != active_context["league_key"]:
                    save_json(output / "status.json", {"stage": "rating_refresh", "completed_proposals": completed})
                    islands.refresh(rating, database, evaluator, problem, settings, next_context, attempt_directory,
                                    maximum=maximum, workers=parallel, ordered_map=ordered_map,
                                    rebuild=rebuild_population_indexes, preserve_ties=preserve_ties)
                if league is not None:
                    opponents = league.opponents(next_context["league_key"])
                    rating.set_pool(item["source_sha256"] for item in opponents)
                    if calendar.needs_rescore(active_context, next_context):
                        save_json(output / "status.json", {"stage": "rating_refresh", "completed_proposals": completed})
                        refresh_rated_population(rating, database, evaluator, problem, settings, opponents,
                                                 next_context, attempt_directory, refresh_limit=refresh_limit,
                                                 maximum=maximum, workers=parallel, preserve_ties=preserve_ties)
                    else:
                        rating.update_population(database, rebuild_population_indexes, maximum, preserve_ties)
                next_context = bind_context(next_context)
                rating_snapshot = rating.publish(active_manifest.parent / "rating" / "snapshots")
            proposals = []
            proposal_contexts = {}
            for iteration in iterations:
                proposal = directory / f"proposal_{iteration:03d}"
                if proposal.exists():
                    proposal = proposal / "retries" / uuid.uuid4().hex
                context = proposal / "context.json"
                conditions = bind_context(calendar.context(iteration))
                rating_reference = None
                if rating is not None:
                    opponents = (league.opponents(conditions["league_key"]) if league is not None else
                                 islands.opponents(rating, database, (iteration - 1) % database_options["num_islands"],
                                                   maximum, preserve_ties=preserve_ties))
                    rating_reference = {**rating_snapshot, "opponents": [item["source_sha256"] for item in opponents]}
                    conditions["opponent_sha256"] = rating_reference["opponents"]
                save_json(context, {"problem": args.problem, "settings": settings,
                                    "provenance": manifest["problem_provenance"],
                                    "execution_protocol": manifest.get("execution_protocol", {}),
                                    "seeds": conditions["seeds"], "evidence": str(evidence_directory),
                                    "evaluation_context": conditions, "evaluation_attempts": str(attempt_directory),
                                    "fitness_epoch": conditions["sample_index"],
                                    "infrastructure_attempts": infrastructure_attempts,
                                    "max_source_bytes": problem.max_source_bytes, "feedback_max_bytes": feedback_max_bytes,
                                    'attach_failed_offspring': attach_failed_offspring, 'attach_sibling_feedback': attach_sibling_feedback,
                                    **({"rating": rating_reference} if rating_reference is not None else {}),
                                    **({"league": {"file": str(league_file), "sha256": sha256(league_file)}}
                                       if league is not None else {})})
                proposals.append((iteration, proposal, context))
                proposal_contexts[iteration] = (proposal, conditions)

            scheduled_parents = {}  # A previous result in the batch may evict the sampled parent.

            def parent_prompt_context(iteration, parent_id, parent_code):
                scheduled_parents[iteration] = (parent_id, parent_code)
                failures = notes.render(parent_id) if notes is not None else None
                observations = siblings.render(parent_id) if siblings is not None else None
                if not observations:
                    return failures  # Keep the original request bytes when no evaluator published a note.
                proposal, _ = proposal_contexts[iteration]
                save_json(proposal / 'sibling_feedback_usage.json', {'parent_id': parent_id,
                          'observations': len(siblings.by_parent[parent_id]), 'section_utf8_bytes': len(observations.encode())})
                return {**({'failed_offspring_notes': failures} if failures else {}), 'sibling_feedback': observations}

            def build(iteration, proposal, context):
                os.environ[callback.CONTEXT_ENV] = str(context)
                config = make_config(42 + iteration, generation_directory=proposal / "generations",
                                     usage_directory=output / USAGE_DIRECTORY, **options)
                return OpenEvolve(str(initial_path), callback.__file__, config,
                                  output_dir=str(proposal), population_strategy=population_strategy,
                                  island_selector=sequential_island,
                                  parent_prompt_context=parent_prompt_context if track_parents else None)

            def finalize_result(iteration, child, artifacts):
                if notes is not None:
                    notes.record(iteration, scheduled_parents[iteration], child, artifacts,
                                 workspace=workspace is not None, source_limit=problem.max_source_bytes)
                if rating is not None:
                    rating.prepare_child(iteration, child, artifacts, database=database, attempts=attempt_directory,
                                         rebuild=rebuild_population_indexes, maximum=maximum, preserve_ties=preserve_ties)
                observation = artifacts.pop('sibling_feedback', None)
                if siblings is not None and observation is not None and admit_evaluated(None, child, None):
                    siblings.record(iteration, scheduled_parents[iteration], child, observation, proposal_contexts[iteration][1],
                                    workspace=workspace is not None, source_limit=problem.max_source_bytes)
                if league is None and islands is None:
                    return
                health = league if league is not None else islands.history
                # Observe before add() can reject/evict this source. Frozen
                # snapshots stay unchanged; subsequent snapshots use this health.
                health.observe((child,), iteration=iteration)
                if rating is not None:
                    health.observe(source_status=rating.source_status())

            def launch(iteration, proposal, context, controller=None):
                controller = build(iteration, proposal, context) if controller is None else controller
                os.environ[callback.CONTEXT_ENV] = str(context)
                controller.database = controller.evaluator.database = database
                if track_parents or league is not None or islands is not None:
                    controller.result_finalizer = finalize_result
                database.novelty_llm = controller.llm_ensemble
                database.last_iteration = iteration  # upstream starts at this ID
                return controller

            with controller_logs():
                first = build(*proposals[0])
                if database is None:
                    database = first.database
                    for island, start in ((island, start) for island, start in enumerate(starts) if start is not None):
                        database.add(Program(id=str(uuid.uuid4()), code=start.code,
                                             metrics={**start.metrics, "valid": 1.0},
                                             metadata={**start.metadata, "validation_seeds": initial_context["seeds"],
                                                       "evaluation_context": initial_context},
                                             artifacts_json=json.dumps(start.artifacts) if start.artifacts else None),
                                     target_island=island)
                    checkpoint()
                    record_progress()
                if rating is None and calendar.needs_rescore(active_context, next_context):
                    def report_refresh(done, total):
                        save_json(output / "status.json", {"stage": "refreshing", "completed_proposals": completed,
                                  "refresh_completed": done, "refresh_total": total})
                    report_refresh(0, len({digest(p.code) for p in elites.slate(database, refresh_limit,
                                                                             preserve_ties=preserve_ties)}))
                    refresh_population(database, recorded("refresh", next_context), next_context["seeds"],
                                       progress=report_refresh, refresh_limit=refresh_limit, workers=parallel,
                                       evaluation_context=next_context, preserve_ties=preserve_ties,
                                       feedback_max_bytes=feedback_max_bytes)
                active_context = next_context
                if rating is None:
                    mark_score_context(database, active_context, calendar)
                if maximum is not None:
                    elites.rebuild_archive(database, maximum, preserve_ties=preserve_ties)
                if group not in visited_groups:
                    snapshot(directory / "population_start")
                    visited_groups.add(group)
                checkpoint()
                checkpoint_and_pause()
                save_json(output / "status.json", {"stage": "evolving", "epoch": group,
                          "iteration": iterations[0], "completed_proposals": completed,
                          **({"batch_iterations": iterations} if parallel > 1 else {})})
                launches = [(proposal, partial(launch, iteration, proposal, context))
                            for iteration, proposal, context in proposals]
                launches[0] = (proposals[0][1], partial(launch, *proposals[0], controller=first))
                await run_batch(launches, timeout=None if workspace is not None and not legacy_authoring
                                else first.config.evaluator.timeout + 30)
                for program in database.programs.values():
                    if "evaluation_context" not in program.metadata:
                        # Migration copies carry this private metric even before the end-of-batch checkpoint.
                        conditions = bind_context(calendar.context(int(program.metrics["evaluation_iteration"])))
                        program.metadata.update(evaluation_context=conditions, validation_seeds=conditions["seeds"])
                active_context = bind_context(calendar.context(iterations[-1]))
                if rating is None:
                    mark_score_context(database, active_context, calendar)
                else:
                    rating.update_population(database, rebuild_population_indexes, maximum, preserve_ties)
                if maximum is not None:
                    elites.rebuild_archive(database, maximum, preserve_ties=preserve_ties)
                usage = write_usage_summary(output)
                database.last_iteration = completed = iterations[-1]
            if calendar.group_finished(completed):
                snapshot(directory / "population_end")
                if maximum is None:
                    resume.shortlist_programs(shortlist, database.programs.values(), args.retain, admit_valid)
            checkpoint()
            record_progress(usage)
        # Final comparison is on a broader common schedule, never the final test.
        in_loop = progress.in_loop_scores(database.programs.values())
        seed_hash = digest(initial_code)
        save_json(output / "status.json", {"stage": "final_inner_selection",
                  "completed_proposals": calendar.iterations})
        checkpoint_and_pause()
        if maximum is not None:
            shortlist = elites.final_sources(database, maximum, preserve_ties=preserve_ties)
        final_context = bind_context({"seeds": final_seeds, "league_key": FINAL if problem.league else None},
                                     bind_opponents=False)
        # Final selection receives provenance, not the search scorer's pool/revision.
        for name in ("rating_revision", "rating_pool_id"):
            final_context.pop(name, None)
        final_evaluator = problem.make_final_evaluator(settings, evidence_directory)
        if final_evaluator is None:
            final_evaluator = evaluator
        elif restored:
            resume.inherit_evidence(restored, final_evaluator)
        if components.final_selection == "round-robin":
            if not callable(getattr(final_evaluator, "play_pairs", None)):
                raise ValueError("Round-robin final evaluator must implement play_pairs(jobs, context)")
            final_context.update(sample_index=-1, proposal_index=calendar.iterations)
            selection = league_selection.round_robin(shortlist, final_evaluator, problem, settings, final_seeds, output,
                            attempt_directory, final_context, bootstrap=bootstrap, prior_sigma=args.rating_prior_sigma,
                            protocol_id=protocol_id, workers=parallel, ordered_map=ordered_map, reference_code=reference_code)
            # Round-robin plays no extra games, so the seed has a final score only as a finalist.
            seed_final = next((row for row in selection["candidates"] if row["code_sha256"] == seed_hash), None)
            selection["search_diagnostics"] = progress.selection_report(
                selection["candidates"], in_loop, seed_hash, seed_final, output, calendar.iterations)
            save_json(output / "selection.json", {**selection, "manifest_sha256": sha256(active_manifest),
                      "manifest_file": str(active_manifest.relative_to(output))})
            save_json(output / "status.json", {"stage": "complete", "completed_proposals": calendar.iterations,
                      "selection": selection["kind"], "outer_evaluated": False})
            print(f"Frozen selection: {selection['kind']}; final test NOT evaluated. Artifacts: {output}")
            return
        league_record = {}
        final_pool = league
        if league is not None:
            advance_league(league, database, active_context["league_key"], FINAL, final_seeds[0],
                           source_status=rating.source_status() if rating is not None else None)
        elif islands is not None:
            # Native selection uses the standard champion/population pool even
            # after island search. Crown the closing population at a new boundary.
            final_pool = League(league_settings, bootstrap, islands.history.state())
            final_pool.crown(int(active_context["league_key"]) + 1, database.programs.values(),
                             source_status=rating.source_status())
            final_pool.freeze(FINAL, database.programs.values(), final_seeds[0])
        if final_pool is not None:
            final_league = final_pool.publish(output / "league", FINAL)
            save_json(output / "league" / "state.json", final_pool.state())
            league_record = {"league": {"file": str(final_league.relative_to(output)), "sha256": sha256(final_league),
                                        "snapshot_id": final_pool.snapshots[FINAL]["snapshot_id"]}}
            final_context.update(league_snapshot_id=final_pool.snapshots[FINAL]["snapshot_id"],
                                 opponent_sha256=[item["source_sha256"] for item in final_pool.opponents(FINAL)])
            final_evaluator = LeagueEvaluator(final_evaluator, final_pool, FINAL)
        final_evaluator = recorded("final_selection", final_context, final_evaluator, bind_opponents=False)

        def final_score(item):
            code_hash, code = item
            if parallel == 1:
                checkpoint_and_pause()
            return score_final_candidate(final_evaluator, code_hash, code, final_seeds, output)
        # The initial program is also scored, as a baseline that is never selectable.
        baseline = [] if seed_hash in shortlist else [(seed_hash, initial_code)]
        results = ordered_map(final_score, [*shortlist.items(), *baseline], parallel)
        seed_final = next(row for row in results if row["code_sha256"] == seed_hash)
        results = results[:len(shortlist)]
        results.sort(key=lambda row: row["combined_score"], reverse=True)
        winner = next((row for row in results if row["valid"]), None)
        reference = problem.reference_score
        kind = ("candidate" if winner is not None and (reference is None or winner["combined_score"] > reference)
                else "reference" if reference is not None else "none")
        # An evaluator retaining fitted weights may pin the *actual* native winner (not merely a search leader).
        # Final candidates remain protected from GC until this decision. Most evaluators have no fitted artifact.
        retain_selected = getattr(final_evaluator, "retain_selected", None) if workspace else None
        deployment = (retain_selected(winner["code_sha256"] if kind == "candidate" else None)
                      if retain_selected is not None else None)
        selected_file = output / ("selected_workspace.json" if workspace else "selected_policy.py")
        if kind == "candidate":
            selected_file.write_text(shortlist[winner["code_sha256"]])
        else:
            selected_file.unlink(missing_ok=True)
        report = progress.selection_report(results, in_loop, seed_hash, seed_final, output, calendar.iterations)
        save_json(output / "selection.json", {
            "kind": kind, "code_sha256": winner["code_sha256"] if kind == "candidate" else None,
            "combined_score": winner["combined_score"] if kind == "candidate" else reference,
            "reference_label": problem.reference_label,
            "candidates": results, "manifest_sha256": sha256(active_manifest),
            "manifest_file": str(active_manifest.relative_to(output)),
            "outer_evaluated": False, "final_selection": "native", **league_record,
            **({"deployment_weights": deployment} if deployment is not None else {}),
            "search_diagnostics": report,
        })
        save_json(output / "status.json", {"stage": "complete",
                  "completed_proposals": calendar.iterations,
                  "selection": kind, "outer_evaluated": False})
        print(f"Frozen selection: {kind}; final test NOT evaluated. Artifacts: {output}")


def assess(output):
    """Separate, one-time final assessment, never injected into search context."""
    output = output.resolve()
    selection = json.loads((output / "selection.json").read_text())
    if selection["kind"] == "none":
        raise ValueError("No valid candidate or reference was selected; final assessment is unavailable")
    active_manifest = resume.manifest_path(output)
    manifest = json.loads(active_manifest.read_text())
    problem = copy(load_problem(manifest["problem"]))
    problem.max_source_bytes = manifest.get("max_source_bytes", problem.max_source_bytes)
    problem.feedback_max_bytes = manifest.get('feedback_max_bytes', LEGACY_FEEDBACK_BYTES)
    if selection["manifest_sha256"] != sha256(active_manifest):
        raise ValueError("Frozen manifest changed")
    assessment_provenance = provenance(problem)
    source_changes = {key: {"previous": manifest["code_provenance"].get(key), "current": assessment_provenance.get(key)}
                      for key in sorted(manifest["code_provenance"].keys() | assessment_provenance.keys())
                      if manifest["code_provenance"].get(key) != assessment_provenance.get(key)}
    profile = (active_manifest.parent / PROFILE_FILE if "llm_profile_sha256" in manifest else Path(manifest["llm_config"]))
    if sha256(profile) != manifest.get("llm_profile_sha256", manifest["llm_config_sha256"]):
        raise ValueError("Frozen LLM configuration changed")
    resume.verify_lineage(manifest)
    if problem.provenance(manifest["problem_settings"]) != manifest["problem_provenance"]:
        raise ValueError("Problem data/environment changed since selection")
    if problem.execution_protocol(manifest["problem_settings"]) != manifest.get("execution_protocol", {}):
        raise ValueError("Problem execution protocol changed since selection")
    declared = manifest.get('workspace', {}).get('submission_contract')
    if declared is not None:
        spec = problem.workspace(manifest['problem_settings'])
        if spec is None or spec.contract.declaration() != declared:
            raise ValueError('Workspace submission contract changed since selection')
    # Exclusive marker prevents repeated final feedback being mistaken for a fresh test.
    marker = output / "outer_assessment_started.json"
    assessment_context = {"selection_sha256": sha256(output / "selection.json"),
                          "code_provenance": assessment_provenance, "changed_implementation": source_changes}
    with marker.open("x") as handle:
        json.dump(assessment_context, handle)
    code = None
    if selection["kind"] == "candidate":
        code = (output / ("selected_workspace.json" if "workspace" in manifest else "selected_policy.py")).read_text()
        if digest(code) != selection["code_sha256"]:
            raise ValueError("Frozen policy changed")
    elif "rating" in selection and selection["kind"] == "reference":
        rating_file = output / selection["rating"]["file"]
        if sha256(rating_file) != selection["rating"]["sha256"]:
            raise ValueError("Frozen final rating evidence changed")
        reference_hash = selection["reference_source_sha256"]
        code = json.loads(rating_file.read_text())["sources"][reference_hash]
        if digest(code) != reference_hash:
            raise ValueError("Frozen reference source changed")
    result, attempt_ids = retry_call(output / "evaluation_attempts", phase="assessment", code=code,
                                     context=assessment_context, call=lambda: problem.assess(output, manifest, code),
                                     max_attempts=manifest.get("infrastructure_attempts", 1))
    save_json(output / "outer_assessment.json", {**result, "kind": selection["kind"], "evaluation_attempt": attempt_ids[-1],
              "evaluation_attempts": attempt_ids,
              **assessment_context, "not_search_feedback": True})
    print(f"Final assessment saved separately to {output / 'outer_assessment.json'}")
