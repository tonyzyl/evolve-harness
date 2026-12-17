"""Transactional search boundaries and explicit, provenance-linked continuations.

No labels, credentials, or Python pickle are checkpointed. Optional league
ratings are plain JSON, committed with the population and opponent schedule.
A retry starts at the last committed boundary, not inside a proposal.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import fields
import errno
import fcntl
import json
import os
from pathlib import Path
import shutil
import uuid

from openevolve.database import Program, ProgramDatabase
from openevolve.population import PopulationStrategy

from evolve_harness.campaign import schedule
from evolve_harness.league import LeagueSettings, components as league_components
from evolve_harness.llm.accounting import USAGE_DIRECTORY
from evolve_harness.llm.config import PROFILE_FILE
from evolve_harness.prompting.compact import DEFAULT_DUPLICATE_REGENERATIONS, LEGACY_FEEDBACK_BYTES
from .records import digest, save_json, sha256

# Continuation option -> frozen manifest field.
SETTINGS = {
    "retain": "shortlist_per_epoch",
    "initialization_attempts": "initialization_attempts", "llm_config": "llm_config",
    "num_islands": "num_islands", "population_size": "population_size",
}
PROTOCOL_FIELDS = ("rotation", "max_elites_per_island", "refresh_elites_per_island", "final_candidate_policy",
                   "execution_protocol")
ACTIVE_LOCK = ".active-run.lock"


def read_json(path):
    return json.loads(Path(path).read_text())


def manifest_path(root):
    """The atomic checkpoint pointer also binds the active immutable manifest revision."""
    root = Path(root)
    pointer = root / "checkpoint.json"
    if pointer.exists():
        reference = read_json(pointer)
        state_path = _contained(root, reference["directory"]) / "state.json"
        if sha256(state_path) != reference["state_sha256"]:
            raise ValueError("Checkpoint state hash mismatch")
        state = read_json(state_path)
        path = _contained(root, state.get("manifest_file", "manifest.json"))
        if sha256(path) != state["manifest_sha256"]:
            raise ValueError("Checkpoint manifest hash mismatch")
        return path
    return root / "manifest.json"


def publish_manifest(root, manifest, restored, *, profile_payload, in_place=False):
    root = Path(root)
    if not in_place:
        path = root / "manifest.json"
    else:
        directory = root / "revisions" / uuid.uuid4().hex
        directory.mkdir(parents=True)
        # Latest status/pointer are mutable. Freeze them before linking this
        # same-directory revision; old checkpoint directories/ledgers stay intact.
        for name in ("status.json", "checkpoint.json"):
            expected = restored["lineage"]["source_files"].pop(name, None)
            if expected is None:
                continue
            source = root / name
            if sha256(source) != expected:
                raise ValueError("Paused source changed before in-place publication")
            target = directory / "source" / name
            target.parent.mkdir(exist_ok=True)
            shutil.copy2(source, target)
            restored["lineage"]["source_files"][str(target.relative_to(root))] = expected
        manifest["continuation"] = restored["lineage"]
        path = directory / "manifest.json"
    # The run is exclusively owned and a revision directory is never reused.
    # Publish the validated snapshot before its manifest can become visible.
    fd = os.open(path.parent / PROFILE_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(profile_payload)
    save_json(path, manifest)
    return path


@contextmanager
def _exclusive(path, message):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(message) from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def continuation_lock(root):
    """One live continuation per logical campaign; the OS releases it on a crash.

    Locks live beside the run directory, so keep continuations of one campaign
    under the same parent directory.
    """
    root = Path(root).resolve()
    manifest = read_json(manifest_path(root))
    path = root.parent / ".campaign-locks" / (digest(manifest["session_id"]) + ".lock")
    return _exclusive(path, "Another continuation of this campaign is active")


def active_run(root):
    """Held by a live search for its whole run; a resume refuses an active directory."""
    return _exclusive(Path(root) / ACTIVE_LOCK, "This run directory is already active")


def _running(root):
    # Probe without creating files: preparation must never alter the ancestor run.
    path = Path(root) / ACTIVE_LOCK
    if not path.exists():
        return False
    with path.open() as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(handle, fcntl.LOCK_UN)
        return False


def inherit_settings(args):
    """A continuation inherits its protocol; explicit conflicting overrides fail."""
    root = args.resume_from.resolve()
    manifest = read_json(manifest_path(root))
    explicit = getattr(args, "explicit_options", ())
    if manifest["problem"] != args.problem:
        raise ValueError("Continuation must retain --problem; start an independent run to change it")
    for key in ("max_elites_per_island", "refresh_elites_per_island"):
        if getattr(args, key, None) is None:
            setattr(args, key, manifest.get(key))
    values = {key: manifest[name] for key, name in SETTINGS.items()}
    values["rationale_inclusion_probability"] = manifest["rationale_inclusion_probability"]
    components = league_components.from_manifest(manifest)
    if "--league-mode" in explicit and league_components.resolve(args) != components:
        raise ValueError("Continuation must retain --league-mode components; start a fresh campaign")
    values.update(league_schedule=components.schedule, league_score=components.score,
                  final_selection=components.final_selection)
    # A preset is only an input shorthand. Preserve its old metadata while
    # checking the canonical choices, including equivalent explicit spellings.
    args.league_mode = manifest.get("league_mode", "frozen")
    if components.needs_pairs:
        values["rating_prior_sigma"] = manifest["rating"]["prior_sigma"]
    if components.schedule == "island":
        values.update({f"rating_{key}": manifest["rating"][key] for key in ("top_k", "history")})
    if components.score == "rating":
        for key in ("max_elites_per_island", "refresh_elites_per_island"):
            if getattr(args, key, None) != manifest.get(key):
                raise ValueError("Rating continuation must retain its elite protocol; start a fresh campaign")
    values["parallel_proposals"] = manifest.get("parallel_proposals", 1)  # absent before batches existed
    values["infrastructure_attempts"] = manifest.get("infrastructure_attempts", 1)  # legacy: no retries
    values["feedback_max_bytes"] = manifest.get("feedback_max_bytes", LEGACY_FEEDBACK_BYTES)
    values["attach_failed_offspring"] = manifest.get("attach_failed_offspring", False)  # no backfill on legacy resumes
    values['repair_malformed_replies'] = manifest.get('repair_malformed_replies', False)
    values['attach_sibling_feedback'] = manifest.get('attach_sibling_feedback', False)
    # Absent before duplicates were refused; the prompt now states the rule, so it applies from here on.
    values["duplicate_regenerations"] = manifest.get("duplicate_regenerations", DEFAULT_DUPLICATE_REGENERATIONS)
    values["per_island_initialization"] = manifest.get("per_island_initialization", False)  # absent: one shared start
    calendar = schedule.from_manifest(manifest)
    if calendar.legacy_mode:
        values.update(iterations=None, epochs=calendar.legacy_epochs, iterations_per_epoch=calendar.legacy_width,
                      validation_mode=calendar.legacy_mode, validation_seed_interval=None, rescore_on=None,
                      league_refresh_interval=None)
    else:
        if {"--epochs", "--iterations-per-epoch", "--validation-mode"} & set(explicit):
            raise ValueError("Continuation uses an explicit schedule; legacy epoch/mode flags conflict")
        values.update(iterations=calendar.iterations, validation_seed_interval=calendar.validation_seed_interval,
                      rescore_on=calendar.rescore_on, league_refresh_interval=calendar.league_refresh_interval)
    values["archive_ties"] = calendar.archive_ties
    if manifest.get("league") is not None:
        values.update({f"league_{field.name}": manifest["league"][field.name] for field in fields(LeagueSettings)})
    values["final_repetitions"] = len(manifest["final_selection_seeds"])
    values["llm_config"] = Path(values["llm_config"])
    for key, value in values.items():
        option = "--" + key.replace("_", "-")
        supplied = getattr(args, key, None)
        if isinstance(value, Path) and supplied is not None:
            supplied = Path(supplied).resolve()
        if (option in explicit or "--no-" + option[2:] in explicit) and supplied != value:
            raise ValueError(f"Continuation must retain {option}; start an independent run to change it")
        setattr(args, key, value)
    supplied = getattr(args, "problem_settings", {})
    for key, option in getattr(args, "problem_options", {}).items():
        if option in explicit and supplied.get(key) != manifest["problem_settings"].get(key):
            raise ValueError(f"Continuation must retain {option}; start an independent run to change it")
    args.problem_settings = dict(manifest["problem_settings"])
    return manifest


def shortlist_programs(shortlist, programs, retain, admit):
    leading = {}
    for program in sorted(programs, key=lambda p: p.metrics["combined_score"], reverse=True):
        if admit(None, program, None):
            leading.setdefault(digest(program.code), program.code)
            if len(leading) == retain:
                break
    shortlist.update(leading)


def _intern_files(root, directory):
    """Keep standalone checkpoint layouts, sharing identical immutable files within this run."""
    store = root / "checkpoint_objects"
    files = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        key = sha256(path)
        blob = store / key[:2] / key[2:]
        blob.parent.mkdir(parents=True, exist_ok=True)
        path.chmod(0o400)  # never broaden access when sharing a blob between differently-created files
        reuse = blob.exists()  # one checkpoint publisher per run
        if reuse and sha256(blob) != key:
            raise ValueError("Checkpoint object hash mismatch")
        source, link = (blob, path.with_name(path.name + ".link")) if reuse else (path, blob)
        try:
            os.link(source, link)
        except OSError as error:
            # No hard links on this mount, or the blob hit its link-count limit:
            # the ordinary independently written checkpoint file is already complete.
            if error.errno not in (errno.EOPNOTSUPP, errno.EPERM, errno.EXDEV, errno.EMLINK, errno.ENOSYS):
                raise
        else:
            if reuse:
                link.replace(path)
        files[str(path.relative_to(directory))] = key
    return files


def save_checkpoint(root, database, shortlist, initial_code, completed, validation_seed, *, manifest_file=None,
                    league=None, rating=None, evaluation_context=None, offspring_notes=None, sibling_feedback=None):
    """Publish a new immutable boundary, then atomically advance the pointer."""
    root = Path(root)
    relative = Path("checkpoints") / f"{completed:06d}-{uuid.uuid4().hex}"
    directory = root / relative
    directory.mkdir(parents=True)
    database.save(str(directory / "database"), iteration=completed)
    (directory / "initial_policy.py").write_text(initial_code)
    if league is not None:
        save_json(directory / "league.json", league.state())
    if rating is not None:
        save_json(directory / "rating.json", rating.state())
    if offspring_notes is not None:
        offspring_notes.save(directory / 'failed_offspring')
    if sibling_feedback is not None:
        sibling_feedback.save(directory / 'sibling_feedback')
    (directory / "shortlist").mkdir()
    for code_hash, code in shortlist.items():
        if digest(code) != code_hash:
            raise ValueError("Invalid shortlist source hash")
        (directory / "shortlist" / f"{code_hash}.py").write_text(code)
    active_manifest = Path(manifest_file) if manifest_file is not None else manifest_path(root)
    state = {"manifest_sha256": sha256(active_manifest), "manifest_file": str(active_manifest.relative_to(root)),
             "completed_proposals": completed, "validation_seed": validation_seed,
             **({"evaluation_context": evaluation_context} if evaluation_context is not None else {}),
             "program_order": list(database.programs),
             "files": _intern_files(root, directory)}
    save_json(directory / "state.json", state)
    save_json(root / "checkpoint.json", {"directory": str(relative),
                                        "state_sha256": sha256(directory / "state.json")})


def _contained(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Checkpoint path escapes its directory")
    return path


def _programs(directory):
    programs = []
    for path in (directory / "programs").glob("*.json"):
        program = Program.from_dict(read_json(path))
        if path.stem != program.id:
            raise ValueError("Checkpoint program identity mismatch")
        programs.append(program)
    if not programs:
        raise ValueError("Empty continuation population")
    return programs


def verify_lineage(manifest):
    """Assessment/resume verifies immutable ancestor links, never their old code against current code."""
    seen = set()
    while "continuation" in manifest:
        link = manifest["continuation"]
        root = Path(link["parent_run"])
        path = _contained(root, link.get("parent_manifest_file", "manifest.json"))
        if path in seen or sha256(path) != link["parent_manifest_sha256"]:
            raise ValueError("Continuation ancestor manifest changed or lineage is cyclic")
        seen.add(path)
        for relative, expected in link["source_files"].items():
            source = _contained(root, relative)
            if source.exists() and sha256(source) == expected:
                continue
            # In-place continuation freezes the mutable status/pointer files'
            # exact bytes under revisions/; only those two names may resolve there.
            frozen = root.glob(f"revisions/*/source/{relative}") if relative in ("status.json", "checkpoint.json") else ()
            if not any(sha256(path) == expected for path in frozen):
                raise ValueError(f"Continuation ancestor artifact changed: {relative}")
        manifest = read_json(path)


def _backbone_upgrade(previous, current, allow):
    if previous == current:
        return None
    # Only reviewed checkpoint transitions are eligible. All other packages stay pinned.
    if (previous.get("openevolve") == "0.4.0" and current == {**previous, "openevolve": "0.4.1"}):
        if not allow:
            raise ValueError("Use --accept-backbone-upgrade in a new output directory to continue on OpenEvolve 0.4.1")
        return {"previous": "0.4.0", "current": "0.4.1"}
    raise ValueError("Continuation manifest mismatch: versions")


def prepare(root, current_manifest, accepted_changes=(), *, checkpoint=None, accept_protocol_change=False,
            accept_backbone_upgrade=False):
    """Validate artifacts/settings, record source drift, and never alter the ancestor run.

    accepted_changes is retained for caller compatibility; source hashes are informational.
    """
    root = Path(root).resolve()
    parent_path = manifest_path(root)
    parent = read_json(parent_path)
    status = read_json(root / "status.json")
    if (_running(root) or status["stage"] == "complete" or (root / "selection.json").exists()
            or list(root.glob("outer_*"))):
        raise ValueError("Resume requires a stopped, unfinished search without selection or outer assessment")
    verify_lineage(parent)
    if parent.get("authoring_policy", "bounded") != current_manifest.get("authoring_policy", "bounded"):
        raise ValueError("Continuation must retain its authoring policy")
    if parent.get("feedback_max_bytes", LEGACY_FEEDBACK_BYTES) != current_manifest.get("feedback_max_bytes", LEGACY_FEEDBACK_BYTES):
        raise ValueError("Continuation must retain feedback_max_bytes; start an independent run to change it")
    for key in ('attach_failed_offspring', 'attach_sibling_feedback', 'repair_malformed_replies'):
        if parent.get(key, False) != current_manifest.get(key, False):
            raise ValueError(f"Continuation must retain --{key.replace('_', '-')}; start a fresh campaign to change it")
    components = league_components.from_manifest(parent)
    if components != league_components.from_manifest(current_manifest):
        raise ValueError("Continuation must retain its league schedule, scorer and final selector; start a fresh campaign")
    if parent.get("validation_mode", "round") != current_manifest.get("validation_mode", "round"):
        raise ValueError("Continuation must retain validation_mode; start an independent run to change it")
    if "evaluation_schedule" in current_manifest and schedule.from_manifest(parent).to_dict() != current_manifest["evaluation_schedule"]:
        raise ValueError("Continuation must retain its evaluation schedule; start an independent run to change it")
    # Data, routing and scientific settings remain frozen. Source differences
    # are recorded in lineage but neither gate nor trigger evaluation.
    protocol_changes = {key: {"previous": parent.get(key), "current": current_manifest.get(key)}
                        for key in PROTOCOL_FIELDS if parent.get(key) != current_manifest.get(key)}
    if protocol_changes and not accept_protocol_change:
        raise ValueError("Explicit --accept-protocol-change is required for changed elite/refresh/final-selection/execution policy")
    upgrade = None
    for key, value in parent.items():
        if key == "versions":
            upgrade = _backbone_upgrade(value, current_manifest.get(key), accept_backbone_upgrade)
            continue
        if key in ("code_provenance", "continuation", "initialization", "scheduling") or key in protocol_changes:
            continue
        current_value = current_manifest.get(key)
        if key == "rating":
            # Preview bounds are informational, not a method setting. Keep
            # scorer settings, references and declared execution rules frozen.
            value = {name: item for name, item in value.items() if name != "game_budget"}
            current_value = {name: item for name, item in (current_value or {}).items() if name != "game_budget"}
        if current_value != value:
            raise ValueError(f"Continuation manifest mismatch: {key}")
    previous = parent["code_provenance"]
    current = current_manifest["code_provenance"]
    changes = {key: {"previous": previous.get(key), "current": current.get(key)}
               for key in sorted(previous.keys() | current.keys()) if previous.get(key) != current.get(key)}
    pointer = root / "checkpoint.json"
    if not pointer.exists():
        raise ValueError("Resume requires a checksummed checkpoint pointer")
    reference = read_json(pointer)
    if checkpoint is not None:
        selected = Path(checkpoint)
        directory = _contained(root, selected if not selected.is_absolute() else selected.relative_to(root))
        reference = {"directory": str(directory.relative_to(root)), "state_sha256": sha256(directory / "state.json")}
    directory = _contained(root, reference["directory"])
    if sha256(directory / "state.json") != reference["state_sha256"]:
        raise ValueError("Checkpoint state hash mismatch")
    state = read_json(directory / "state.json")
    if state["manifest_sha256"] != sha256(parent_path):
        raise ValueError("Checkpoint belongs to a different frozen manifest")
    for relative, expected in state["files"].items():
        if sha256(_contained(directory, relative)) != expected:
            raise ValueError(f"Checkpoint file hash mismatch: {relative}")
    actual = {str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file()} - {"state.json"}
    if actual != set(state["files"]):
        raise ValueError("Checkpoint file inventory mismatch")
    shortlist = {p.stem: p.read_text() for p in (directory / "shortlist").glob("*.py")}
    if not shortlist or any(digest(code) != key for key, code in shortlist.items()):
        raise ValueError("Checkpoint shortlist hash mismatch")
    if (directory / "league.json").exists() != (parent.get("league") is not None):
        raise ValueError("Checkpoint league state does not match the frozen league setting")
    league_state = read_json(directory / "league.json") if parent.get("league") else None
    rating_state = read_json(directory / "rating.json") if (directory / "rating.json").exists() else None
    if (rating_state is None and components.score == "rating" and "league_components" not in parent
            and components.schedule == "island" and league_state is not None and "games" in league_state):
        rating_state = league_state  # read-only upgrade of the original combined checkpoint
    if (rating_state is not None) != (components.score == "rating"):
        raise ValueError("Checkpoint rating state does not match its scorer")
    notes = directory / 'failed_offspring'
    if notes.is_symlink() or notes.is_dir() != parent.get('attach_failed_offspring', False):
        raise ValueError('Checkpoint failed-offspring notes do not match the frozen protocol')
    observations = directory / 'sibling_feedback'
    if observations.is_symlink() or observations.is_dir() != parent.get('attach_sibling_feedback', False):
        raise ValueError('Checkpoint sibling feedback does not match the frozen protocol')
    restored = {**state, "database": directory / "database", "shortlist": shortlist,
                "offspring_notes": notes if notes.is_dir() else None,
                "sibling_feedback": observations if observations.is_dir() else None,
                "initial_code": (directory / "initial_policy.py").read_text(),
                "league": league_state, "rating": rating_state,
                "source_files": {**{str((directory / key).relative_to(root)): value
                                    for key, value in state["files"].items()},
                                 str((directory / "state.json").relative_to(root)): reference["state_sha256"],
                                 "checkpoint.json": sha256(pointer)}}
    completed = restored["completed_proposals"]
    if not (0 <= completed <= parent["evolution_proposals"]
            and 0 <= status["completed_proposals"] <= parent["evolution_proposals"]):
        raise ValueError("Invalid continuation progress")
    # The committed checkpoint is authoritative: status can lag a publication,
    # or be ahead of an uncommitted slot. All prior calls remain accounted for.
    restored["lineage"] = {"parent_run": str(root), "parent_manifest_sha256": sha256(parent_path),
                           "parent_manifest_file": str(parent_path.relative_to(root)),
                           "protocol_changes": protocol_changes,
                           **({"backbone_upgrade": upgrade} if upgrade else {}),
                           "selected_checkpoint": str(restored["database"].relative_to(root)),
                           "completed_proposals": completed,
                           "parent_reported_completed_proposals": status["completed_proposals"],
                           "changed_implementation": changes,
                           "source_files": {**restored["source_files"], "status.json": sha256(root / "status.json"),
                                            **({str((parent_path.parent / PROFILE_FILE).relative_to(root)): parent["llm_profile_sha256"]}
                                               if "llm_profile_sha256" in parent else {}),
                                            **{str(p.relative_to(root)): sha256(p)
                                               for p in (root / USAGE_DIRECTORY).glob("*.json")},
                                            **{str(p.relative_to(root)): sha256(p)
                                               for p in (parent_path.parent / "evaluation_attempts").rglob("*") if p.is_file()}},

                           "unfinished_proposal": "Retry from committed population; prior calls remain in accounting"}
    restored["parent"] = root
    restored["parent_manifest_path"] = parent_path
    return restored


def load_database(restored, config, admit, *, population_strategy=None):
    database = ProgramDatabase(config.database, population_strategy=population_strategy or PopulationStrategy(admit=admit))
    programs = _programs(restored["database"])
    expected = {p.id for p in programs}
    metadata = read_json(restored["database"] / "metadata.json")
    members = set().union(*(set(group) for group in metadata["islands"]))
    references = (members | set(metadata["archive"])
                  | {p for p in [metadata.get("best_program_id"), *metadata["island_best_programs"]] if p}
                  | {p for grid in metadata["island_feature_maps"] for p in grid.values()})
    # Cell replacement can remove active membership while retaining a program
    # for lineage/inspiration. Restore that history, but never invent members or
    # repair dangling active indexes.
    if (not members or not members <= expected or not references <= expected
            or len(metadata["islands"]) != config.database.num_islands
            or set(restored["program_order"]) != expected or any(not admit(None, p, None) for p in programs)):
        raise ValueError("Invalid continuation population/indexes")
    database.load(str(restored["database"]))
    if set(database.programs) != expected or database.last_iteration != restored["completed_proposals"]:
        raise ValueError("Incomplete continuation population restore")
    database.programs = {key: database.programs[key] for key in restored["program_order"]}
    return database


def inherit_evidence(restored, evaluator):
    """Let the problem reuse its own caches; the harness never rewrites evidence."""
    inherit = getattr(evaluator, "inherit", None)
    source = restored["parent_manifest_path"].parent / "evidence"
    if inherit is not None and source.is_dir():
        inherit(source)


def inherit_attempts(restored, destination):
    """Retain the generic invocation history, including incomplete attempts, across continuations."""
    source = restored["parent_manifest_path"].parent / "evaluation_attempts"
    destination = Path(destination)
    if source.resolve() == destination.resolve() or not source.is_dir():
        return
    for path in source.rglob("*"):
        if not path.is_file():
            continue
        expected = restored["lineage"]["source_files"][str(path.relative_to(restored["parent"]))]
        if sha256(path) != expected:
            raise ValueError("Ancestor evaluation attempt changed before copy")
        target = destination / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise ValueError("Evaluation attempt identity already exists in continuation")
        shutil.copy2(path, target)


def inherit_accounting(restored, output):
    """Copy ledger records, not summaries; generation deduplication remains intact."""
    root = restored["parent"]
    if root.resolve() == Path(output).resolve():
        return  # physical ledger already contains every ancestor attempt
    for relative, expected in restored["lineage"]["source_files"].items():
        if Path(relative).parent != Path(USAGE_DIRECTORY):
            continue
        path = root / relative
        if sha256(path) != expected:
            raise ValueError("Ancestor API accounting changed before copy")
        destination = Path(output) / USAGE_DIRECTORY / f"inherited-{expected}.json"
        shutil.copy2(path, destination)
