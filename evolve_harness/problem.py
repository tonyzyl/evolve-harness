"""The contract between the harness and one optimization problem.

A problem owns its data, trusted evaluator, task text and optional final test.
The harness owns search, prompting, persistence, LLM access and accounting, and
never imports problem code except through a ``package.module:ATTRIBUTE`` spec.
That spec is also how spawned workers rebuild the evaluator.
"""
from __future__ import annotations

from functools import lru_cache
import importlib
import inspect
from pathlib import Path

from evolve_harness.league import LeagueSettings
from evolve_harness.prompting.compact import FEEDBACK_MAX_BYTES


class InvalidCandidate(ValueError):
    """A candidate fault: scored 0 and ineligible as a parent.

    Other evaluator exceptions are infrastructure failures: retry unchanged
    inputs up to the frozen attempt limit, then stop without a score. Problems
    must dispose of unsafe workers before returning/raising. Private debugging
    data never appears in str(error) or prompts. Only reason and an explicitly
    published short public_stage may accompany rejected edits in sibling prompts.
    """
    def __init__(self, reason, *, stage=None, details=None, worker_output=None, public_stage=None):
        super().__init__(reason)
        self.stage = stage
        self.public_stage = public_stage
        self.details = details or {}
        self.worker_output = worker_output


class Problem:
    """Subclass, then expose an instance as ``package.module:ATTRIBUTE``.

    ``make_evaluator`` returns an object with ``evaluate(code, seeds) ->
    (metrics, details)``. Metrics must contain ``combined_score`` in [0, 1],
    higher is better, plus every archive dimension; raise InvalidCandidate for
    candidate faults. 0 is a valid worst score; a missing, non-finite or
    out-of-range score is a problem bug that stops the campaign without retries.
    Only those metrics reach prompts: keep losses, labels and
    per-row results in local evidence. ``details["evaluation"]``, if present,
    names that evidence. ``details["feedback"]``, if present, is short text the
    problem itself generates from the evaluation. Its frozen ``feedback_max_bytes`` allowance
    defaults to 12,000 UTF-8 bytes; a problem can set it to None for no cap.
    Feedback is retained and shown with that program's fitness when it
    is a parent, until a refresh replaces it. Include only facts the trusted
    evaluator observes, never candidate-controlled output or held-out data.
    ``details["sibling_feedback"]`` is a separate optional string: returning it explicitly publishes
    this valid child's observation to later proposals from its direct parent. It is not copied from
    ``feedback``, summarized by a model, or shortened by the harness. Publish only search-validation
    facts suitable for that wider audience. An optional ``inherit(parent_evidence)`` method lets a
    continuation reuse caches from its ancestor's evidence directory.

    A two-player problem sets ``league`` to a ``LeagueSettings`` default and
    implements ``bootstrap_opponents``. Its evaluator is then called as
    ``evaluate(code, seeds, opponents)``, where ``opponents`` lists
    ``{"source_sha256", "code"}`` entries shared by every program in the round.
    Opponents are untrusted generated code. A metric ``opponent_eligible`` of
    0.0 keeps a valid program out of every league.
    """
    name = "problem"
    entrypoint = "solve(x)"        # required top-level function, as shown to the model
    candidate_noun = "program"     # used in repair/failure messages
    max_source_bytes = None  # No harness quota; problems may opt into a UTF-8 byte limit.
    feedback_max_bytes = FEEDBACK_MAX_BYTES  # Default; --feedback-max-bytes freezes a per-run override.
    # Archive coordinates -> bins. Each must be an evaluator metric, or one of
    # OpenEvolve's built-in code dimensions such as "complexity".
    archive_dimensions = {"complexity": 10}
    reference_score = 0.5          # the problem's reference fitness; None disables the gate
    reference_label = "reference"
    evaluation_timeout = 600       # wall seconds for one trusted evaluation, excluding LLM time
    template_dir = None            # custom diff_user.txt (also mixed_user.txt for rewrites); None uses the harness template
    league = None                  # LeagueSettings: two-player league search; None scores the objective alone
    supports_rating_league = False  # Canonical pair results for rating scoring and/or round-robin selection.

    def rating_protocol(self, settings):
        """JSON execution/scoring rules not already frozen in settings/provenance.

        Include engine/rule variants, decision and process limits, stochastic
        controls, opening-generator configuration and nondefault seating rules.
        This is part of game/cache
        identity; implementation source hashes alone remain informational.
        """
        return {}

    def rating_cases(self, settings, seeds, *, phase="search"):
        """JSON game cases, expanded by the problem (e.g. openings and policy RNG seeds).

        phase is "search" or "final", allowing a larger held-back comparison.
        Both seat orders are the default; rating_seat_orders may override them.
        Case identity must include all randomness controls; changing a seed alone must not be claimed
        to change a deterministic game's starting state. Never expose private seeds
        to a policy through this scheduling interface.
        """
        return [{"seed": seed} for seed in seeds]

    def rating_seat_count(self, settings, case):
        """Exact games per distinct pair for this case: 1 or 2 (default both).

        This count must not depend on future sources, so budget previews can use
        it before generation. It may vary by case, including search/final phase.
        Repetitions use distinct cases, not duplicate seat orders.
        """
        return 2

    def rating_seat_orders(self, settings, pair, case):
        """Declare ordered source hashes for each game of a two-player case.

        pair is a tuple of two source hashes in ascending order, independent of
        caller direction. Return rating_seat_count distinct permutations of it.
        Be deterministic in settings/pair/case; never use ambient RNG or mutable
        state. Declare any nondefault assignment algorithm and randomness controls
        in rating_protocol/settings so changed seating cannot silently reuse a run.
        The backend validates/materializes these orders; game-specific roles and
        randomization belong to the problem. Inputs contain no simulator handles.
        """
        return [list(pair), list(reversed(pair))]

    def rating_reference(self, settings):
        """Optional actual reference source for the held-back rating tournament.

        None means no gate. Numeric reference_score thresholds are not comparable
        to pool-relative fitness. The reference is an ordinary rated participant.
        """
        return None

    def add_arguments(self, parser):
        """Register problem CLI options; their values are the frozen problem settings."""

    def check_settings(self, settings):
        """Raise ValueError for invalid settings."""

    def describe(self, settings, seeds):
        """Validate settings and seeds without inference; return JSON facts for the manifest."""
        return {}

    def provenance(self, settings):
        """JSON hashes of data/environment that must not drift between search and assessment."""
        return {}

    def execution_protocol(self, settings):
        """Opaque JSON execution rules, frozen per run; changes require explicit continuation approval."""
        return {}

    def source_files(self):
        """Problem sources hashed into run code provenance, keyed by stable names.

        Defaults to the .py/.txt files directly in this class's package; override
        to add subpackages or shared modules (never run outputs or data).
        """
        package = Path(inspect.getfile(type(self))).resolve().parent
        return {str(path.relative_to(package.parent)): path for path in sorted(package.glob("*"))
                if path.is_file() and path.suffix in (".py", ".txt")}

    def system_message(self, currency):
        """Task and candidate API; place the harness ``currency`` sentence about score comparability."""
        raise NotImplementedError

    def workspace(self, settings):
        """Return a WorkspaceSpec to edit files and submit() (or declare typed arguments). None: single-file search."""
        return None

    def initial_request(self):
        """First-parent request; the harness appends its design-rationale request."""
        return (f"Design the first {self.candidate_noun} from scratch. There is no existing implementation to preserve.\n\n"
                "Return one complete, runnable Python module in a single ```python fenced block, including any "
                f"imports and def {self.entrypoint}. Do not return patches or a placeholder. This will become the "
                "first parent if it passes the same validity and held-out evaluation checks applied to later "
                "candidates; there is no minimum accuracy requirement for initialization.")

    def bootstrap_opponents(self, settings):
        """League problems: trusted opponent sources for the first round and any round without an eligible generated opponent."""
        raise NotImplementedError(f"{self.name} defines no bootstrap opponents")

    def make_evaluator(self, settings, evidence, *, attempts=None):
        """Trusted evaluator writing evidence under ``evidence``; ``attempts`` holds per-call private records.

        With ``--parallel-proposals`` above 1, evaluations run concurrently: proposals in
        separate worker processes, refresh and final selection in threads of the campaign
        process. ``evaluate`` must then be safe to call that way, and concurrent calls must
        not share a single-use external resource such as a game server.
        """
        raise NotImplementedError

    def make_final_evaluator(self, settings, evidence):
        """Final executor: evaluate for native selection, play_pairs for round-robin.

        None (default) reuses the search evaluator; selection is independent of
        the search scorer and never carries search ratings into a final fit.
        """
        return None

    def assess(self, output, manifest, code):
        """One-time final test; return JSON.

        code is None for a native numeric reference, but the frozen actual source
        for a round-robin reference, just as for a selected candidate.
        """
        raise NotImplementedError(f"{self.name} defines no final assessment")


@lru_cache(maxsize=None)
def load_problem(spec):
    module, separator, attribute = spec.partition(":")
    if not separator or not module or not attribute:
        raise ValueError("Problem spec must be package.module:ATTRIBUTE")
    problem = getattr(importlib.import_module(module), attribute)
    if not isinstance(problem, Problem):
        raise TypeError(f"{spec} is not an evolve_harness Problem instance")
    if not problem.archive_dimensions or not all(
            isinstance(key, str) and key.isidentifier() and type(bins) is int and bins > 1
            for key, bins in problem.archive_dimensions.items()):
        raise ValueError("archive_dimensions must map identifier metric names to integer bin counts > 1")
    if problem.league is not None and not isinstance(problem.league, LeagueSettings):
        raise TypeError("league must be None or a LeagueSettings instance")
    return problem
