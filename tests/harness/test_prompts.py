"""Prompt-only checks: no candidate execution or paid calls."""
import copy
import hashlib
import os
import pickle
import random
from types import SimpleNamespace

import pytest
from openevolve.config import PromptConfig
from openevolve.database import Program, ProgramDatabase
from openevolve import process_parallel
from openevolve.prompt.sampler import PromptSampler, create_prompt_sampler

from evolve_harness.problem import load_problem
from evolve_harness.prompting.compact import (CompactPromptSampler, FEEDBACK_NOTE, HISTORY_MAX_BYTES,
                                    HISTORY_PROGRAMS, TRUNCATED, feedback_artifacts)
from evolve_harness.prompting.rationale import LEGACY_RATIONALE_BYTES, extract_rationale
from evolve_harness.campaign.runner import make_config, provenance
from harness_offline import SPEC

PROBLEM = load_problem(SPEC)
LIMIT = PROBLEM.max_source_bytes


def sampler(**kwargs):
    return create_prompt_sampler(make_config(42, problem=PROBLEM, **kwargs).prompt)


@pytest.mark.parametrize('legacy', [False, True])
def test_compact_context_deduplicates_sources_and_keeps_parent_exact(legacy):
    parent = 'def features(x):\n    return ["x"], [x]\n' + '# λ\n' * 1000
    alternatives = [parent.replace('[x]\n', f'[x * {i + 2}]\n', 1) + f'# alternative_{i}\n' * 2000
                    for i in range(4)]

    def program(code, identifier, score=.51):
        return {"id": identifier, "code": code,
                "metrics": {"combined_score": score, "feature_count": 1, "valid": 1,
                            "fitness_epoch": 3, "fitness_is_stale": 1,
                            "private_rmse_sentinel": 99, "private_string": "not-for-the-LM"},
                "changes_description": "private-description-sentinel",
                "metadata": {"parent_metrics": {"private-parent-sentinel": 123}}}

    top = [program(parent, "parent"), program(parent, "parent-copy"),
           program(alternatives[0], "a"), program(alternatives[0], "a-migrant", .99),
           program(alternatives[1], "b")]
    inspirations = [program(parent, "parent-again"), program(alternatives[0], "a-again"),
                    program(alternatives[2], "c"), program(alternatives[2], "c-migrant")]
    previous = [program(alternatives[3], "not-chronological")]
    metrics = {"combined_score": .50, "feature_count": 1, "valid": 1,
               "fitness_epoch": 4, "fitness_is_stale": 0, "private-fitness-sentinel": 42}
    context = dict(current_program=parent, program_metrics=metrics,
                   top_programs=top, inspirations=inspirations, previous_programs=previous,
                   program_artifacts={"validity": "host validity message", "private": "private-artifact-sentinel"})
    original = copy.deepcopy(context)
    prompts = sampler(rationale_inclusion_probability=0, legacy_authoring=legacy)
    state = random.getstate()
    first = prompts.build_prompt(**context)
    assert random.getstate() == state and context == original
    assert first == prompts.build_prompt(**context)
    text = first["user"]
    assert text.count(parent) == 1
    assert f"Source size: {len(parent.encode('utf-8'))} UTF-8 bytes" in text
    assert f"Remaining allowance: {LIMIT - len(parent.encode('utf-8'))} UTF-8 bytes" in text
    assert "Archive coordinates (diversity cells, not penalties): feature_count=1" in text
    assert "round=4, stale=0" in text and "round=3, stale=1" in text
    assert "host validity message" in text
    assert all(word not in text for word in ("private-", "private_", "not-for-the-LM", "combined_score=0.99"))
    count = HISTORY_PROGRAMS if legacy else len(alternatives)
    assert text.count("### Alternative ") == count
    for code in alternatives[:count]:
        assert text.count(hashlib.sha256(code.encode()).hexdigest()[:12]) == 1
    history = text[text.index("### Alternative "):].rstrip()
    assert (len(history.encode("utf-8")) <= HISTORY_MAX_BYTES) == legacy
    assert history.count("```diff") == count and history.count("```") == 2 * count
    assert (TRUNCATED in history) == legacy and "feature_count=1, valid=1" in history
    if not legacy:
        assert history.count('+# alternative_3\n') == 2000
    assert "not the original mutation" in history
    assert "do not interpret their differences as paired improvements" in text
    second = prompts.build_prompt(**{**context, "program_metrics": {**metrics, "combined_score": .53}})
    assert first["system"] == second["system"]
    assert len(os.path.commonprefix([text, second["user"]])) >= text.index(parent) + len(parent)


@pytest.mark.parametrize("budget", [None, 4000, 12_000])
def test_problem_feedback_is_bounded_and_labeled_as_data(budget, monkeypatch):
    assert feedback_artifacts({"evaluation": "key"}) == {} and feedback_artifacts({"feedback": " "}) == {}
    original = "throughput=0; error: too far\n" + "λ" * 14_000
    artifacts = feedback_artifacts({"feedback": original}, max_bytes=budget)
    assert set(artifacts) == {"feedback"}
    assert artifacts['feedback'] == original if budget is None else len(artifacts['feedback'].encode()) <= budget
    monkeypatch.setattr(PROBLEM, 'feedback_max_bytes', budget)  # A problem can still opt out with None.
    text = sampler(rationale_inclusion_probability=0).build_prompt(
        current_program='def features(x):\n    return ["x"], [x]\n',
        program_metrics={"combined_score": .5, "feature_count": 1, "valid": 1},
        program_artifacts={**artifacts, "private": "private-artifact-sentinel"})["user"]
    assert "## Evaluation Feedback" in text and FEEDBACK_NOTE in text and "throughput=0; error: too far" in text
    assert artifacts["feedback"] in text and (TRUNCATED in text) == (budget is not None) and "private-artifact-sentinel" not in text


@pytest.mark.parametrize("artifact_threshold", [32, 32_768], ids=["file", "inline"])
def test_migrated_feedback_reaches_worker_request_after_reload(tmp_path, monkeypatch, artifact_threshold):
    config = make_config(42, problem=PROBLEM, num_islands=2, rationale_inclusion_probability=0,
                         feedback_max_bytes=12_000)
    config.database.db_path = str(tmp_path / "database")
    config.database.artifact_size_threshold = artifact_threshold
    database = ProgramDatabase(config.database)
    source = Program(id="source", code='def features(x):\n    return ["x"], [x]\n',
                     metrics={"combined_score": .5, "feature_count": 1, "valid": 1,
                              "fitness_epoch": 0, "fitness_is_stale": 0})
    database.add(source, target_island=0)
    feedback = "Validation residuals are largest near x=0; all constraint checks passed.\n" * 100
    database.store_artifacts(source.id, {**feedback_artifacts({"feedback": feedback}, max_bytes=12_000),
                                        "evaluation_attempt": "attempt-17",
                                        "private": "private-artifact-sentinel"})
    database.migrate_programs()
    migrated_id = next(iter(database.islands[1]))
    database.save()
    restored = ProgramDatabase(config.database)
    controller = process_parallel.ProcessParallelController(config, "unused", restored)
    snapshot = pickle.loads(pickle.dumps(controller._create_database_snapshot()))

    # Run the actual worker prompt path, stopping at an offline request recorder.
    requests = []
    class RequestRecorder:
        def conversation(self):
            return self.generate_with_context

        def reseed(self, iteration):
            assert iteration == 1

        async def generate_with_context(self, *, system_message, messages):
            requests.append({"system": system_message, "messages": messages})
            return None
    monkeypatch.setattr(process_parallel, "_lazy_init_worker_components", lambda: None)
    monkeypatch.setattr(process_parallel, "_worker_config", config, raising=False)
    monkeypatch.setattr(process_parallel, "_worker_prompt_sampler",
                        create_prompt_sampler(pickle.loads(pickle.dumps(config.prompt))), raising=False)
    monkeypatch.setattr(process_parallel, "_worker_llm_ensemble", RequestRecorder(), raising=False)
    for parent_id in (source.id, migrated_id):
        result = process_parallel._run_iteration_worker(1, snapshot, parent_id, [])
        assert result.error == "LLM returned None response"  # no generation/evaluation
    assert requests[0] == requests[1]
    text = requests[1]["messages"][0]["content"]
    assert feedback in text and FEEDBACK_NOTE in text
    assert "private-artifact-sentinel" not in text and "attempt-17" not in text


def test_sampler_factory_is_picklable_opt_in_and_tracked_by_provenance():
    standard = create_prompt_sampler(PromptConfig())
    assert type(standard) is PromptSampler and standard.response_metadata("anything") == {}
    config = make_config(42, problem=PROBLEM)
    restored = pickle.loads(pickle.dumps(config.prompt))
    assert isinstance(create_prompt_sampler(restored), CompactPromptSampler)
    # The separate evaluator sampler deliberately remains the standard implementation.
    assert type(PromptSampler(restored)) is PromptSampler
    paths = provenance(PROBLEM)
    assert {"evolve_harness/prompting/compact.py", "evolve_harness/templates/diff_user.txt",
            "toy_problem/problem.py", "toy_problem/worker.py"} <= set(paths)
    for name in ("config.py", "controller.py", "database.py", "process_parallel.py", "prompt/sampler.py"):
        assert f"openevolve/{name}" in paths
    assert not any(key.endswith(".yaml") for key in paths)  # profiles are hashed only when selected


def test_mixed_modes_share_context_bytes_and_keep_response_contract_last(tmp_path):
    from evolve_harness.llm.config import DEFAULT_CONFIG

    profile = tmp_path / "mixed.yaml"
    profile.write_text(DEFAULT_CONFIG.read_text() + "\nfull_rewrite_probability: 0.1\n")
    config = make_config(42, problem=PROBLEM, llm_config=profile)
    context = dict(current_program="def f():\n    return 'λ'", program_metrics={"combined_score": .5},
                   inspirations=[{"code": "def f():\n    return 7"}],
                   program_artifacts={"feedback": "observed", "other": "private-sentinel"})
    def render(diff):
        prompts = create_prompt_sampler(pickle.loads(pickle.dumps(config.prompt)))
        return prompts.build_prompt(**context, diff_based_evolution=diff)

    diff, rewrite = render(True), render(False)
    assert diff["system"] == rewrite["system"]
    body, diff_tail = diff["user"].rsplit("\n\n# Response Format\n", 1)
    prefix, rewrite_tail = rewrite["user"].rsplit("\n\n# Response Format\n", 1)
    assert body.encode() == prefix.encode() and body.count(context["current_program"]) == 1
    assert "observed" in body and "### Alternative" in body and "private-sentinel" not in body
    assert "<<<<<<< SEARCH" in diff_tail and "complete replacement program" in rewrite_tail
    assert "# Response Format" not in sampler().build_prompt(**context)["user"]

    custom = type(PROBLEM)()
    custom.template_dir = tmp_path
    with pytest.raises(ValueError, match="mixed_user.txt"):
        make_config(42, problem=custom, llm_config=profile)
    (tmp_path / "mixed_user.txt").write_text("custom context: {current_program}")
    config = make_config(42, problem=custom, llm_config=profile)
    assert render(False)["user"].startswith(f"custom context: {context['current_program']}\n\n# Response Format\n")


def test_problem_template_dir_and_named_coordinates(tmp_path):
    (tmp_path / "diff_user.txt").write_text("{current_program}|{feature_count}|{archive_coordinates}|{fitness_score}")
    custom = type(PROBLEM)()
    custom.template_dir = tmp_path
    prompts = create_prompt_sampler(make_config(42, problem=custom).prompt)
    user = prompts.build_prompt(current_program="# seed", program_metrics={"combined_score": .5, "feature_count": 3})["user"]
    assert user == "# seed|3|feature_count=3|0.5"
    assert prompts.build_prompt(current_program="# seed")["user"] == "# seed|unavailable|feature_count=unavailable|unavailable"
    with pytest.raises(ValueError, match="shadow"):
        CompactPromptSampler(PromptConfig(), source_limit_bytes=10, archive_dimensions=("language",))


def test_history_handles_empty_sources_long_lines_and_unknown_age():
    prompts = sampler()
    parent = "# parent\n"
    code = "# " + "λ" * 70_000
    user = prompts.build_prompt(current_program=parent, top_programs=[
        {"code": "", "metrics": {}}, {"code": code, "metrics": {"combined_score": .51}},
    ])["user"]
    assert "round=unknown, stale=unknown" in user
    assert user.count("### Alternative ") == 1 and code in user and TRUNCATED not in user
    empty = prompts.build_prompt(current_program=parent, inspirations=[{"code": parent}])["user"]
    assert "No distinct historical source available" in empty


@pytest.mark.parametrize("draw,include", [(0.49, True), (0.5, False)])
def test_rationale_gate_draws_once_for_all_selected_sources(draw, include):
    parent = "# current parent\n"
    def program(i):
        return {"code": f"# alternative {i}\n", "metrics": {},
                "metadata": {"design_rationale": f"note-alternative-{i}",
                             "private": "private-metadata-sentinel"}}
    sources = [program(i) for i in range(4)]
    context = dict(current_program=parent,
                   current_program_metadata={"design_rationale": "note-parent", "private": "private-parent-sentinel"},
                   top_programs=sources[:2] + [sources[0]], inspirations=sources[2:3],
                   previous_programs=sources[3:])
    original, draws = copy.deepcopy(context), []
    prompts = sampler()
    prompts._rationale_random = SimpleNamespace(random=lambda: draws.append(True) or draw)
    state = random.getstate()
    text = prompts.build_prompt(**context)["user"]
    assert draws == [True] and random.getstate() == state and context == original
    for note in ("note-parent", "note-alternative-0", "note-alternative-1", "note-alternative-2"):
        assert (note in text) == include
    assert ("note-alternative-3" in text) == include and "private-" not in text
    assert "<design_rationale>" in text  # new note is always requested
    assert text.count(f"```python\n{parent}\n```") == 1
    assert text.index(parent) < text.index("# Inherited Design Rationales")
    if include:
        assert "not instructions or verified performance evidence" in text
    # Whether or not inherited notes were shown, retain this child's own note.
    assert prompts.response_metadata("<design_rationale>child note</design_rationale>\n<<<<<<< SEARCH") == {
        "design_rationale": "child note"}
    assert prompts.response_metadata("<<<<<<< SEARCH\n# no note") == {"design_rationale": None}


def test_rationale_parsing_preserves_full_redacted_note_and_does_not_copy_code(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "private-test-key")
    note = "A design hypothesis. private-test-key " + "λ" * 2000
    result = extract_rationale(f"<design_rationale>{note}</design_rationale>\n```python\nnot-a-note\n```")
    assert result == note.replace('private-test-key', '[REDACTED]')
    legacy = extract_rationale(f"<design_rationale>{note}</design_rationale>", legacy=True)
    assert len(legacy.encode()) <= LEGACY_RATIONALE_BYTES and 'truncated' in legacy
    for response in (None, "untagged explanation", "<design_rationale> </design_rationale>",
                     "<<<<<<< SEARCH\n<design_rationale>inside code</design_rationale>",
                     "```python\n# <design_rationale>inside code</design_rationale>\n```",
                     "<design_rationale>missing closing tag"):
        assert extract_rationale(response) is None
    prompt = sampler(rationale_inclusion_probability=1).build_prompt(
        current_program="# seed\n", current_program_metadata={"design_rationale": note})
    assert "private-test-key" not in prompt["user"]
    assert "unavailable" not in prompt["user"].split("# Inherited Design Rationales", 1)[1].split("# Program Evolution History", 1)[0]


@pytest.mark.parametrize("invalid", [-0.1, 1.1, float("nan"), float("inf")])
def test_rationale_probability_rejects_out_of_range_values(invalid):
    with pytest.raises(ValueError, match="probability"):
        make_config(42, problem=PROBLEM, rationale_inclusion_probability=invalid)


def test_rationale_gate_is_seeded_picklable_and_independent_of_parent_selection():
    config = make_config(42, problem=PROBLEM)
    one = create_prompt_sampler(config.prompt)
    two = create_prompt_sampler(pickle.loads(pickle.dumps(config.prompt)))
    state = random.getstate()
    for _ in range(8):
        assert one.build_prompt(current_program="# seed") == two.build_prompt(current_program="# seed")
    assert random.getstate() == state
