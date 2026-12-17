"""The Problem contract and the configuration it drives; no inference or execution."""
import pytest

from evolve_harness.campaign.initialization import initial_request, parse_module
from evolve_harness.problem import InvalidCandidate, Problem, load_problem
from evolve_harness.prompting.rationale import RATIONALE_REQUEST
from evolve_harness.campaign.runner import currency, make_config
from harness_offline import INITIAL, SPEC

PROBLEM = load_problem(SPEC)
NOT_A_PROBLEM = object()


class NoDimensions(Problem):
    archive_dimensions = {}


EMPTY = NoDimensions()


@pytest.mark.parametrize("spec,error", [
    ("toy_problem.problem", ValueError), (":PROBLEM", ValueError),
    ("test_problem:NOT_A_PROBLEM", TypeError), ("test_problem:EMPTY", ValueError),
])
def test_problem_spec_is_validated(spec, error):
    with pytest.raises(error):
        load_problem(spec)


def test_contract_drives_prompts_limits_archive_and_timeouts():
    assert load_problem(SPEC) is PROBLEM
    assert set(PROBLEM.source_files()) == {"toy_problem/__init__.py", "toy_problem/problem.py", "toy_problem/worker.py"}
    request = initial_request(PROBLEM)
    assert "def features(x)" in request and request.endswith("\n\n" + RATIONALE_REQUEST)
    config = make_config(42, problem=PROBLEM, num_islands=3, max_elites_per_island=2, refresh_elites_per_island=1)
    assert config.max_code_bytes == 16000 and config.max_code_length is None and config.language == "python"
    assert config.database.feature_dimensions == ["feature_count"] and config.database.feature_bins == {"feature_count": 8}
    assert config.database.archive_size == 6 and config.max_tasks_per_child == 16
    assert config.duplicate_regenerations == 1  # the default: one further reply after a duplicate
    assert config.repair_malformed_replies
    assert config.evaluator.timeout == 3 * PROBLEM.evaluation_timeout + 2 * (3 * 600 + 2 * 5)
    assert make_config(42, problem=PROBLEM, infrastructure_attempts=1,
                       duplicate_regenerations=0).evaluator.timeout == PROBLEM.evaluation_timeout + 3 * 600 + 2 * 5
    with pytest.raises(ValueError, match="Duplicate regenerations"):
        make_config(42, problem=PROBLEM, duplicate_regenerations=-1)
    assert currency(partial_refresh=True) in config.prompt.system_message
    assert currency() in make_config(42, problem=PROBLEM).prompt.system_message
    assert not config.prompt.use_template_stochasticity and not config.enforce_evolve_blocks


def test_initial_module_parsing_uses_the_problem_entrypoint_and_source_cap():
    assert parse_module(f"```python\n{INITIAL}```", entrypoint="features(x)", max_bytes=16000) == INITIAL
    at_limit = INITIAL + "#" + "x" * (16000 - len(INITIAL.encode()) - 2) + "\n"
    assert parse_module(f"```python\n{at_limit}```", entrypoint="features(x)", max_bytes=16000) == at_limit
    # The reply envelope is not a source budget. Even a finite problem cap only counts the module.
    assert parse_module('notes ' * 20_000 + f"```python\n{INITIAL}```", entrypoint='features(x)', max_bytes=16000) == INITIAL
    large = INITIAL + '# ' + 'λ' * 64_001 + '\n'
    assert parse_module(f"```python\n{large}```", entrypoint='features(x)', max_bytes=None) == large
    for response, message in [
        (f"```python\n{at_limit}#\n```", "16000-byte"),
        ("```python\ndef featurize(s):\n    pass\n```", r"features\(x\)"),
        (f"```python\n{INITIAL}```\n```python\n{INITIAL}```", "exactly one"),
        ("```python\ndef features(x:\n```", "syntax"),
    ]:
        with pytest.raises(InvalidCandidate, match=message):
            parse_module(response, entrypoint="features(x)", max_bytes=16000)
