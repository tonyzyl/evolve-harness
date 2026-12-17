"""No network: accounting never turns unknown or conflicting charges into zero."""
import json

import pytest

from evolve_harness.llm.accounting import APIAttempt, summarize_usage, write_usage_summary, prompt_cache_usage


@pytest.mark.parametrize("extra,status,total", [
    ({"status": "pending", "generation_id": None, "cost_usd": None}, "partial", None),
    ({"status": "response", "generation_id": "gen-a", "cost_usd": .2}, "complete", .2),
    ({"status": "response", "generation_id": "gen-a", "cost_usd": .3}, "partial", None),
    ({"status": "error", "generation_id": "gen-b", "cost_usd": 0}, "complete", .2),
])
def test_summary_distinguishes_unknown_duplicate_conflicting_and_zero_cost(tmp_path, extra, status, total):
    directory = tmp_path / "api_usage"
    directory.mkdir()
    base = {"call_id": "a", "provider_host": "openrouter.ai", "generation_id": "gen-a",
            "status": "response", "cost_usd": .2}
    (directory / "a.json").write_text(json.dumps(base))
    (directory / "b.json").write_text(json.dumps({**base, **extra, "call_id": "b"}))
    result = summarize_usage(directory)
    assert result["cost_status"] == status and result["cost_usd"] == total
    assert result["api_attempts"] == 2
    assert result["prompt_cache"]["cached_tokens"]["tokens"] is None
    assert prompt_cache_usage({}) == {"cached_tokens": None, "cache_write_tokens": None}
    assert prompt_cache_usage({"prompt_tokens_details": {"cached_tokens": 0}}) == {
        "cached_tokens": 0, "cache_write_tokens": None,
    }
    # Cache counts share the cost ledger's generation-id deduplication, but
    # conflicting cache counts remain unknown independently of cost reporting.
    cache = {"prompt_tokens_details": {"cached_tokens": 10, "cache_write_tokens": 0}}
    (directory / "a.json").write_text(json.dumps({**base, "usage": cache}))
    (directory / "b.json").write_text(json.dumps({**base, "call_id": "b", "usage": cache}))
    repeated = summarize_usage(directory)["prompt_cache"]
    assert repeated["cached_tokens"]["tokens"] == 10
    assert repeated["cache_write_tokens"]["tokens"] == 0
    cache["prompt_tokens_details"]["cached_tokens"] = 11
    (directory / "b.json").write_text(json.dumps({**base, "call_id": "b", "usage": cache}))
    conflict = summarize_usage(directory)["prompt_cache"]["cached_tokens"]
    assert conflict["tokens"] is None and conflict["conflicting_units"] == 1
    (tmp_path / "manifest.json").write_text("frozen-manifest")
    write_usage_summary(tmp_path)
    assert (tmp_path / "manifest.json").read_text() == "frozen-manifest"


def test_pending_record_exists_before_request_and_survives_worker_loss(tmp_path):
    attempt = APIAttempt(tmp_path, model="test", session_id="opaque")
    attempt.__enter__()
    assert json.loads(attempt.path.read_text())["status"] == "pending"
    result = summarize_usage(tmp_path)
    assert result["statuses"]["pending"] == 1 and result["cost_usd"] is None


def test_failure_to_record_prevents_request(tmp_path):
    not_a_directory = tmp_path / "file"
    not_a_directory.write_text("blocked")
    with pytest.raises(OSError):
        with APIAttempt(not_a_directory, model="test", session_id="opaque"):
            pytest.fail("A request must not run without a durable pending record")
