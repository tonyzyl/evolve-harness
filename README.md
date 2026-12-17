# evolve-harness

An experimental harness for evolutionary program search built on [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve).

Define a task and a scoring function once, then vary how programs are generated, evaluated and selected. The harness records each run so you can compare search scores with performance on held-out data.

## What this fork adds

OpenEvolve provides the search engine, including MAP-Elites, island populations and parallel workers. The [harness](evolve_harness/) adds:

- A common [problem interface](evolve_harness/problem.py) for fixed objectives, competitive leagues and multi-file workspaces.
- Independent schedules for validation, rescoring and opponent selection.
- Sandboxed execution, resumable checkpoints and model usage tracking.

## Quick start

On Linux with [uv](https://docs.astral.sh/uv/) and [Bubblewrap](https://github.com/containers/bubblewrap) installed, run the offline example without an API key:

```bash
git clone https://github.com/tonyzyl/evolve-harness.git
cd evolve-harness
uv sync --python 3.12 --extra dev
.venv/bin/python -m pytest -q tests/harness/test_search.py::test_toy_campaign_selects_assesses_once_and_records_prompts
```

The example uses a scripted model to propose features for a regression problem. Real OpenEvolve workers evaluate four proposals, then the test checks that the selected features beat a linear baseline on unseen data.

To run your own experiment, start with the [problem templates](templates/problem/README.md) and [harness guide](HARNESS.md).

## Acknowledgments

This independent fork modifies OpenEvolve and its documentation. Credit for the original project goes to Asankhaya Sharma and the OpenEvolve contributors. See the [upstream README and citation](https://github.com/algorithmicsuperintelligence/openevolve/blob/3bbae63ca87276e072eef475fbd13a38d9cc3ae0/README.md#citation) and the [Apache 2.0 license](LICENSE).
