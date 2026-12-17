# Problem template

`toy_problem` evolves `features(x)` for a least-squares model of a 1-D signal. It is CPU-only and runs in seconds, so it doubles as the harness's end-to-end test problem.

`workspace_problem.policy:PROBLEM` is a non-ML policy workspace. The agent reads, edits and checks `policy.py` using offline tools, then calls **`submit()`**. Only that file is deployed; the separate scorer runs it in isolation. Preview it with `PYTHONPATH=templates/problem .venv/bin/python -m evolve_harness --problem workspace_problem.policy:PROBLEM --output runs/policy-preview` (no API calls). `tests/harness/test_workspace_submission.py` exercises the editing loop, a rejected submit, scoring and resume without inference.

`workspace_problem.development:PROBLEM` adds a private `step`/`observe` practice counter to the policy template. It shows how to implement a trusted stateful service without changing `submit()` or the scorer. It uses the default **50 KiB per request and per response**. The time and operation quotas are example settings only; the ordinary policy template remains offline.

`workspace_problem.problem:PROBLEM` demonstrates an optional training submission: the supplied seed contains model and trainer code, and the agent also supplies `batch_size` and `optimizer_steps`. See `tests/harness/test_workspace.py` for a trainer-only edit and `HARNESS.md` for defining your own submit arguments.

To start a new problem, copy the applicable template into your own project, rename it, and replace the data, evaluator, task text and sandbox worker. The contract is described in `HARNESS.md` at the repository root.
