"""Small multi-file ML example: editable model and training rule, externally owned state/steps/score."""
import json
import math
from pathlib import Path
import random
import shlex
import sys

from evolve_harness.ml.submission import TrainingSubmission
from evolve_harness.problem import InvalidCandidate, Problem
from evolve_harness.workspace import WorkspaceSpec
from evolve_harness.workspace.shell import shell

HERE = Path(__file__).resolve().parent
FIXTURE = 'from model import predict\nfrom training import direction\nassert isinstance(direction(0., 1., 2.), (float, int))\nprint("fixture passed")\n'


class Regression(Problem):
    name = 'workspace_regression'
    archive_dimensions = {'complexity': 4}
    reference_score = None
    evaluation_timeout = 120

    def workspace(self, settings):
        sources = {p.name: p.read_text() for p in sorted((HERE / 'seed').glob('*.py'))}
        return WorkspaceSpec(sources, {'check.py': FIXTURE}, sys.prefix, f'stdlib-{sys.version.split()[0]}',
                             submission=TrainingSubmission(batch_size=2, optimizer_steps=2, max_examples=8))

    def system_message(self, currency):
        return f'Fit a scalar regression. Edit model.py or training.py, including the update direction. The runner averages per-example directions and owns the weight. Check with PYTHONPATH=/work python /fixtures/check.py. {currency}'

    def make_evaluator(self, settings, evidence, *, attempts=None):
        return Evaluator(self.workspace(settings), self.max_source_bytes)


class Evaluator:
    def __init__(self, spec, limit):
        self.spec, self.limit = spec, limit

    def invoke(self, files, expr, count):
        # Only sanitized arguments, never labels for validation or an evaluator handle.
        script = 'import json; from model import predict; from training import direction; print(json.dumps(' + expr + '))'
        response = shell(files, {}, 'python -c ' + shlex.quote(script), venv=self.spec.venv,
                         limit=self.limit, seconds=20)  # Scoring deadline, independent of Bash authoring.
        try:
            values = json.loads(response['output'])
            if (response['exit_code'] or not isinstance(values, list) or len(values) != count or
                    not all(type(v) in (int, float) and math.isfinite(v) for v in values)):
                raise ValueError()
        except (KeyError, ValueError, OverflowError):
            raise InvalidCandidate('Invalid workspace fixture output') from None
        return values

    def evaluate(self, code, seeds):
        files, plan = self.spec.unpack_submission(code, self.limit)
        errors = []
        for seed in seeds:
            rng, w = random.Random(seed), 0.
            for _ in range(plan.optimizer_steps):
                xs = [rng.uniform(-1, 1) for _ in range(plan.effective_batch)]
                draws = [(x, 2*x) for x in xs]
                ds = self.invoke(files, f'[direction({w!r}, x, y) for x,y in {draws!r}]', len(xs))
                w += sum(ds) / len(ds)
            xs = [rng.uniform(-1, 1) for _ in range(12)]
            preds = self.invoke(files, f'[predict({w!r}, x) for x in {xs!r}]', len(xs))
            errors.append(sum(abs(y - 2*x) for x, y in zip(xs, preds)) / len(xs))
        return {'combined_score': 1 / (1 + sum(errors)/len(errors))}, {}


PROBLEM = Regression()
