"""Non-ML workspace: author one deployable policy with offline tools; score it in a separate sandbox."""
from pathlib import Path
import random
import sys

from evolve_harness.evaluation.sandbox import SandboxLimits, run_isolated
from evolve_harness.problem import Problem
from evolve_harness.workspace import SubmissionContract, WorkspaceSpec

SEED = 'def choose_action(obs):\n    return 0\n'
FIXTURE = 'from policy import choose_action\nassert choose_action({"sensor": 1}) in (0, 1)\nprint("fixture passed")\n'


class PolicyFiles(SubmissionContract):
    contract_id = 'single-policy-file'
    instructions = 'Submit exactly policy.py. Call submit() with no arguments.'

    def check_files(self, files, validated):
        if set(files) != {'policy.py'}:
            raise ValueError('Only policy.py is deployed; remove extra files before submitting')


class SensorPolicy(Problem):
    name, entrypoint, reference_score = 'sensor_policy', 'choose_action(obs)', None

    def workspace(self, settings):
        return WorkspaceSpec({'policy.py': SEED}, {'check.py': FIXTURE}, sys.prefix, f'stdlib-{sys.version.split()[0]}',
                             submission=PolicyFiles(), shell_seconds=10)

    def system_message(self, currency):
        return ('Choose 1 for a positive sensor reading and 0 otherwise. Edit policy.py. Check its interface with '
                f'PYTHONPATH=/work python /fixtures/check.py. {currency}')

    def make_evaluator(self, settings, evidence, *, attempts=None):
        return Evaluator(self.workspace(settings), self.max_source_bytes)


class Evaluator:
    def __init__(self, spec, limit):
        self.spec, self.limit = spec, limit

    def evaluate(self, code, seeds):
        files, _ = self.spec.unpack_submission(code, self.limit)
        readings = []
        for seed in seeds:
            magnitude = random.Random(seed).randint(1, 100)
            readings.extend([-magnitude, magnitude])
        def actions(values):
            if (not isinstance(values, list) or len(values) != len(readings) or
                    any(type(a) is not int or a not in (0, 1) for a in values)):
                raise ValueError('Expected one binary action per observation')
            return values
        predicted = run_isolated(Path(__file__).with_name('policy_worker.py'), files['policy.py'],
                                 [{'sensor': x} for x in readings], parse=actions,
                                 limits=SandboxLimits(cpu_seconds=5, wall_seconds=10))
        return {'combined_score': sum(a == (x > 0) for a, x in zip(predicted, readings)) / len(readings)}, {}


PROBLEM = SensorPolicy()
