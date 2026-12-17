"""Runs only in the scored sandbox. Inputs contain observations, not expected actions."""
import json
from runpy import run_path


if __name__ == '__main__':
    policy = run_path('/candidate.py')['choose_action']
    with open('/input.json') as inputs:
        actions = [policy(obs) for obs in json.load(inputs)]
    with open('/output/result.json', 'w') as outputs:
        json.dump(actions, outputs, allow_nan=False)
