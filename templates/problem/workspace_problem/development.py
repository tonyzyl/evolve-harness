"""Optional practice service for the policy template. Neither the baseline nor the scorer starts it."""
from contextlib import contextmanager
from dataclasses import replace

from evolve_harness.workspace import ServiceRequestRejected, WorkspaceService
from .policy import SensorPolicy


@contextmanager
def open_practice(lease):
    position = 0  # New state for every founder attempt / proposal. No scored data or game connection.
    def handle(operation, arguments):
        nonlocal position
        if arguments:
            raise ServiceRequestRejected()
        if operation == 'step':
            position += 1
        return {'position': position}
    yield handle


class PracticePolicy(SensorPolicy):
    def workspace(self, settings):
        return replace(super().workspace(settings), service=WorkspaceService(
            service_id='practice-counter', factory='workspace_problem.development:open_practice',
            operations={'step': 'Advance one position, with {}.', 'observe': 'Read the position, with {}.'},
            iter_walltime=60, shutdown_grace_seconds=2,
            max_calls=6, operation_limits={'step': 2}))


PROBLEM = PracticePolicy()
