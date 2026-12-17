"""Opt-in, per-authoring-session development capability. Nothing is started on import or preview."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

from evolve_harness.storage.records import SECRET_ENVIRONMENT, digest, private_text, redact_json
from evolve_harness.workspace.visibility import MAX_BYTES as DEFAULT_FRAME_BYTES

GUEST_DIR = '/dev-service'
HERE = Path(__file__).resolve().parent


@dataclass(frozen=True, kw_only=True)
class WorkspaceService:
    """Problem-owned trusted factory, public operation descriptions and explicitly sized transport.

    factory is a module:attribute, not a URL or a guest-provided executable. It is called once with a
    ServiceLease; its context manager yields handle(operation, arguments) -> public finite JSON data.
    No candidate code should ever run in that handler. Remote resources must enforce the supplied expiry
    independently. Local descendants and lease scratch belong to the independent Linux guardian.
    """
    service_id: str
    factory: str
    operations: dict[str, str]
    iter_walltime: int  # Seconds per service-enabled authoring attempt, including startup and model waits.
    shutdown_grace_seconds: int
    # Omitted: use the frozen value on continuation, or 50 KiB on a new run. Never unbounded.
    request_bytes: int | None = None
    response_bytes: int | None = None
    max_calls: int | None = None
    operation_limits: dict[str, int] = field(default_factory=dict)
    rules: dict = field(default_factory=dict)
    private_env: tuple[str, ...] = ()  # Host-only deployment bindings. Never expose names/values to the guest.

    _legacy_walltime_name: bool = field(default=False, repr=False)  # Runner only: frozen manifests and prompts.

    def public(self):
        def positive(v):
            return type(v) is int and v > 0
        def quota(v):
            return type(v) is int and v >= 0
        mod, _, attr = self.factory.partition(':') if isinstance(self.factory, str) else ('', '', '')
        if not attr.isidentifier() or not all(p.isidentifier() for p in mod.split('.')):
            raise ValueError('Development service factory must be package.module:attribute')
        if not isinstance(self.service_id, str) or not self.service_id.strip() or not isinstance(self.rules, dict):
            raise ValueError('Development service needs a stable public identity and JSON rules')
        if (not isinstance(self.operations, dict) or not self.operations or
                not all(isinstance(k, str) and re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', k)
                        and isinstance(v, str) and v.strip() for k, v in self.operations.items())):
            raise ValueError('Declare named development operations with public descriptions')
        request = DEFAULT_FRAME_BYTES if self.request_bytes is None else self.request_bytes
        response = DEFAULT_FRAME_BYTES if self.response_bytes is None else self.response_bytes
        if (not all(positive(v) for v in (self.iter_walltime, request, response, self.shutdown_grace_seconds)) or
                self.max_calls is not None and not quota(self.max_calls) or
                not isinstance(self.operation_limits, dict) or not self.operation_limits.keys() <= self.operations.keys() or
                not all(map(quota, self.operation_limits.values()))):
            raise ValueError('Invalid development service iter_walltime, frame size, call quota or shutdown grace')
        if (not isinstance(self.private_env, tuple) or not all(isinstance(k, str) and k.isascii() and k.isidentifier()
                for k in self.private_env) or len(set(self.private_env)) != len(self.private_env) or
                not SECRET_ENVIRONMENT.isdisjoint(self.private_env)):
            raise ValueError('Invalid service binding names; model-provider credentials are never forwarded')
        walltime_key = 'lease_seconds' if self._legacy_walltime_name else 'iter_walltime'
        public = {'id': self.service_id, 'operations': dict(self.operations), 'rules': self.rules,
                  walltime_key: self.iter_walltime, 'request_bytes': request,
                  'response_bytes': response, 'max_calls': self.max_calls,
                  'operation_limits': self.operation_limits, 'shutdown_grace_seconds': self.shutdown_grace_seconds}
        detached = json.loads(json.dumps(public, ensure_ascii=False, allow_nan=False).encode())
        if detached != public or redact_json(public) != public:
            raise ValueError('Service declaration must be public JSON without credentials')
        return detached

    def for_continuation(self, frozen):
        # Inherit only omitted limits; the runner still compares the whole protocol and rejects explicit drift.
        inherited = {k: frozen[k] for k in ('request_bytes', 'response_bytes') if k in frozen and getattr(self, k) is None}
        return replace(self, _legacy_walltime_name='lease_seconds' in frozen, **inherited)

    def protocol(self):
        return {**self.public(), 'factory_sha256': digest(self.factory), 'transport': 'private-unix-json-line',
                **({'binding_names_sha256': digest(json.dumps(self.private_env))} if self.private_env else {})}


@dataclass(frozen=True)
class ServiceLease:
    lease_id: str
    expires_at: float  # UTC epoch seconds; an external resource authority must honor this deadline.
    scratch: Path
    rules: dict
    bindings: dict = field(repr=False)


class ServiceRequestRejected(ValueError):
    """Handler rejects a development action. Its exception text is private, not returned to Bash."""


class ServiceTimeout(TimeoutError):
    """A framework authoring deadline, NOT a provider timeout or evidence about a model reply."""
    kind: str


class AuthoringLeaseExpired(ServiceTimeout):
    kind = 'authoring_lease_expired'


class DevelopmentBashTimedOut(ServiceTimeout):
    kind = 'bash_timed_out'


async def with_service(spec, directory, author):
    """Run author(private_socket_path) under an external, non-renewable lease. No service in scored workers."""
    public = spec.public()
    deadline = time.monotonic() + spec.iter_walltime
    bindings = {}
    for name in spec.private_env:
        value = os.environ.get(name)
        if not value or private_text(value) != value:
            raise RuntimeError('Private development binding missing or contains model-provider credentials')
        bindings[name] = value  # Private startup channel only: not argv, child environments or a config file.
    payload = {'service': public, 'factory': spec.factory, 'bindings': bindings,
               'path': [os.path.abspath(p) for p in sys.path],
               'deadline': deadline, 'usage': str(Path(directory).resolve()/'service_usage.json') if directory else None}
    # The other endpoint is NOT passed to Bash or to the service handler. EOF survives SIGKILL of the owner.
    owner, child = socket.socketpair()
    with owner, child:
        proc = await asyncio.create_subprocess_exec(sys.executable, '-B', '-I', '-S', str(HERE/'service_guard.py'),
                    stdin=child, stdout=child, stderr=subprocess.DEVNULL, close_fds=True, start_new_session=True,
                    cwd='/', env={'PATH': '/usr/bin:/bin', 'LC_ALL': 'C'})
        child.close()
        owner.setblocking(False)
        loop = asyncio.get_running_loop()
        watch = asyncio.create_task(proc.wait())

        async def work():
            await loop.sock_sendall(owner, json.dumps(payload, allow_nan=False).encode()+b'\n')
            ready = bytearray()
            while not ready.endswith(b'\n'):
                part = await loop.sock_recv(owner, 4096)
                if not part:
                    if await asyncio.shield(watch) == 124:
                        raise AuthoringLeaseExpired('Authoring iter_walltime expired; no workspace submitted')
                    raise RuntimeError('Development service failed before becoming ready')
                ready.extend(part)
            return await author(Path(os.fsdecode(bytes(ready[:-1]))))

        task = asyncio.create_task(work())
        end = b'F'
        try:
            done, _ = await asyncio.wait((task, watch), timeout=max(0, deadline-time.monotonic()),
                                         return_when=asyncio.FIRST_COMPLETED)
            if watch in done and watch.result() != 124:
                raise RuntimeError('Development service stopped during authoring')
            if task in done:
                result = task.result()  # Do not replace an actual provider/authoring exception with clock expiry.
            if time.monotonic() >= deadline or task not in done or watch in done:
                raise AuthoringLeaseExpired('Authoring iter_walltime expired; no workspace submitted')
            end = b'S'
            return result
        except DevelopmentBashTimedOut:
            end = b'B'
            raise
        except AuthoringLeaseExpired:
            end = b'T'
            raise
        except asyncio.CancelledError:
            end = b'C'
            raise
        finally:
            # Revoke before waiting on an LM, Bash, or any Python cancellation callback.
            try:
                owner.send(end)
            except OSError:
                pass
            owner.close()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            status = await asyncio.shield(watch)
            if status == 124 and end in (b'S', b'B'):
                raise AuthoringLeaseExpired('Authoring iter_walltime expired; no workspace submitted')
            if status not in (0, 124) and end != b'C':
                raise RuntimeError('Development service failed or could not close cleanly; no workspace submitted')
