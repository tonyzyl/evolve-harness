"""Private Linux lease guardian. No candidate Python runs here; never import a factory in the guardian."""
import ctypes
import importlib
import json
import mmap
import os
from pathlib import Path
import select
import signal
import socket
import sys
import tempfile
import time
import uuid


class StopService(BaseException):
    pass


def _stop(*_):
    raise StopService()


def _unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError('duplicate key')
    return dict(pairs)


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()


def _private(value, bindings):
    if isinstance(value, str):
        return any(secret in value for secret in bindings)
    if isinstance(value, dict):
        return any(_private(k, bindings) or _private(v, bindings) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return any(_private(v, bindings) for v in value)
    return False


def _request(conn, handle, spec, counts, slots, private, deadline):
    from evolve_harness.workspace.service import ServiceRequestRejected
    cap = spec['request_bytes']
    try:
        with conn.makefile('rb') as reader:
            line = reader.readline(cap+2)
    except ConnectionResetError:
        return
    error = None
    try:
        if len(line) > cap+1 or not line.endswith(b'\n'):
            raise ValueError()
        req = json.loads(line.decode('utf-8'), object_pairs_hook=_unique)
        if not isinstance(req, dict) or req.keys() != {'op', 'args'} or not isinstance(req['args'], dict):
            raise ValueError()
        _json(req)  # finite UTF-8 JSON only, including exponents and escaped surrogates
        op = req['op']
        if not isinstance(op, str) or op not in slots:
            raise ValueError()
    except (ValueError, RecursionError):
        error = 'invalid request or unknown operation'
    else:
        slot = slots[op]
        limit = spec['operation_limits'].get(op)
        if counts[-1] or time.monotonic() >= deadline:
            error = 'development lease closed'
        elif ((spec['max_calls'] is not None and sum(counts[:-2]) >= spec['max_calls']) or
                (limit is not None and counts[slot] >= limit)):
            error = 'development call limit reached'
        else:
            counts[slot] += 1  # Charge before dispatch; a disconnect, rejection or oversized reply is not a free retry.
            try:
                result = handle(op, req['args'])
            except ServiceRequestRejected:
                error = 'operation rejected'
            else:
                body = _json({'value': result})
                if len(body) > spec['response_bytes']:
                    error = 'development reply exceeds byte limit'
                elif private and _private(result, private):
                    error = 'service returned a private binding'
    if error:
        counts[-2] += 1
        body = _json({'error': error})
    if not counts[-1] and time.monotonic() < deadline and len(body) <= spec['response_bytes']:
        try:
            conn.sendall(body+b'\n')  # Otherwise EOF; even errors must respect the configured wire limit.
        except (BrokenPipeError, ConnectionResetError):
            pass  # Already charged. Don't catch ConnectionError from the trusted handler itself.


def _serve(config, root, listener, ready, counts):
    from evolve_harness.workspace.service import ServiceLease
    spec = config['service']
    module, attr = config['factory'].split(':')
    bindings = config['bindings']
    private = tuple(bindings.values())
    slots = {op: i for i, op in enumerate(spec['operations'])}
    scratch = root/'state'
    scratch.mkdir(mode=0o700)
    os.chdir(scratch)
    os.environ['TMPDIR'] = tempfile.tempdir = str(scratch)
    factory = getattr(importlib.import_module(module), attr)
    lease = ServiceLease(uuid.uuid4().hex, time.time() + max(0, config['deadline'] - time.monotonic()),
                         scratch, spec['rules'], bindings)
    with factory(lease) as handle:
        if not callable(handle):
            raise TypeError('Expected a development request handler')
        os.write(ready, b'R')
        os.close(ready)
        while True:
            conn, _ = listener.accept()
            with conn:
                # No automatic replay. A broken client may have already caused a charged state change.
                _request(conn, handle, spec, counts, slots, private, config['deadline'])


def _reap(pid, grace):
    """Graceful adapter teardown, then kill/reap the entire adopted tree, including setsid descendants."""
    clean = False
    if pid is not None:
        until = time.monotonic() + grace
        while True:
            done, status = os.waitpid(pid, os.WNOHANG)
            if done:
                clean = os.waitstatus_to_exitcode(status) == 0
                break
            left = until - time.monotonic()
            if left <= 0:
                break
            time.sleep(min(.02, left))
    # No PID guessing/group reuse: only our own unreaped children; orphans are adopted by this subreaper.
    children = Path(f'/proc/self/task/{os.getpid()}/children')
    while True:
        try:
            if os.waitpid(-1, os.WNOHANG)[0]:
                continue
        except ChildProcessError:
            return clean
        for child in children.read_text().split():
            os.kill(int(child), signal.SIGKILL)
        os.waitpid(-1, 0)


def _guard(owner, incoming, config):
    from evolve_harness.storage.records import save_json
    spec = config['service']
    # Guard is a single-threaded fresh interpreter with no service/problem imports or other subprocesses.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError('Development services require Linux child subreaping')
    deadline = config['deadline']
    with tempfile.TemporaryDirectory(prefix='ews-', dir='/tmp') as tmp, socket.socket(socket.AF_UNIX) as listener:
        root, sock = Path(tmp), Path(tmp)/'rpc'
        listener.bind(str(sock))
        listener.listen()
        # Per-operation charges and then protocol errors (one writer); last word is guardian revocation.
        # Survives SIGKILL mid-request. Never pass this mapping to a guest or a new session.
        counts = memoryview(mmap.mmap(-1, 8*(len(spec['operations'])+2))).cast('Q')
        read, write = os.pipe()
        parent_pid = os.getpid()
        pid = os.fork()
        if pid == 0:
            status = 1
            try:
                if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent_pid:
                    os._exit(1)  # PR_SET_PDEATHSIG, including the fork/registration race
                os.close(read)
                owner.close()
                os.dup2(2, 0)
                signal.signal(signal.SIGTERM, _stop)
                _serve(config, root, listener, write, counts)
            except StopService:
                status = 0
            finally:
                os._exit(status)
        os.close(write)
        reason, clean = 'service_failed', False
        timeout_kind = 'authoring_lease_expired'  # Absolute deadline, unless the owner reports its separate Bash timer.
        try:
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    reason = 'timed_out'
                    break
                ready, _, _ = select.select([owner] + ([read] if read is not None else []), [], [], min(.1, left))
                if time.monotonic() >= deadline:
                    reason = 'timed_out'
                    break
                if owner in ready:
                    end = incoming.read(1)
                    reason = {b'S': 'submitted', b'C': 'cancelled', b'T': 'timed_out', b'B': 'timed_out',
                              b'F': 'aborted'}.get(end, 'worker_lost')
                    if end == b'B':
                        timeout_kind = 'bash_timed_out'
                    break
                if read is not None and read in ready:
                    if os.read(read, 1) != b'R':
                        break
                    os.close(read)
                    read = None
                    owner.sendall(os.fsencode(sock)+b'\n')
                if os.waitpid(pid, os.WNOHANG)[0]:
                    pid = None
                    break
        except (BrokenPipeError, ConnectionResetError):
            reason = 'worker_lost'
        finally:
            if read is not None:
                os.close(read)
            counts[-1] = 1
            sock.unlink(missing_ok=True)
            # shutdown on the shared listening socket also revokes existing guest bind mounts.
            # Signal the handler first so waking a blocked accept cannot race its graceful exit.
            if pid is not None:
                os.kill(pid, signal.SIGTERM)
            try:
                listener.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            clean = _reap(pid, spec['shutdown_grace_seconds'])
            if reason in ('submitted', 'aborted') and not clean:
                reason = 'service_failed'
    if config['usage']:
        save_json(config['usage'], {'service_id': spec['id'], 'end': reason, 'handler_closed': clean,
                  'calls': sum(counts[:-2]), 'by_operation': dict(zip(spec['operations'], counts)),
                  'request_errors': counts[-2], **({'timeout_kind': timeout_kind} if reason == 'timed_out' else {})})
    # Reserve 124 for the absolute lease. A Bash timeout is already a typed owner-side exception.
    return 124 if reason == 'timed_out' and timeout_kind == 'authoring_lease_expired' else int(reason == 'service_failed')


def main():
    owner = socket.socket(fileno=0)
    os.dup2(2, 1)  # Backend stdout/stderr must never share the lifetime/control channel.
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    with owner, owner.makefile('rb') as incoming:
        config = json.loads(incoming.readline())  # trusted configuration only, before allocating any service resources
        sys.path[:] = config['path']
        return _guard(owner, incoming, config)


if __name__ == '__main__':
    sys.exit(main())
