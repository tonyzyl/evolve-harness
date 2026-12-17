"""Disposable CPU Bash with a private bounded tmpfs, read-only runtime and no host shell fallback."""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
import ctypes
import errno
from functools import lru_cache
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile

from evolve_harness.workspace.tree import capture, materialize

HERE = Path(__file__).resolve().parent
SAFE_ENV = {'PATH': '/usr/bin:/bin', 'LC_ALL': 'C', 'HOME': '/nonexistent'}
OUTPUT_BYTES = 16_384


def _namespace_filter(file):
    """Deny nested user namespaces on old bubblewrap. Let libc use ordinary clone for threading."""
    lib = ctypes.CDLL('libseccomp.so.2')
    ptr, u32 = ctypes.c_void_p, ctypes.c_uint32
    class Compare(ctypes.Structure):
        _fields_ = [('arg', ctypes.c_uint), ('op', ctypes.c_int), ('mask', ctypes.c_uint64), ('value', ctypes.c_uint64)]
    lib.seccomp_init.argtypes, lib.seccomp_init.restype = [u32], ptr
    lib.seccomp_release.argtypes = [ptr]
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_rule_add_array.argtypes = [ptr, u32, ctypes.c_int, ctypes.c_uint, ctypes.POINTER(Compare)]
    lib.seccomp_export_bpf.argtypes = [ptr, ctypes.c_int]
    ctx = lib.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW; other syscall ABIs are rejected by default.
    if not ctx:
        raise RuntimeError('Cannot initialize namespace restriction')
    try:
        if os.uname().machine not in ('x86_64', 'aarch64'):
            raise RuntimeError('Unsupported sandbox syscall architecture')
        mask = Compare(0, 7, 0x10000000, 0x10000000)  # SCMP_CMP_MASKED_EQ, CLONE_NEWUSER
        for name, err in [('unshare', errno.EPERM), ('setns', errno.EPERM), ('clone', errno.EPERM), ('clone3', errno.ENOSYS)]:
            nr = lib.seccomp_syscall_resolve_name(name.encode())
            cmp = ctypes.pointer(mask) if name == 'clone' else None
            if nr < 0 or lib.seccomp_rule_add_array(ctx, 0x50000 | err, nr, int(cmp is not None), cmp) != 0:
                raise RuntimeError('Cannot restrict sandbox namespace creation')
        if lib.seccomp_export_bpf(ctx, file.fileno()) != 0:
            raise RuntimeError('Cannot export sandbox filter')
        file.seek(0)
    finally:
        lib.seccomp_release(ctx)


@lru_cache(maxsize=1)
def _features():
    return subprocess.check_output(['/usr/bin/bwrap', '--help'], text=True, env=SAFE_ENV, stderr=subprocess.STDOUT)


def runtime_mounts(venv):
    """Read-only mounts needed to run an operator-supplied venv at /env."""
    venv = Path(venv).resolve(strict=True)
    cfg = dict(line.split(' = ', 1) for line in (venv / 'pyvenv.cfg').read_text().splitlines() if ' = ' in line)
    runtime = Path(cfg['home']).parent
    if not runtime.is_absolute() or runtime == Path('/') or not (venv / 'bin/python').is_file():
        raise ValueError('Expected a dedicated, trusted Python venv')
    binds = ['--ro-bind', '/usr', '/usr']
    for src in dict.fromkeys([runtime, (venv / 'bin/python').resolve().parent.parent, venv]):
        if src != Path('/usr') and not src.is_relative_to('/usr'):
            if src == Path('/'):
                raise ValueError('Cannot mount filesystem root as a Python runtime')
            binds += ['--ro-bind', str(src), str(src)]
    return binds + ['--ro-bind', str(venv), '/env']


def isolation(root, filt, scratch_bytes, *, devices=(), inode_limit=8192):
    """Create private namespaces, bounded scratch and a private /dev. No network/host shell fallback."""
    features = _features()
    prefix, fds = [], ()
    if '--size ' in features and '--disable-userns' in features:
        scratch = ['--disable-userns', '--size', str(scratch_bytes), '--tmpfs', '/scratch']
    else:
        mount = root / 'mount'
        mount.mkdir()
        inodes = '' if inode_limit is None else f',nr_inodes={int(inode_limit)}'
        prefix = ['/usr/bin/unshare', '--user', '--map-root-user', '--mount', '--propagation', 'private',
                  '/bin/sh', '-ec', f'mount -t tmpfs -o "size=$2{inodes},nodev,nosuid" tmpfs "$1"; shift 2; exec "$@"',
                  'workspace', str(mount), str(scratch_bytes)]
        _namespace_filter(filt)
        fds = (filt.fileno(),)
        scratch = ['--seccomp', str(filt.fileno()), '--bind', str(mount), '/scratch']
    cmd = [*prefix, '/usr/bin/bwrap', '--unshare-all', '--unshare-user', '--unshare-net', '--unshare-pid',
           '--new-session', '--die-with-parent', '--cap-drop', 'ALL', '--symlink', 'usr/bin', '/bin',
           '--symlink', 'usr/lib', '/lib', '--symlink', 'usr/lib64', '/lib64',
           '--proc', '/proc', '--remount-ro', '/proc', '--dev', '/dev', *devices, '--remount-ro', '/dev', *scratch]
    return cmd, fds


@contextmanager
def _job(files, fixtures, command, *, venv, limit, seconds, legacy, service_socket=None):
    """No writable host mounts. The trusted bootstrap passes handles to its private tmpfs before running Bash."""
    host, guest = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    # A killed author cannot run TemporaryDirectory.__exit__. For enabled sessions the guardian owns this
    # parent, so it also reclaims per-call seed/command staging after worker loss.
    staging = service_socket.parent if service_socket is not None else None
    with host, guest, tempfile.TemporaryDirectory(prefix='workspace-shell-', dir=staging) as temp, tempfile.TemporaryFile() as filt:
        root = Path(temp)
        for name, tree in [('seed', files), ('fixtures', fixtures)]:
            (root / name).mkdir()
            materialize(tree, root / name, limit)
        (root / 'command').write_text(command)
        # Retain disposable scratch capacity *in addition to* the seed, not as a source-size test.
        scratch_bytes = 128 * 1024**2
        if not legacy:
            scratch_bytes += sum(p.stat().st_blocks * 512 + 4096 for p in (root / 'seed').rglob('*'))
        base, fds = isolation(root, filt, scratch_bytes, inode_limit=8192 if legacy else None)
        service_mounts = []
        if service_socket is not None:  # Guardian-issued pathname only, never from tool arguments or a workspace file.
            from evolve_harness.workspace.service import GUEST_DIR
            service_mounts = ['--dir', GUEST_DIR, '--ro-bind', str(service_socket), GUEST_DIR+'/rpc',
                              '--ro-bind', str(HERE/'service_client.py'), GUEST_DIR+'/call.py']
        cmd = [*base, *runtime_mounts(venv), *service_mounts,
               '--symlink', 'scratch/tmp', '/tmp', '--symlink', 'scratch/work', '/work',
               '--ro-bind', str(root / 'seed'), '/seed', '--ro-bind', str(root / 'fixtures'), '/fixtures',
               '--ro-bind', str(root / 'command'), '/command',
               '--ro-bind', str(HERE / 'guest.py'), '/guest.py',
               '--remount-ro', '/', '--chdir', '/scratch',
               '--setenv', 'HOME', '/tmp', '--setenv', 'PATH', '/env/bin:/usr/bin:/bin',
               '--setenv', 'PYTHONDONTWRITEBYTECODE', '1', '--setenv', 'OMP_NUM_THREADS', '1',
               '--setenv', 'OPENBLAS_NUM_THREADS', '1', '--', '/usr/bin/prlimit', '--core=0:0',
               '--as=8589934592:8589934592', '--nofile=256:256', '--nproc=512:512',
               *(['--fsize=16777216:16777216'] if legacy else []),
               *([f'--cpu={seconds}:{seconds}'] if seconds is not None else []),
               '--', '/env/bin/python', '-I', '-S', '/guest.py']
        with subprocess.Popen(cmd, env=SAFE_ENV, cwd='/', stdin=subprocess.DEVNULL, stdout=guest,
                              stderr=subprocess.DEVNULL, pass_fds=fds, start_new_session=True) as proc:
            guest.close()
            try:
                yield proc, host
            finally:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()


def _result(proc, host, limit):
    # The first packet is sent by the trusted -I -S bootstrap before any candidate command runs.
    # Only inspect /work after wait(): the entire guest PID namespace has exited; no path races.
    msg, fds, flags, _ = socket.recv_fds(host, 1, 2, socket.MSG_DONTWAIT | socket.MSG_CMSG_CLOEXEC)
    try:
        if msg != b'W' or len(fds) != 2 or flags & (socket.MSG_CTRUNC | socket.MSG_TRUNC):
            raise RuntimeError(f'Isolated Bash failed to initialize (exit {proc.returncode})')
        try:
            files = capture(Path(f'/proc/self/fd/{fds[0]}/work'), limit)
        except (ValueError, OSError, RecursionError):
            return {'error': 'Invalid shell result or source tree; edits discarded'}
        end = os.fstat(fds[1]).st_size
        tail = os.pread(fds[1], OUTPUT_BYTES, max(0, end - OUTPUT_BYTES)).decode(errors='replace')
        return {'exit_code': proc.returncode, 'files': files, 'output': ('[earlier output truncated]\n' if end > OUTPUT_BYTES else '') + tail}
    finally:
        for fd in fds:
            os.close(fd)


def shell(files, fixtures, command, *, venv, limit=None, seconds=None, legacy=False):
    with _job(files, fixtures, command, venv=venv, limit=limit, seconds=seconds, legacy=legacy) as (proc, host):
        try:
            proc.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            return {'error': 'Shell timed out; edits discarded'}
        return _result(proc, host, limit)


async def async_shell(files, fixtures, command, *, venv, limit=None, seconds=None, legacy=False, service_socket=None):
    # Keep the founder's event loop responsive. Cancellation kills and reaps the guest in _job's finally.
    with _job(files, fixtures, command, venv=venv, limit=limit, seconds=seconds, legacy=legacy,
              service_socket=service_socket) as (proc, host):
        try:
            await asyncio.wait_for(asyncio.to_thread(proc.wait), timeout=seconds)
        except asyncio.TimeoutError:
            if service_socket is not None:
                from evolve_harness.workspace.service import DevelopmentBashTimedOut
                raise DevelopmentBashTimedOut('Development Bash timed out; ending the session without replay') from None
            return {'error': 'Shell timed out; edits discarded'}
        return _result(proc, host, limit)
