"""Portable source-only workspace artifact. No archives, pickles, links or host path references."""
from __future__ import annotations

import json
from pathlib import Path
import re
import stat

PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\Z")


def safe_name(name):
    if not isinstance(name, str) or not all(PART.fullmatch(p) for p in name.split('/')):
        raise ValueError("Use a relative workspace path without hidden or parent components")
    return name


def checked_files(files, limit, *, allow_empty=False, legacy=False):
    if not isinstance(files, dict) or (legacy and len(files) > 256) or (not files and not allow_empty):
        raise ValueError("Invalid workspace file count")
    size = 0
    for name, text in files.items():
        safe_name(name)
        if legacy and len(name) > 240:
            raise ValueError('Workspace path exceeds the frozen protocol limit')
        if any(str(p) in files for p in Path(name).parents):
            raise ValueError("A workspace path cannot be both a file and a directory")
        if not isinstance(text, str) or '\x00' in text:
            raise ValueError("Workspace files must be UTF-8 text")
        size += len(text.encode('utf-8'))  # Validate UTF-8 even with no quota.
        if limit is not None and size > limit:
            raise ValueError("Workspace source exceeds byte limit")
    return files


def pack(files, submission, limit):
    checked_files(files, limit)
    text = json.dumps({'format': 'workspace-v1', 'files': files, 'submission': submission},
                      ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'))
    if limit is not None and len(text.encode()) > limit:
        raise ValueError("Frozen workspace exceeds byte limit")
    return text


def unpack(text, limit):
    if not isinstance(text, str) or (limit is not None and len(text.encode()) > limit):
        raise ValueError("Invalid frozen workspace size")
    data = json.loads(text)
    if not isinstance(data, dict) or data.keys() != {'format', 'files', 'submission'} or data['format'] != 'workspace-v1':
        raise ValueError("Expected a workspace-v1 artifact")
    if pack(data['files'], data['submission'], limit) != text:
        raise ValueError("Noncanonical workspace artifact")
    return data['files'], data['submission']


def materialize(files, empty_root, limit):
    """Only call in a fresh operator-created directory, never over an existing checkout."""
    root = Path(empty_root)
    if root.is_symlink() or any(root.iterdir()):
        raise ValueError("Materialization needs a fresh empty directory")
    for name, text in checked_files(files, limit, allow_empty=True).items():
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(text.encode())


def capture(root, limit):
    """Export a quiescent private workspace. Never traverse a tree with a live guest writer."""
    root = Path(root)
    if not stat.S_ISDIR(root.lstat().st_mode):
        raise ValueError('Workspace root must be a directory, not a link')
    files, size, pending = {}, 0, [root]
    while pending:
        for path in pending.pop().iterdir():
            st = path.lstat()
            if path.name in {'__pycache__', '.pytest_cache'} and stat.S_ISDIR(st.st_mode):
                continue
            name = safe_name(path.relative_to(root).as_posix())
            if stat.S_ISDIR(st.st_mode):
                pending.append(path)
            elif stat.S_ISREG(st.st_mode) and st.st_nlink == 1:
                size += st.st_size
                if limit is not None and size > limit:
                    raise ValueError("Shell produced an oversized source tree; use /tmp for scratch")
                # A hole in a tmpfs file reads as NUL and cannot be source. Do not allocate its
                # potentially enormous logical length in the controller just to reject it.
                if st.st_size > st.st_blocks * 512:
                    raise ValueError('Sparse workspace file is not UTF-8 source without NULs')
                files[name] = path.read_bytes().decode('utf-8')
            else:
                raise ValueError("Workspace contains a link or special file; source changes discarded")
    return checked_files(files, limit)
