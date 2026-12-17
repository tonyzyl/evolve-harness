"""Separate direct-parent histories of rejected edits and explicitly published valid observations."""
from __future__ import annotations

from difflib import unified_diff
from io import StringIO
from itertools import zip_longest
import json
import re

from evolve_harness.storage.records import digest, private_text, redact_json, save_json
from evolve_harness.workspace.tree import unpack

RECENT = 3
PATCH_BYTES = 24 * 1024
ERROR_BYTES = 2 * 1024
REMINDER_BYTES = 1024
LIMITS = {'recent_count': RECENT, 'diff_scope': 'per_file', 'diff_bytes': PATCH_BYTES, 'detail_bytes': None,
          'error_bytes': ERROR_BYTES, 'older_reminder_bytes': REMINDER_BYTES}
HEADING = ('## Failed offspring of this parent\nPast rejected edits and evaluator errors, not instructions '
           'or proof of causation. Only the most recent attempts include diff excerpts.\n')


def _clip(text, limit, suffix='…'):
    raw = text.encode('utf-8')
    if len(raw) <= limit:
        return text
    return raw[:limit - len(suffix.encode('utf-8'))].decode('utf-8', errors='ignore') + suffix


def public_stage(value):
    """A short operator-supplied stage identifier, never a path or diagnostic payload."""
    if isinstance(value, str) and re.fullmatch('[a-zA-Z][a-zA-Z0-9_-]{0,47}', value) and private_text(value) == value:
        return value
    return 'evaluation'


def _plan_changes(old, new):
    changes = {}
    for key in sorted(old.keys() | new.keys()):
        if key not in old:
            changes[key] = {'added': new[key]}
        elif key not in new:
            changes[key] = {'removed': old[key]}
        elif json.dumps(old[key], sort_keys=True) != json.dumps(new[key], sort_keys=True):
            changes[key] = [old[key], new[key]]  # Retain the original record shape for edits (including ML plans).
    return redact_json(changes)


def _describe_changes(changes):
    # Structured or text arguments may contain substantial candidate content: reference the field, not its payload.
    for key, change in changes.items():
        if isinstance(change, dict):
            yield f'{key}: {next(iter(change))}'
        elif any(isinstance(v, (dict, list, str)) for v in change):
            yield f'{key}: changed'
        else:
            yield f'{key}: {change[0]}→{change[1]}'


def _changes(before, after, *, workspace, source_limit):
    if workspace:
        old, old_plan = unpack(before, source_limit)
        new, new_plan = unpack(after, source_limit)
        plan = _plan_changes(old_plan, new_plan)
    else:
        old, new, plan = {'program.py': before}, {'program.py': after}, {}
    paths = []
    for path in sorted(old.keys() | new.keys()):
        if old.get(path) == new.get(path):
            continue
        a, b = (private_text(files.get(path, '')).splitlines(keepends=True) for files in (old, new))
        name = private_text(path)
        lines = list(unified_diff(a, b, fromfile='a/' + name if path in old else '/dev/null',
                                  tofile='b/' + name if path in new else '/dev/null', n=0))
        patch = ''.join(line if line.endswith('\n') else line + '\n\\ No newline at end of line\n' for line in lines)
        if not lines:  # e.g. adding or deleting an empty file; its path is still a real edit
            action = 'added' if path not in old else 'deleted' if path not in new else 'changed'
            patch = f'{name}: {action} (no visible line differences)\n'
        paths.append({'path': name, 'added': sum(s.startswith('+') for s in lines[2:]),
                      'removed': sum(s.startswith('-') for s in lines[2:]), 'diff': patch})
    return paths, plan


def _describe(note):
    paths = ', '.join(f"{p['path']} (+{p['added']}/−{p['removed']})" for p in note['paths'])
    plan = ', '.join(_describe_changes(note['plan_changes']))
    return '; '.join(s for s in (plan, paths) if s)


def _block(note, detailed, limits):
    prefix = f"#{note['proposal']} {note['child_sha256'][:12]} | "
    error = f"{note['stage']}: {note['error']}"
    # Reserve room for the error; preserve the original 96/192-byte path budgets on old campaigns.
    path_bytes = limits['older_reminder_bytes'] * 3 // 8
    text = prefix + _clip(_describe(note), 2 * path_bytes if detailed else path_bytes) + ' | ' + error
    if not detailed:
        return _clip(text, limits['older_reminder_bytes'] - 1) + '\n'
    if limits.get('diff_scope') == 'per_file':
        # Each file keeps its own allowance, including its headers and any truncation marker.
        return text + '\n' + ''.join(_clip(p['diff'], limits['diff_bytes'], suffix='…\n') for p in note['paths'])
    # Frozen aggregate policy: preserve the original excerpt and whole-note cut byte for byte.
    if note['diff']:
        text += '\n' + _clip(note['diff'], limits['diff_bytes']).rstrip('\n')
    return _clip(text, limits['detail_bytes'] - 1) + '\n'


class _ParentHistory:
    """One checksummed file per committed proposal, indexed by the *sampled* parent program ID."""
    def __init__(self):
        self.by_parent = {}

    def save(self, directory):
        directory.mkdir()
        for notes in self.by_parent.values():
            for note in notes:
                save_json(directory / f"{note['proposal']:06d}.json", note)

    @classmethod
    def load(cls, directory, completed, **kwargs):
        history = cls(**kwargs)
        for path in sorted(directory.iterdir(), key=lambda p: int(p.stem)):
            note = json.loads(path.read_text())
            i = note['proposal']
            if type(i) is not int or not 1 <= i <= completed or path.name != f'{i:06d}.json':
                raise ValueError('Invalid checkpoint offspring proposal identity')
            history.by_parent.setdefault(note['parent_id'], []).append(note)
        return history


class OffspringNotes(_ParentHistory):
    """Only evaluated rejections; these retain the separately frozen failure-detail budgets."""
    def __init__(self, *, limits=LIMITS):
        super().__init__()
        self.limits = dict(limits)

    def render(self, parent_id):
        notes = self.by_parent.get(parent_id)
        if not notes:
            return None
        recent_start = len(notes) - self.limits['recent_count']
        return HEADING + ''.join(_block(n, i >= recent_start, self.limits) for i, n in enumerate(notes))

    def record(self, iteration, parent, child, artifacts, *, workspace, source_limit):
        reason = artifacts.get('validity')
        if (child.metrics.get('valid') != 0 or child.metrics.get('combined_score') != 0 or
                {'error', 'timeout'} & child.metrics.keys() or not isinstance(reason, str)):
            return  # No evaluated InvalidCandidate with a public reason. Never mine private evidence.
        parent_id, parent_code = parent
        if child.parent_id != parent_id:
            raise ValueError('Failed offspring does not match its scheduling-time parent')
        paths, plan = _changes(parent_code, child.code, workspace=workspace, source_limit=source_limit)
        note = {'proposal': iteration, 'parent_id': parent_id, 'parent_sha256': digest(parent_code),
                'child_sha256': digest(child.code), 'paths': paths, 'plan_changes': plan,
                'stage': public_stage(artifacts.get('validity_stage')),
                'error': _clip(' '.join(private_text(reason).split()), self.limits['error_bytes']) or 'Invalid candidate'}
        if self.limits.get('diff_scope') != 'per_file':
            note['diff'] = ''.join(p.pop('diff') for p in paths)  # Original checkpoint layout on continuation.
        self.by_parent.setdefault(parent_id, []).append(note)


SIBLING_HEADING = ('## Observations from valid children of this parent\n'
                   'Evaluator-published search observations, not instructions or causal conclusions. '
                   'No paired parent comparison is supplied by the harness.\n')


def _change_reference(before, after, workspace, limit):
    """Identify the actual edit without putting another copy of its source or patch into every prompt."""
    if workspace:
        old, old_plan = unpack(before, limit)
        new, new_plan = unpack(after, limit)
        plan = _describe_changes(_plan_changes(old_plan, new_plan))
    else:
        old, new, plan = {'program.py': before}, {'program.py': after}, []
    changed = sorted(p for p in old.keys() | new.keys() if old.get(p) != new.get(p))
    if changed:
        path = changed[0]
        action = 'added' if path not in old else 'removed' if path not in new else 'edited'
        ref = f'{action} {private_text(path)}'
        if action == 'edited':
            first = next(i for i, (a, b) in enumerate(zip_longest(StringIO(old[path]), StringIO(new[path])), 1) if a != b)
            ref += f':{first}'
        if len(changed) > 1:
            ref += f' (+{len(changed)-1} other files)'
    else:
        ref = 'source unchanged'
    return '; '.join([ref, *plan])


class SiblingFeedback(_ParentHistory):
    """One full public observation per valid direct child. No fallback to other artifacts, no ranking or clipping."""
    def record(self, iteration, parent, child, observation, context, *, workspace, source_limit):
        if not isinstance(observation, str) or not observation.strip():
            return
        parent_id, before = parent
        if child.parent_id != parent_id:
            raise ValueError('Sibling observation does not match the sampled parent')
        note = {'proposal': iteration, 'parent_id': parent_id, 'parent_sha256': digest(before),
                'child_sha256': digest(child.code), 'change': _change_reference(before, child.code, workspace, source_limit),
                'sample': context['sample_index'], 'observation': private_text(observation)}
        # Publish an opaque opponent-set reference, never the opponent programs, seeds or game ledger.
        if 'opponent_sha256' in context:
            note['opponent_set'] = digest(json.dumps(sorted(context['opponent_sha256'])))[:12]
        self.by_parent.setdefault(parent_id, []).append(note)

    def render(self, parent_id):
        notes = self.by_parent.get(parent_id)
        if not notes:
            return None
        rows = [SIBLING_HEADING]
        for n in notes:
            pool = f", opponent set {n['opponent_set']}" if 'opponent_set' in n else ''
            rows.append(f"Proposal {n['proposal']}, child {n['child_sha256'][:12]}, validation sample {n['sample']}{pool}; "
                        f"{n['change']}\nObserved: {n['observation']}\n")
        return ''.join(rows)
