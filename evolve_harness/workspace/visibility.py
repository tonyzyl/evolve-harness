"""Model-facing text windows for editable workspace files. No Pi or shell dependency."""

from evolve_harness.storage.records import private_text
from evolve_harness.workspace.shell import OUTPUT_BYTES as BASH_TAIL_BYTES

MAX_BYTES = 50 * 1024
READ_LINES = 2000
SEARCH_MATCHES = 100
SEARCH_LINE_UNITS = 500  # Pi uses JavaScript string length (UTF-16 code units).


def protocol():
    return {'read_lines': READ_LINES, 'read_bytes': MAX_BYTES, 'search_default_matches': SEARCH_MATCHES,
            'search_line_utf16_units': SEARCH_LINE_UNITS, 'search_bytes': MAX_BYTES, 'result_characters': None}


def _lines(text, start=0):
    """LF-delimited [start, end) spans, including the final empty line after a newline."""
    while True:
        end = text.find('\n', start)
        if end == -1:
            yield start, len(text)
            return
        yield start, end
        start = end + 1


def read_text(path, text, offset=1, limit=None):
    """Read complete lines. Return a continuation offset or an oversized-first-line notice, never a partial line."""
    if offset < 1 or (limit is not None and limit < 0):
        raise ValueError('Use a positive 1-based offset and a nonnegative line limit')
    text = private_text(text)  # Redact before windowing so no cut can expose a partial credential.
    total = text.count('\n') + 1
    if offset > total:
        raise ValueError(f'Offset {offset} is beyond end of file ({total} lines total)')
    count = total - offset + 1
    if limit is not None:
        count = min(count, limit)
    start = 0
    for _ in range(offset - 1):
        start = text.index('\n', start) + 1
    used = shown = 0
    stop = start
    byte_notice = ''
    for lo, hi in _lines(text, start):
        if shown == count:
            break
        # A final newline is not an additional line for Pi's 2,000-line limit.
        if shown == READ_LINES and not (lo == hi and shown + 1 == count):
            break
        room = MAX_BYTES - used - (shown > 0)
        # Avoid copying a whole oversized source line to measure its UTF-8 prefix.
        size = hi - lo if hi - lo > room else len(text[lo:hi].encode('utf-8'))
        if size > room:
            if not shown:
                # Report the true UTF-8 size without allocating an unbounded encoded copy.
                size = sum(len(text[k:min(k + MAX_BYTES, hi)].encode('utf-8')) for k in range(lo, hi, MAX_BYTES))
                unit, suffix = (1024**2, 'MB') if size >= 1024**2 else (1024, 'KB')
                return (f"[Line {offset} is {size / unit:.1f}{suffix}, exceeds 50.0KB limit. "
                        f"Use bash: sed -n '{offset}p' {path} | head -c {BASH_TAIL_BYTES}]")
            if shown < READ_LINES:  # Pi reports the line limit when both limits are reached.
                byte_notice = ' (50.0KB limit)'
            break
        used += size + (shown > 0)
        stop = hi
        shown += 1
    body = text[start:stop]
    next_offset = offset + shown
    if shown < count:
        return body + f'\n\n[Showing lines {offset}-{next_offset - 1} of {total}{byte_notice}. Use offset={next_offset} to continue.]'
    if next_offset <= total:
        return body + f'\n\n[{total - next_offset + 1} more lines in file. Use offset={next_offset} to continue.]'
    return body


def _matches(files, needle):
    for path in sorted(files):
        text = private_text(files[path])
        for number, (lo, hi) in enumerate(_lines(text), 1):
            if lo == len(text):  # Search real lines, not the phantom empty line at EOF.
                break
            if text.find(needle, lo, hi) != -1:
                if hi > lo and text[hi - 1] == '\r':
                    hi -= 1
                preview = text[lo:min(hi, lo + SEARCH_LINE_UNITS)]
                if not preview.isascii():
                    preview = preview.encode('utf-16-le')[:2 * SEARCH_LINE_UNITS].decode('utf-16-le', errors='ignore')
                yield path, number, preview, len(preview) < hi - lo


def search_text(files, needle, limit=SEARCH_MATCHES):
    """Literal grep over editable files only. Notices, as in Pi, are outside the content byte allowance."""
    limit = max(1, limit)
    rows, notices = [], []
    used = 0
    byte_cut = line_cut = False
    for i, (path, number, preview, clipped) in enumerate(_matches(files, needle)):
        if i == limit:  # Only report the match ceiling if there really was another match.
            notices.append(f'{limit} matches limit reached. Use limit={limit * 2} for more, or refine pattern')
            break
        line_cut |= clipped
        if not byte_cut:
            row = f'{path}:{number}: {preview}' + ('... [truncated]' if clipped else '')
            size = len(row.encode('utf-8')) + bool(rows)
            if used + size > MAX_BYTES:
                byte_cut = True
            else:
                rows.append(row)
                used += size
    if byte_cut:
        notices.append('50.0KB limit reached')
    if line_cut:
        notices.append(f'Some lines truncated to {SEARCH_LINE_UNITS} chars. Use read tool to see full lines')
    if notices:
        return '\n'.join(rows) + '\n\n[' + '. '.join(notices) + ']'
    return '\n'.join(rows) if rows else 'No matches found'
