"""Verify native Toolkit reads from paired tool calls and successful outputs.

Penguin 0.2.20 emits model_msg payloads with type=tool_call (name, arguments,
tool_call_id), followed by tool_call_output (output, status, tool_call_id).
Prompt mentions and unexecuted calls are not reading evidence. This audit
does not return commands, arguments, document text, or other trace contents.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shlex
from typing import Any, Iterable

from runtime_audit import _trace_files


# These identify the vendored official Toolkit and its relevant gate. Multiple
# successful reads may cover a document in chunks. Matching only its name or
# YAML metadata is deliberately insufficient.
ANCHORS = {
    'skill': ('You are the main Penguin running SkillOpt.',
              'A candidate replaces the current Skill only when its selection score improves.'),
    'training': ('# Train with SkillOpt',
                 'If the candidate is unchanged, retain the existing measurement'),
}


def _document(path: Any, cwd: str = '') -> str | None:
    if not isinstance(path, str) or any(c in path for c in ('$', '\x00', '*', '?')):
        return None
    p = PurePosixPath(path)
    if not p.is_absolute() and cwd:
        p = PurePosixPath(cwd) / p
    parts = p.parts
    if '..' in parts:
        return None
    if parts[-2:] == ('skillopt-rsi-toolkit', 'SKILL.md'):
        return 'skill'
    if parts[-3:] == ('skillopt-rsi-toolkit', 'references', 'training.md'):
        return 'training'
    return None


def _exec_documents(args: dict[str, Any]) -> set[str]:
    """Recognize read-only cat/sed/rg commands without evaluating shell text.

    Simple reader sequences and ``cd DIR && reader`` are supported. Variables,
    substitutions, pipelines, redirects, shell wrappers, and commands that can
    synthesize output are intentionally unsupported; use read_file instead.
    """
    cmd = args.get('cmd', args.get('command'))
    if not isinstance(cmd, str) or any(x in cmd for x in ('$', '`', '\x00')):
        return set()
    try:
        lexer = shlex.shlex(cmd, posix=True, punctuation_chars=';&|<>()\n')
        lexer.whitespace = ' \t\r'
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return set()
    groups: list[list[str]] = [[]]
    for token in tokens:
        if token in (';', '&&') or token and not token.strip('\n'):
            if groups[-1]:
                groups.append([])
        elif token in ('|', '||', '&', '>', '>>', '<', '<<', '(', ')'):
            return set()
        else:
            groups[-1].append(token)
    cwd = args.get('workdir', args.get('cwd', ''))
    cwd = cwd if isinstance(cwd, str) else ''
    found: set[str] = set()
    for group in groups:
        if not group:
            continue
        executable = PurePosixPath(group[0]).name
        if executable == 'cd' and len(group) == 2:
            cwd = str(PurePosixPath(cwd) / group[1])
            continue
        operands = group[1:]
        if executable == 'cat':
            if any(t.startswith('-') and t not in ('--', '-n', '-b', '-s') for t in operands):
                return set()
            candidates = [t for t in operands if not t.startswith('-')]
        elif executable == 'sed':
            # Only the common line-range print form; sed can otherwise forge
            # arbitrary output via insert/replace/evaluate expressions.
            if len(operands) < 3 or operands[0] != '-n' or not re.fullmatch(r'\d+(?:,(?:\d+|\$))?p', operands[1]):
                return set()
            candidates = operands[2:]
        elif executable in ('rg', 'grep'):
            if any(t.startswith(('--pre', '--replace', '--passthru', '--files', '--help', '--version')) for t in operands):
                return set()
            # Restrict switches to ordinary searches; flags consuming a pattern
            # are safe because the output still must contain the actual text.
            allowed = {'-n', '-i', '-F', '-e', '--', '--no-heading', '--line-number', '--fixed-strings', '--ignore-case'}
            if any(t.startswith('-') and t not in allowed and not re.fullmatch(r'-[niF]+', t) for t in operands):
                return set()
            # A pattern may itself contain a Toolkit pathname; only file
            # operands prove the document was requested from the filesystem.
            positional = []
            explicit_pattern = False
            skip_pattern = False
            for token in operands:
                if skip_pattern:
                    skip_pattern = False
                elif token == '-e':
                    explicit_pattern = True
                    skip_pattern = True
                elif not token.startswith('-'):
                    positional.append(token)
            if skip_pattern:
                return set()
            candidates = positional if explicit_pattern else positional[1:]
        else:
            return set()
        found.update(doc for token in candidates if (doc := _document(token, cwd)))
    return found


def _documents(call: dict[str, Any]) -> set[str]:
    args = call.get('arguments')
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return set()
    if not isinstance(args, dict):
        return set()
    name = call.get('name')
    if name == 'read_file':
        doc = _document(args.get('file_path', args.get('path')), args.get('cwd', ''))
        return {doc} if doc else set()
    if name == 'exec_command':
        return _exec_documents(args)
    return set()


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return '\n'.join(_text(v) for v in value)
    if isinstance(value, dict):
        if value.get('isError') is True or value.get('error'):
            return ''
        return '\n'.join(_text(value[k]) for k in ('text', 'content', 'output') if k in value)
    return ''


def audit_toolkit_reads(paths: str | Path | Iterable[str | Path]) -> dict[str, Any]:
    """Certify both official docs from successful native tools and output text.

    ``passed`` requires substantive anchors from both documents. This certifies
    that content reached the native Agent, not that it followed every rule.
    Unsupported shell forms remain unproven rather than being guessed at.
    """
    files = _trace_files(paths)
    digests: set[str] = set()
    calls: dict[tuple[str, str], tuple[dict[str, Any], str, int]] = {}
    outputs: dict[tuple[str, str], list[tuple[dict[str, Any], str, int]]] = {}
    parse_errors = duplicates = 0
    for path in files:
        try:
            blob = path.read_bytes()
        except OSError:
            parse_errors += 1
            continue
        digest = hashlib.sha256(blob).hexdigest()
        if digest in digests:
            duplicates += 1
            continue
        digests.add(digest)
        # Rotation files share session identity; different agents cannot satisfy
        # each other's call/output IDs accidentally.
        session = str(path.parent / re.sub(r'_\d+$', '', path.stem))
        rows: list[tuple[int, dict[str, Any]]] = []
        for line_no, line in enumerate(blob.splitlines(), 1):
            if not line.strip():
                continue
            try:
                envelope = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                parse_errors += 1
                continue
            if not isinstance(envelope, dict):
                continue
            payload = envelope.get('payload')
            if envelope.get('type') == 'session_meta' and isinstance(payload, dict) and isinstance(payload.get('session_id'), str):
                session = str(path.parent) + ':' + payload['session_id']
            if envelope.get('type') == 'model_msg' and isinstance(payload, dict):
                rows.append((line_no, payload))
        for line_no, payload in rows:
            ident = payload.get('tool_call_id')
            if not isinstance(ident, str) or not ident:
                continue
            key = (session, ident)
            if payload.get('type') == 'tool_call':
                if key in calls and calls[key][0] != payload:
                    parse_errors += 1
                calls[key] = (payload, path.name, line_no)
            elif payload.get('type') == 'tool_call_output':
                outputs.setdefault(key, []).append((payload, path.name, line_no))
    seen_anchors: dict[str, set[int]] = {name: set() for name in ANCHORS}
    successful: dict[str, int] = {name: 0 for name in ANCHORS}
    evidence = []
    attempted = unsuccessful = 0
    for key, (call, file, line) in calls.items():
        docs = _documents(call)
        if not docs:
            continue
        attempted += 1
        result_rows = outputs.get(key, [])
        completed = [row for row in result_rows if row[0].get('status') == 'completed']
        if not completed:
            unsuccessful += 1
            continue
        text = '\n'.join(_text(row[0].get('output')) for row in completed)
        normalized = re.sub(r'\s+', ' ', text)
        for doc in docs:
            hits = {index for index, anchor in enumerate(ANCHORS[doc]) if anchor in normalized}
            if hits:
                seen_anchors[doc].update(hits)
                successful[doc] += 1
                evidence.append({'document': doc, 'tool': call['name'], 'file': file,
                                 'call_line': line, 'output_lines': [row[2] for row in completed],
                                 'anchor_count': len(hits)})
    documents = {name: {'passed': len(seen_anchors[name]) == len(anchors),
                        'anchors_seen': len(seen_anchors[name]), 'anchors_required': len(anchors),
                        'successful_reads': successful[name]} for name, anchors in ANCHORS.items()}
    return {'passed': parse_errors == 0 and all(d['passed'] for d in documents.values()),
            'documents': documents, 'attempted_read_calls': attempted,
            'unconfirmed_read_calls': unsuccessful, 'files_found': len(files),
            'parse_errors': parse_errors, 'duplicate_copies_skipped': duplicates,
            'evidence': evidence[:50], 'evidence_truncated': len(evidence) > 50,
            'scope': 'Official document content returned by successful native tool calls; not proof of algorithm compliance.'}
