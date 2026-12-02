"""Audit native Penguin runtime evidence without exposing prompts or credentials.

Penguin 0.2.20 trace events are JSONL envelopes:
  {"type": "event_msg", "payload": {"type": "request_begin",
                                    "thinking_level": "max"}}
The native cost command returns summary.total plus alternative group/series
views of the SAME requests. Never add those views together.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any, Iterable


THINKING_LEVELS = frozenset({"none", "low", "medium", "high", "xhigh", "max"})


def _trace_files(paths: str | Path | Iterable[str | Path]) -> list[Path]:
    if isinstance(paths, (str, Path)):
        paths = [paths]
    found: dict[str, Path] = {}
    for raw in paths:
        path = Path(raw)
        candidates = [path] if path.is_file() else path.rglob("*.jsonl") if path.is_dir() else []
        for candidate in candidates:
            found[str(candidate.resolve())] = candidate
    return sorted(found.values(), key=lambda p: str(p))


def audit_thinking(
    paths: str | Path | Iterable[str | Path], expected: str = "max"
) -> dict[str, Any]:
    """Count request_begin levels in one or more trace files/directories.

    Recursively finds JSONL files. A repeated path or byte-identical copy is read
    once. No message content, error text, or arbitrary field value is returned.
    An absent trace is unknown evidence, never a passing max audit.
    """
    if expected not in THINKING_LEVELS:
        raise ValueError("Invalid expected thinking level")
    count = matches = unknown = mismatches = parse_errors = duplicates = 0
    levels: dict[str, int] = {}
    issues: list[dict[str, Any]] = []
    digests: set[str] = set()
    files = _trace_files(paths)
    files_with_requests = 0
    for path in files:
        try:
            blob = path.read_bytes()
        except OSError:
            parse_errors += 1
            issues.append({"file": path.name, "reason": "unreadable"})
            continue
        digest = hashlib.sha256(blob).hexdigest()
        if digest in digests:
            duplicates += 1
            continue
        digests.add(digest)
        found = False
        for line_no, line in enumerate(blob.splitlines(), 1):
            if not line.strip():
                continue
            try:
                envelope = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                parse_errors += 1
                issues.append({"file": path.name, "line": line_no, "reason": "invalid_json"})
                continue
            if not isinstance(envelope, dict):
                continue
            event = envelope.get("payload") if envelope.get("type") == "event_msg" else envelope
            if not isinstance(event, dict) or event.get("type") != "request_begin":
                continue
            found = True
            count += 1
            level = event.get("thinking_level")
            if not isinstance(level, str) or level not in THINKING_LEVELS:
                unknown += 1
                issues.append({"file": path.name, "line": line_no, "reason": "thinking_level_unknown"})
            else:
                levels[level] = levels.get(level, 0) + 1
                if level == expected:
                    matches += 1
                else:
                    mismatches += 1
                    issues.append({"file": path.name, "line": line_no, "reason": "thinking_level_mismatch", "actual": level})
        files_with_requests += int(found)
    complete = count > 0 and unknown == 0 and parse_errors == 0
    return {
        "expected": expected, "count": count, "request_count": count,
        "matches": matches, "unknown": unknown, "mismatches": mismatches,
        "parse_errors": parse_errors, "levels": levels,
        "files_found": len(files), "files_with_requests": files_with_requests,
        "duplicate_copies_skipped": duplicates,
        "complete": complete, "passed": complete and mismatches == 0,
        "issues": issues[:50], "issues_truncated": len(issues) > 50,
        "scope": "Client request evidence; does not prove gateway upstream reasoning implementation.",
    }


def audit_terminal(paths: str | Path | Iterable[str | Path]) -> dict[str, Any]:
    """Identify the latest native Task's evidenced terminal state.

    ``max_turns`` is a budget termination, NOT a declaration that experiment
    artifacts are complete. The collector must certify those independently.
    ``completed`` requires task_end without a terminal error. Other aborts,
    missing task boundaries, unreadable traces or ambiguous ordering fail shut.
    Rotation and extra compaction requests do not start a new Task. If traces
    include several Agents, the returned session_id must be checked against
    the outer Session (or pass only that Session's files).
    """
    files = _trace_files(paths)
    rows: list[dict[str, Any]] = []
    parse_errors = invalid_timestamps = duplicates = 0
    digests: set[str] = set()
    seen_events: set[tuple[str, str]] = set()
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
        filename_session = re.sub(r'_\d+$', '', path.stem)
        session = filename_session if re.fullmatch(r'session-[A-Za-z0-9_-]{1,150}', filename_session) else None
        parsed = []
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
            if envelope.get('type') == 'session_meta' and isinstance(payload, dict):
                meta_session = payload.get('session_id')
                if isinstance(meta_session, str) and re.fullmatch(r'session-[A-Za-z0-9_-]{1,150}', meta_session):
                    session = meta_session
            if envelope.get('type') == 'event_msg' and isinstance(payload, dict):
                parsed.append((line_no, envelope, payload))
        for line_no, envelope, payload in parsed:
            stamp = envelope.get('timestamp')
            try:
                if not isinstance(stamp, str):
                    raise ValueError('missing timestamp')
                instant = datetime.fromisoformat(stamp.replace('Z', '+00:00'))
                if instant.tzinfo is None:
                    raise ValueError('timestamp without timezone')
                instant = instant.astimezone(timezone.utc)
            except (ValueError, OverflowError):
                invalid_timestamps += 1
                continue
            identity = (session or str(path), json.dumps(envelope, sort_keys=True))
            if identity in seen_events:
                continue
            seen_events.add(identity)
            rows.append({'time': instant, 'stamp': stamp, 'session': session,
                         'file': path.name, 'line': line_no, 'event': payload})
    rows.sort(key=lambda row: (row['time'], row['file'], row['line']))
    result: dict[str, Any] = {
        'status': 'unknown', 'session_id': None, 'task_started_at': None,
        'terminal_at': None, 'terminal_event': None, 'abort_code': None,
        'files_found': len(files), 'parse_errors': parse_errors,
        'invalid_timestamps': invalid_timestamps, 'duplicate_copies_skipped': duplicates,
        'reason': 'no_task_begin', 'scope': 'Native Task termination only; experimental completion requires separate artifact certification.',
    }
    begins = [i for i, row in enumerate(rows) if row['event'].get('type') == 'task_begin']
    if not begins:
        return result
    start_index = begins[-1]
    start = rows[start_index]
    result.update(session_id=start['session'], task_started_at=start['stamp'])
    if parse_errors or invalid_timestamps:
        result['reason'] = 'incomplete_trace_evidence'
        return result
    if start['session'] is None:
        result['reason'] = 'unknown_session'
        return result
    episode = [row for row in rows[start_index:] if row['session'] == start['session']]
    lifecycle = [row for row in episode if row['event'].get('type') in (
        'task_begin', 'task_end', 'abort', 'error', 'task_error', 'request_begin', 'request_end')]
    terminal = lifecycle[-1]
    if terminal['event'].get('type') != 'task_end':
        result['reason'] = 'latest_task_not_ended'
        return result
    result.update(terminal_at=terminal['stamp'], terminal_event='task_end')
    end = terminal['event']
    if end.get('error_code') or end.get('error') or end.get('status') in ('error', 'failed', 'aborted', 'timeout', 'timed_out'):
        result['reason'] = 'task_end_reports_error'
        return result
    errors = [row for row in episode if row['event'].get('type') in ('error', 'task_error')]
    aborts = [row for row in episode if row['event'].get('type') == 'abort']
    if errors or any(row['event'].get('error_code') != 'max_turns' for row in aborts):
        result.update(reason='non_max_turns_terminal_error', abort_code='other' if aborts else None)
        return result
    if aborts:
        # A max_turns abort must be the final control event before task_end;
        # activity afterward means this is not a simple budget termination.
        if len(aborts) != 1 or len(lifecycle) < 2 or lifecycle[-2]['event'].get('type') != 'abort':
            result['reason'] = 'ambiguous_abort_sequence'
            return result
        result.update(status='max_turns', abort_code='max_turns', reason='max_turns_followed_by_task_end')
        return result
    requests = [row for row in lifecycle if row['event'].get('type') in ('request_begin', 'request_end')]
    if requests and (requests[-1]['event'].get('type') == 'request_begin' or
                     requests[-1]['event'].get('status') in ('error', 'failed', 'aborted', 'timeout', 'timed_out')):
        result['reason'] = 'last_request_not_successfully_ended'
        return result
    result.update(status='completed', reason='task_end_without_terminal_error')
    return result


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        return None
    return float(value) if math.isfinite(value) and value >= 0 else None


def _count(value: Any) -> int | None:
    n = _number(value)
    return int(n) if n is not None and n.is_integer() else None


def normalize_usage(usage: Any) -> dict[str, Any]:
    """Normalize a single `penguin cost --by session --json` response.

    summary.total.cost is the priced portion of all selected requests INCLUDING
    tool cost. hasUncosted=true means it is only a lower bound. summary.today,
    groups, series, tools and costParts are alternative or nested views and are
    never added to that cost. Session group rows are disjoint own-request usage;
    they may provide token breakdown, not a second source of additive cost.

    Call once for the isolated outer project, including its native subagents.
    Add target-container ledgers only when they live in separate usage stores;
    do not also add per-parent/per-child views from the same project.
    """
    result: dict[str, Any] = {
        "cost_usd": None, "known_cost_usd": None, "complete": False,
        "cost_status": "missing", "has_uncosted": None,
        "requests": None, "tool_requests": None, "tool_cost_usd": None,
        "tokens": {"input": None, "output": None, "total": None,
                   "cache_read": None, "cache_write": None},
        "input_tokens": None, "output_tokens": None, "total_tokens": None,
        "session_ids": [], "token_breakdown_complete": False,
        "source": "penguin_cost.summary.total", "warnings": [],
    }
    if not isinstance(usage, dict):
        result["warnings"].append("missing_usage_object")
        return result
    summary = usage.get("summary")
    total = summary.get("total") if isinstance(summary, dict) else None
    if not isinstance(total, dict):
        result["warnings"].append("missing_summary_total")
        return result
    cost = _number(total.get("cost"))
    flag = total.get("hasUncosted")
    has_uncosted = flag if isinstance(flag, bool) else None
    requests = _count(total.get("requests"))
    total_tokens = _count(total.get("total"))
    complete = cost is not None and has_uncosted is False
    result.update(cost_usd=cost, known_cost_usd=cost, complete=complete,
                  cost_status="complete" if complete else "lower_bound" if cost is not None else "missing",
                  has_uncosted=has_uncosted, requests=requests,
                  tool_requests=_count(total.get("toolRequests")),
                  tool_cost_usd=_number(total.get("toolCost")),
                  total_tokens=total_tokens)
    result["tokens"]["total"] = total_tokens
    if has_uncosted is None:
        result["warnings"].append("unknown_pricing_completeness")
    if has_uncosted:
        result["warnings"].append("some_requests_have_no_price")
    if cost is None:
        result["warnings"].append("cost_unknown_not_zero")
    groups = usage.get("groups")
    if usage.get("groupBy") != "session" or not isinstance(groups, list):
        result["warnings"].append("session_groups_unavailable")
        return result
    seen: set[str] = set()
    sums = {"cacheRead": 0, "cacheWrite": 0, "output": 0, "total": 0}
    valid = True
    for group in groups:
        if not isinstance(group, dict) or not isinstance(group.get("key"), str):
            valid = False
            continue
        key = group["key"]
        if key in seen:
            valid = False
            result["warnings"].append("duplicate_session_group")
            continue
        seen.add(key)
        for field in sums:
            value = _count(group.get(field))
            if value is None:
                valid = False
            else:
                sums[field] += value
    result["session_ids"] = sorted(seen)
    if not valid or total_tokens is None or sums["total"] != total_tokens or (
        sums["cacheRead"] + sums["cacheWrite"] + sums["output"] != sums["total"]
    ):
        result["warnings"].append("session_token_breakdown_incomplete_or_inconsistent")
        return result
    input_tokens = sums["cacheRead"] + sums["cacheWrite"]
    result.update(input_tokens=input_tokens, output_tokens=sums["output"], token_breakdown_complete=True)
    result["tokens"].update(input=input_tokens, output=sums["output"],
                            cache_read=sums["cacheRead"], cache_write=sums["cacheWrite"])
    return result
