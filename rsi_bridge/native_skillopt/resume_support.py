"""Calculate a conservative continuation budget for one existing RSI episode.

The caller must verify the episode's immutable protocol/task fingerprints and
confirm its original Session is idle before launching a continuation. This helper
does not start a server or any model/GPU work and never grants a fresh budget.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from runtime_audit import audit_thinking


class ResumeBlocked(RuntimeError):
    """Evidence must be recovered before another paid outer Task is allowed."""


def _read_object(path: Path) -> dict:
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError, UnicodeError) as exc:
        raise ResumeBlocked(f'Cannot read reliable recovery evidence: {path.name}') from exc
    if not isinstance(value, dict):
        raise ResumeBlocked(f'Recovery evidence must be an object: {path.name}')
    return value


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _request_count(value):
    number = _finite_number(value)
    return int(number) if number is not None and number.is_integer() else None


def _session_id(value, source):
    if value is None:
        return None
    if not isinstance(value, str) or not value or value.strip() != value or any(c.isspace() for c in value):
        raise ResumeBlocked(f'Invalid outer Session ID in {source}')
    return value


def recovery_budget(episode, max_turns, timeout_seconds):
    """Return original Session ID and strictly remaining request/time budgets.

    ``outer_active_seconds`` must be a persisted cumulative duration across ALL
    previous attempts, including interrupted attempts. The caller increments it;
    absence is never treated as zero. Request use is recomputed from native
    traces, and a prior audit cannot be replaced by a smaller live count.
    """
    episode = Path(episode)
    turns_limit = _request_count(max_turns)
    seconds_limit = _finite_number(timeout_seconds)
    if turns_limit is None or turns_limit < 1 or seconds_limit is None or seconds_limit <= 0:
        raise ResumeBlocked('Recovery requires a finite positive original budget')

    result = _read_object(episode / 'result.json')
    if result.get('status') == 'completed':
        raise ResumeBlocked('Episode is already completed; reuse its result without another paid Task')
    if result.get('status') == 'running':
        raise ResumeBlocked(
            'Last outer attempt has no final timing checkpoint; recover elapsed time before paid continuation'
        )

    # A launched target evaluation may already have incurred charges. Do not
    # resume the controller until its artifact recovery has sealed the journal.
    journals = episode / 'target' / 'journals'
    if journals.exists() and not journals.is_dir():
        raise ResumeBlocked('Target journal directory is invalid; recover artifacts first')
    for path in sorted(journals.glob('*.json')):
        journal = _read_object(path)
        if journal.get('status') != 'completed':
            raise ResumeBlocked(
                f'Target journal {path.name} is unfinished; recover artifacts before paid continuation'
            )

    saved_session = _session_id(result.get('outer_session_id'), 'result.json')
    outcome_path = episode / 'outer-outcome.json'
    outcome_session = None
    if outcome_path.exists():
        outcome_session = _session_id(_read_object(outcome_path).get('sessionId'), 'outer-outcome.json')
    if saved_session and outcome_session and saved_session != outcome_session:
        raise ResumeBlocked('Outer Session IDs disagree; refusing to resume a different Session')
    session_id = saved_session or outcome_session
    if session_id is None:
        raise ResumeBlocked('Original outer Session ID is unknown; cannot start a replacement Session')

    elapsed = _finite_number(result.get('outer_active_seconds'))
    if elapsed is None:
        raise ResumeBlocked('Reliable cumulative outer_active_seconds is missing; cannot restore time budget')

    audit = audit_thinking(episode / 'private-runtime', expected='max')
    used_turns = _request_count(audit.get('request_count'))
    if not audit.get('complete') or audit.get('parse_errors') != 0 or used_turns is None:
        raise ResumeBlocked('Native outer trace request count is incomplete; recover traces before paid continuation')
    if used_turns > 0 and elapsed <= 0:
        raise ResumeBlocked('Elapsed time contradicts the recorded outer requests; recover timing evidence')
    previous_audit = result.get('outer_thinking_audit')
    if previous_audit is not None:
        if not isinstance(previous_audit, dict):
            raise ResumeBlocked('Saved outer trace audit is invalid')
        previous_count = _request_count(previous_audit.get('request_count', previous_audit.get('count')))
        if previous_count is not None and previous_count > used_turns:
            raise ResumeBlocked('Live traces contain fewer requests than the saved audit; cannot refund consumed turns')

    remaining_turns = turns_limit - used_turns
    # The CLI accepts integer seconds. Rounding down is essential: rounding up
    # on every continuation would incrementally replenish the original budget.
    remaining_seconds = math.floor(seconds_limit - elapsed)
    if remaining_turns < 1 or remaining_seconds < 1:
        raise ResumeBlocked('Original outer request/time budget is exhausted; no paid continuation is allowed')
    return {
        'session_id': session_id,
        'remaining_turns': remaining_turns,
        'remaining_seconds': remaining_seconds,
    }
