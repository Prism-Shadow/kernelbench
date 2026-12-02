"""Versioned records for independent, native KernelBench RSI episodes.

This module performs no model calls and knows nothing about an agent's mutable
state. Each result belongs to exactly one (protocol, task source, seed) tuple.
``rounds`` means outer RSI updates: round 0 is the initial target evaluation.

Protocol configuration requires these fields::

    method, outer={model, thinking, budget}, target={model, thinking, budget},
    rounds, toolkit={package, version, sha256}, penguin_cli_version,
    code_sha256, gpu={model, ...}, verifier={sha256, settings},
    initial_state={outer_sha256, target_sha256}

Unknown configuration fields participate in the fingerprint. Only the explicit
top-level scheduling fields below are excluded, so enlarging a task set does
not invalidate unchanged task results.

Result records use RESULT_SCHEMA and contain protocol_fingerprint,
task_fingerprint, task_slug, planned_rounds, status, rounds, and costs. A round
contains ``round``, ``status``, and ``candidates``. A candidate contains boolean
compiled/correctness flags and optional speedup_eager/kernel_ms. Costs contain
outer and target components, each with cost_usd (number or null) and complete
(boolean). A null price is missing data, never a zero-dollar run.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any


PROTOCOL_SCHEMA = 'kernelbench.native-tasklocal-protocol/v1'
TASK_SCHEMA = 'kernelbench.native-tasklocal-task/v1'
RESULT_SCHEMA = 'kernelbench.native-tasklocal-result/v1'
SUMMARY_SCHEMA = 'kernelbench.native-tasklocal-summary/v1'

SCHEDULING_FIELDS = frozenset({
    'tasks', 'task_ids', 'task_slugs', 'task_order', 'task_count', 'num_tasks',
    'task_limit', 'subset_name', 'dataset_selection', 'output_dir', 'run_id',
    'experiment_id', 'started_at', 'started_at_utc', 'resume',
})


def _canonical_bytes(value: Any) -> bytes:
    def check(item: Any) -> None:
        if isinstance(item, Mapping):
            if any(not isinstance(k, str) for k in item):
                raise ValueError('Canonical objects require string keys')
            for v in item.values():
                check(v)
        elif isinstance(item, (list, tuple)):
            for v in item:
                check(v)
        elif item is not None and type(item) not in (str, int, float, bool):
            raise ValueError(f'Unsupported canonical value: {type(item).__name__}')
        elif type(item) is float and not math.isfinite(item):
            raise ValueError('Canonical numbers must be finite')
    check(value)
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(',', ':')).encode('utf-8')


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _required(obj: Mapping[str, Any], key: str, prefix: str = '') -> Any:
    if key not in obj or obj[key] is None or obj[key] == '':
        raise ValueError(f'Missing protocol field: {prefix}{key}')
    return obj[key]


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f'{name} must be an object')
    return value


def _sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
            c not in '0123456789abcdef' for c in value):
        raise ValueError(f'{name} must be a lowercase SHA256 digest')
    return value


def protocol_fingerprint(config: Mapping[str, Any]) -> str:
    """Hash the scientific protocol independently of task membership/order.

    Budget objects should include every applicable call/token/timeout limit.
    GPU objects should identify model and software/runtime versions needed for
    comparable timing. Both are hashed verbatim, including unknown subfields.
    """
    _mapping(config, 'config')
    _required(config, 'method')
    for role in ('outer', 'target'):
        value = _mapping(_required(config, role), role)
        for key in ('model', 'thinking'):
            _required(value, key, role + '.')
        budget = _mapping(_required(value, 'budget', role + '.'), role + '.budget')
        if not budget:
            raise ValueError(f'{role}.budget must explicitly describe the budget')
    rounds = _required(config, 'rounds')
    if type(rounds) is not int or rounds < 0:
        raise ValueError('rounds must be a nonnegative integer')
    toolkit = _mapping(_required(config, 'toolkit'), 'toolkit')
    for key in ('package', 'version'):
        _required(toolkit, key, 'toolkit.')
    _sha256(_required(toolkit, 'sha256', 'toolkit.'), 'toolkit.sha256')
    _required(config, 'penguin_cli_version')
    _sha256(_required(config, 'code_sha256'), 'code_sha256')
    gpu = _mapping(_required(config, 'gpu'), 'gpu')
    _required(gpu, 'model', 'gpu.')
    verifier = _mapping(_required(config, 'verifier'), 'verifier')
    _sha256(_required(verifier, 'sha256', 'verifier.'), 'verifier.sha256')
    _mapping(_required(verifier, 'settings', 'verifier.'), 'verifier.settings')
    state = _mapping(_required(config, 'initial_state'), 'initial_state')
    for key in ('outer_sha256', 'target_sha256'):
        _sha256(_required(state, key, 'initial_state.'), 'initial_state.' + key)
    protocol = {k: v for k, v in config.items() if k not in SCHEDULING_FIELDS}
    return canonical_sha256({'schema': PROTOCOL_SCHEMA, 'protocol': protocol})


def task_fingerprint(protocol_sha256: str, task_slug: str,
                     task_source_sha256: str, seed: int) -> str:
    _sha256(protocol_sha256, 'protocol_sha256')
    _sha256(task_source_sha256, 'task_source_sha256')
    if not isinstance(task_slug, str) or not task_slug or '/' in task_slug or '\\' in task_slug:
        raise ValueError('task_slug must be a nonempty task identifier, not a path')
    if type(seed) is not int:
        raise ValueError('seed must be an integer')
    return canonical_sha256({'schema': TASK_SCHEMA,
                             'protocol_fingerprint': protocol_sha256,
                             'task_slug': task_slug,
                             'task_source_sha256': task_source_sha256,
                             'seed': seed})


def write_result_atomic(path: str | Path, result: Mapping[str, Any]) -> None:
    """Publish one JSON snapshot atomically without altering other tasks."""
    path = Path(path)
    payload = _canonical_bytes(result) + b'\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _rounds(record: Mapping[str, Any]) -> dict[int, Mapping[str, Any]]:
    values = record.get('rounds', [])
    if not isinstance(values, list):
        raise ValueError('rounds must be an array')
    result = {}
    for value in values:
        _mapping(value, 'round')
        index = value.get('round')
        if type(index) is not int or index < 0 or index in result:
            raise ValueError('Round numbers must be unique nonnegative integers')
        candidates = value.get('candidates', [])
        if not isinstance(candidates, list):
            raise ValueError('Round candidates must be an array')
        for candidate in candidates:
            _mapping(candidate, 'candidate')
            for flag in ('compiled', 'correctness'):
                if type(candidate.get(flag)) is not bool:
                    raise ValueError(f'Candidate {flag} must be boolean')
        result[index] = value
    return result


def load_reusable_result(path: str | Path, expected_protocol: str,
                         expected_task: str, *, expected_rounds: int | None = None) -> dict[str, Any] | None:
    """Return a complete matching result, or None for missing/stale/incomplete.

    Corrupt JSON or malformed completed records raise ValueError so they cannot
    be silently mistaken for ordinary cache misses. Missing price information
    does not invalidate scientific results; it remains explicit in summaries.
    """
    path = Path(path)
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding='utf-8'))
    _mapping(record, 'result')
    if (record.get('schema') != RESULT_SCHEMA or
            record.get('protocol_fingerprint') != expected_protocol or
            record.get('task_fingerprint') != expected_task or
            record.get('status') != 'completed'):
        return None
    planned = record.get('planned_rounds')
    if type(planned) is not int or planned < 0:
        raise ValueError('A completed result must declare planned_rounds')
    if expected_rounds is not None and planned != expected_rounds:
        return None
    rounds = _rounds(record)
    if set(rounds) != set(range(planned + 1)):
        return None
    if any(r.get('status') != 'completed' for r in rounds.values()):
        return None
    return record


def _positive(value: Any) -> float | None:
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        return None
    return float(value)


def select_best_correct(candidates: Iterable[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Choose only compiled, numerically correct candidates; keep ties stable.

    Prefer measured speedup. When speedup is unavailable for every candidate,
    prefer measured runtime. With no timing data, preserve a correct candidate
    but report its performance as missing rather than manufacturing a speedup.
    """
    valid = [dict(c) for c in candidates if c.get('compiled') is True and c.get('correctness') is True
             and c.get('evaluation_passed', True) is True]
    if not valid:
        return None
    measured = [c for c in valid if _positive(c.get('speedup_eager')) is not None]
    if measured:
        return max(measured, key=lambda c: float(c['speedup_eager']))
    timed = [c for c in valid if _positive(c.get('kernel_ms')) is not None]
    if timed:
        return min(timed, key=lambda c: float(c['kernel_ms']))
    return valid[0]


def _metric_summary(best: list[dict[str, Any] | None]) -> dict[str, Any]:
    count = len(best)
    correct = sum(c is not None for c in best)
    speedups = [_positive(c.get('speedup_eager')) for c in best if c is not None]
    measured = [s for s in speedups if s is not None]
    fast1 = sum(s > 1 for s in measured)
    fast2 = sum(s > 2 for s in measured)
    missing_timing = correct - len(measured)
    return {
        'n_tasks': count, 'n_correct': correct,
        'correctness_rate': correct / count if count else None,
        'fast_0': correct / count if count else None,
        'fast_1': fast1 / count if count else None,
        'fast_2': fast2 / count if count else None,
        'fast_rates_are_lower_bounds': missing_timing > 0,
        'n_correct_with_missing_speedup': missing_timing,
        'geometric_mean_speedup_correct_only':
            math.exp(sum(math.log(s) for s in measured) / len(measured)) if measured else None,
        'geometric_mean_denominator': len(measured),
        'geometric_mean_population': 'compiled_correct_tasks_with_positive_measured_speedup',
        'rate_denominator': count,
    }


def summarize_costs(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Sum both roles, including costs from failed/incomplete episodes."""
    known = []
    missing = []
    partial = []
    components = []
    for record in records:
        slug = str(record.get('task_slug', '?'))
        costs = record.get('costs') or {}
        _mapping(costs, 'costs')
        for role in ('outer', 'target'):
            entry = costs.get(role) or {}
            _mapping(entry, 'cost component')
            value = entry.get('cost_usd')
            name = slug + ':' + role
            if value is None:
                status = 'missing'
                missing.append(name)
            else:
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f'Invalid cost for {name}')
                known.append(float(value))
                status = 'known' if entry.get('complete') is True else 'lower_bound'
                if status == 'lower_bound':
                    partial.append(name)
            components.append({'component': name, 'status': status, 'cost_usd': value})
    status = 'missing' if not known else ('lower_bound' if missing or partial else 'known')
    total = math.fsum(known) if known else None
    return {'status': status, 'known_cost_usd': total,
            'total_cost_usd': total if status == 'known' else None,
            'missing_components': missing, 'partial_components': partial,
            'components': components,
            'scope': 'outer_and_target_api_costs_for_all_supplied_task_records_including_incomplete'}


def summarize_results(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate unique task records; never forward-fill missing rounds.

    A curve point includes only tasks with that exact completed round, and
    exposes both its denominator and missing task IDs. Best-so-far is computed
    from actual completed rounds up to that point. Final task metrics include
    only complete episodes. All supplied records still contribute to costs.
    """
    rows = list(records)
    seen = set()
    protocols = set()
    indexed = []
    for record in rows:
        _mapping(record, 'result')
        if record.get('schema') != RESULT_SCHEMA:
            raise ValueError('Unsupported result schema')
        identity = _sha256(record.get('task_fingerprint'), 'task_fingerprint')
        if identity in seen:
            raise ValueError('Duplicate task fingerprint; aggregate each episode once')
        seen.add(identity)
        protocols.add(_sha256(record.get('protocol_fingerprint'), 'protocol_fingerprint'))
        indexed.append((record, _rounds(record)))
    if len(protocols) > 1:
        raise ValueError('Cannot aggregate different scientific protocols')
    completed = []
    incomplete = []
    per_task = []
    for record, rounds in indexed:
        planned = record.get('planned_rounds')
        valid = (record.get('status') == 'completed' and type(planned) is int and planned >= 0
                 and set(rounds) == set(range(planned + 1))
                 and all(r.get('status') == 'completed' for r in rounds.values()))
        candidates = [c for _, r in sorted(rounds.items()) if r.get('status') == 'completed'
                      for c in r.get('candidates', [])]
        best = select_best_correct(candidates)
        initial = select_best_correct(rounds.get(0, {}).get('candidates', [])) if rounds.get(0, {}).get('status') == 'completed' else None
        if valid:
            completed.append(best)
        else:
            incomplete.append(record['task_slug'])
        per_task.append({'task_slug': record['task_slug'],
                         'task_fingerprint': record['task_fingerprint'],
                         'complete': valid, 'initial_best_correct': initial,
                         'best_correct': best})
    curve = []
    planned_indices = [r.get('planned_rounds') for r in rows if type(r.get('planned_rounds')) is int and r['planned_rounds'] >= 0]
    observed_indices = [index for _, rounds in indexed for index in rounds]
    max_round = max(planned_indices + observed_indices, default=-1)
    for index in range(max_round + 1):
        best = []
        present = []
        missing = []
        for record, rounds in indexed:
            if rounds.get(index, {}).get('status') != 'completed':
                missing.append(record['task_slug'])
                continue
            present.append(record['task_slug'])
            candidates = [c for rindex, r in sorted(rounds.items())
                          if rindex <= index and r.get('status') == 'completed'
                          for c in r.get('candidates', [])]
            best.append(select_best_correct(candidates))
        curve.append({'round': index, 'completed_round_tasks': present,
                      'missing_round_tasks': missing,
                      'coverage': len(present) / len(rows) if rows else None,
                      **_metric_summary(best)})
    return {'schema': SUMMARY_SCHEMA,
            'protocol_fingerprint': next(iter(protocols), None),
            'n_task_records': len(rows), 'n_complete_episodes': len(completed),
            'incomplete_tasks': incomplete, 'metrics': _metric_summary(completed),
            'iteration_curve': curve, 'per_task': per_task,
            'costs': summarize_costs(rows)}
