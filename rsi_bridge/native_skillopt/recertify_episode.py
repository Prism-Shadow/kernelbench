"""Controller-only recertification; performs no model calls or GPU work."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import controller_exports
import native_runner


EXCLUDED_PARTS = {'controller-exports', 'native-exports'}
EXCLUDED_NAMES = {
    'result.json', 'best_correct_model_new.py', 'controller-recertification.json',
    'learning-history.json', 'best_SKILL.md',
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def scientific_snapshot(episode: Path) -> dict[str, str]:
    rows = {}
    for path in sorted(episode.rglob('*')):
        relative = path.relative_to(episode)
        if (not path.is_file() or any(part in EXCLUDED_PARTS for part in relative.parts)
                or path.name in EXCLUDED_NAMES):
            continue
        rows[relative.as_posix()] = digest(path)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--episode', type=Path, required=True)
    args = parser.parse_args()
    episode = args.episode.resolve()
    result_path = episode / 'result.json'
    old_result_sha256 = digest(result_path)
    before = scientific_snapshot(episode)
    result = json.loads(result_path.read_text())
    destination = episode.parent.parent
    summary_path = destination/'summary.json'
    old_summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    other_results = [json.loads(path.read_text())
                     for path in sorted(episode.parent.glob('*/result.json')) if path != result_path]
    checked = copy.deepcopy(result)
    manifest = controller_exports.export_episode(episode, checked)
    history = json.loads((episode/'workspace/learning-history.json').read_text())
    if history.get('additional_api_calls') != 0 or history.get('additional_gpu_evaluations') != 0:
        raise RuntimeError('Controller export claims additional execution')
    accepted = checked.get('accepted_checkpoint', {})
    if (not accepted or digest(episode/'workspace/best_SKILL.md') != accepted.get('accepted_skill_sha256')):
        raise RuntimeError('Recertified Skill does not match the measured acceptance decision')
    checked['controller_export_manifest'] = manifest
    checked['completion_problems'] = []
    checked['status'] = 'completed'
    after = scientific_snapshot(episode)
    if before != after:
        changed = sorted(set(before) | set(after))
        changed = [name for name in changed if before.get(name) != after.get(name)]
        raise RuntimeError('Scientific evidence changed during recertification: '+repr(changed))
    records = [*other_results, checked]
    order = {task: index for index, task in enumerate(old_summary.get('planned_tasks', []))}
    records.sort(key=lambda record: order.get(record['task_slug'], len(order)))
    summary = native_runner.summarize_results(records)
    for key in ('planned_tasks', 'pending_tasks', 'planned_task_count',
                'metric_scope', 'iteration_curve_scope'):
        if key in old_summary:
            summary[key] = old_summary[key]
    native_runner.write_result_atomic(result_path, checked)
    receipt = {
        'schema': 'kernelbench.controller-recertification/v1',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'episode': str(episode),
        'source_protocol_fingerprint': checked['protocol_fingerprint'],
        'old_result_sha256': old_result_sha256,
        'new_result_sha256': digest(result_path),
        'scientific_file_count': len(before),
        'scientific_snapshot_sha256': native_runner.canonical_sha256(before),
        'scientific_measurements_changed': False,
        'additional_api_calls': 0,
        'additional_api_cost_usd': 0.0,
        'additional_gpu_evaluations': 0,
        'controller_manifest_path': manifest['manifest_path'],
        'controller_manifest_sha256': manifest['manifest_sha256'],
        'recertifier_sha256': digest(Path(__file__)),
    }
    native_runner.write_result_atomic(episode/'controller-recertification.json', receipt)
    native_runner.write_result_atomic(summary_path, summary)
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
