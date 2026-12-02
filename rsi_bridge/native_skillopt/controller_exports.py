"""Deterministic host exports from native SkillOpt evidence; never an optimizer.

The Agent owns reflection and the bounded patch. The target bridge owns scores
and acceptance. This controller only validates those records and archives them.
Native terminal status (including max_turns) is retained, not described as a
successful native export. No model invocation or GPU evaluation occurs here.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import tempfile

from candidate_budget import validate_budget_artifacts
from native_evidence import audit_toolkit_reads, _text
from runtime_audit import audit_terminal, audit_thinking, normalize_usage, _trace_files
import skill_patch as patch
from target_bridge import candidate_config, reward_fields, SPEEDUP_REWARD


STAGES = (('initial', 0, 3), ('rollout', 1, 4), ('selection', 1, 3))
MANIFEST_SCHEMA = 'kernelbench.controller-exports/v1'


class ExportRefused(RuntimeError):
    pass


def require(condition, reason):
    if not condition:
        raise ExportRefused(reason)


def sha(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def verifier_metrics_match(measurement, raw):
    """Match bridge normalization: failed samples may omit timing, never null it."""
    if not all(type(raw.get(key)) is bool and measurement.get(key) is raw[key]
               for key in ('compiled', 'correctness')):
        return False
    failed = not raw['compiled'] or not raw['correctness']
    for key in ('speedup_eager', 'kernel_ms', 'ref_eager_ms'):
        if key not in raw and not failed:
            return False
        expected = raw.get(key, 0.0)
        actual = measurement.get(key)
        if (type(expected) not in (int, float) or type(actual) not in (int, float) or
                not math.isfinite(expected) or not math.isfinite(actual) or actual != expected):
            return False
    return True


def _timestamp(value):
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError:
        return None


def classify_harbor_completion(measurement, raw):
    """Accept a sealed verifier after the target exhausts its request budget.

    Harbor records a non-zero Agent exit even when Penguin has merely consumed
    its bounded request budget, then still runs the verifier successfully.  The
    exception is admissible only with exact Penguin-abort metadata, a complete
    verifier that ran after the Agent stopped, and max-thinking evidence showing
    the declared request cap was reached.  All other exceptions remain fatal.
    """
    finished = _timestamp(raw.get('finished_at'))
    if finished is not None and not raw.get('exception_info'):
        return {'accepted': True, 'kind': 'clean_completion',
                'finished_at': raw['finished_at']}

    exception = raw.get('exception_info')
    agent = raw.get('agent_result')
    metadata = agent.get('metadata') if isinstance(agent, dict) else None
    verifier = raw.get('verifier_result')
    timings = {name: raw.get(name) for name in ('agent_execution', 'verifier')}
    audit = measurement.get('target_thinking_audit')
    if not all(isinstance(value, dict) for value in
               (exception, agent, metadata, verifier, timings['agent_execution'], timings['verifier'], audit)):
        return {'accepted': False, 'kind': 'invalid_or_failed'}

    agent_end = _timestamp(timings['agent_execution'].get('finished_at'))
    verifier_start = _timestamp(timings['verifier'].get('started_at'))
    verifier_end = _timestamp(timings['verifier'].get('finished_at'))
    reward = verifier.get('rewards', {}).get('reward') if isinstance(verifier.get('rewards'), dict) else None
    request_count = audit.get('request_count')
    max_turns = metadata.get('max_turns')
    reported_requests = metadata.get('requests')
    message = exception.get('exception_message', '')
    accepted = (
        exception.get('exception_type') == 'NonZeroAgentExitCodeError'
        and isinstance(message, str)
        and 'penguin run exited with status 1 (aborted)' in message
        and metadata.get('run_status') == metadata.get('status') == 'aborted'
        and metadata.get('exit_code') == 1
        and metadata.get('timed_out') is False
        and metadata.get('server_ready') is True
        and metadata.get('n_sessions') == 1
        and isinstance(metadata.get('session_id'), str) and bool(metadata['session_id'])
        and audit.get('passed') is True and audit.get('expected') == 'max'
        and type(request_count) is int and type(max_turns) is int
        and request_count == max_turns > 0
        and type(reported_requests) is int and reported_requests in (request_count, request_count + 1)
        and type(reward) in (int, float) and math.isfinite(reward)
        and all(value is not None for value in (agent_end, verifier_start, verifier_end, finished))
        and agent_end <= verifier_start <= verifier_end <= finished
    )
    return {'accepted': accepted,
            'kind': 'bounded_request_budget_abort' if accepted else 'invalid_or_failed',
            'session_id': metadata.get('session_id'),
            'request_count': request_count,
            'max_turns': max_turns,
            'reported_requests_including_auxiliary': reported_requests,
            'timed_out': metadata.get('timed_out'),
            'exit_code': metadata.get('exit_code'),
            'agent_finished_at': timings['agent_execution'].get('finished_at'),
            'verifier_started_at': timings['verifier'].get('started_at'),
            'verifier_finished_at': timings['verifier'].get('finished_at'),
            'trial_finished_at': raw.get('finished_at')}


def _patch_command(call, receipt, episode):
    if call.get('name') != 'exec_command':
        return False
    arguments = call.get('arguments')
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else arguments
        if not isinstance(args, dict):
            return False
        command = args.get('cmd', args.get('command'))
        if not isinstance(command, str) or any(c in command for c in ('$', '`', '\x00')):
            return False
        if '\n' in command:
            # The Agent can wrap an unquoted argv between words using POSIX
            # line continuations. Do not normalize quotes or other escapes.
            normalized = command.replace('\\\n', '')
            lines = command.split('\n')
            if (not re.fullmatch(r'[A-Za-z0-9_./ \t-]+', normalized)
                    or any(not line.endswith((' \\', '\t\\')) for line in lines[:-1])
                    or any(not line.startswith((' ', '\t')) for line in lines[1:])):
                return False
            command = normalized
        lexer = shlex.shlex(command, posix=True, punctuation_chars=';&|<>()')
        lexer.whitespace_split = True
        tokens = list(lexer)
        cwd = args.get('workdir', args.get('cwd', ''))
        if tokens[:1] == ['cd'] and len(tokens) > 3 and tokens[2] == '&&':
            cwd, tokens = tokens[1], tokens[3:]
        if any(token in (';', '&&', '|', '||', '&', '>', '>>', '<', '<<', '(', ')') for token in tokens):
            return False
        if not tokens or not re.fullmatch(r'python(?:[0-9]+(?:\.[0-9]+)*)?', Path(tokens.pop(0)).name):
            return False
        if tokens[:1] == ['-B']:
            tokens.pop(0)
        if len(tokens) != 10:
            return False
        helper = Path(tokens[0])
        if not helper.is_absolute():
            helper = Path(cwd)/helper
        helper = helper.resolve()
        current_helper = Path(patch.__file__).resolve()
        if (tokens[1] != 'apply' or not helper.is_file()
                or sha(helper) != sha(current_helper)):
            return False
        values = dict(zip(tokens[2::2], tokens[3::2]))
        if len(values) != 4:
            return False
        inputs = receipt['transaction']['inputs']
        if values != {'--episode': str(episode/'episode-request.json'),
                      '--operations': inputs['operations']['path'],
                      '--reflection': inputs['reflection']['path'],
                      '--candidate': receipt['candidate_path']}:
            return False
        return {'executed_helper_path': str(helper),
                'executed_helper_sha256': sha(helper),
                'current_helper_path': str(current_helper),
                'current_helper_sha256': sha(current_helper)}
    except (OSError, ValueError, TypeError, KeyError):
        return False


def audit_patch_call(episode, receipt, outer_session):
    """Recognize an actual paired native command/result, never a prompt mention."""
    calls, outputs = {}, {}
    errors = 0
    for path in _trace_files(episode/'private-runtime'):
        session = re.sub(r'_\d+$', '', path.stem)
        try:
            rows = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
        except (OSError, ValueError):
            errors += 1
            continue
        for envelope in rows:
            if not isinstance(envelope, dict):
                continue
            event = envelope.get('payload')
            if envelope.get('type') == 'session_meta' and isinstance(event, dict):
                session = event.get('session_id', session)
        if session != outer_session:
            continue
        for line, envelope in enumerate(rows, 1):
            if not isinstance(envelope, dict) or envelope.get('type') != 'model_msg':
                continue
            event = envelope.get('payload')
            if not isinstance(event, dict) or not isinstance(event.get('tool_call_id'), str):
                continue
            key = (session, event['tool_call_id'])
            if event.get('type') == 'tool_call':
                if key in calls and calls[key][0] != event:
                    errors += 1
                calls[key] = (event, str(path), line)
            elif event.get('type') == 'tool_call_output':
                outputs.setdefault(key, []).append((event, str(path), line))
    receipt_hash = sha(receipt['receipt_path'])
    evidence = []
    for key, (call, filename, line) in calls.items():
        command_evidence = _patch_command(call, receipt, episode)
        if not command_evidence:
            continue
        for output, output_file, output_line in outputs.get(key, []):
            if output.get('status') != 'completed':
                continue
            for text_line in _text(output.get('output')).splitlines():
                try:
                    payload = json.loads(text_line)
                except ValueError:
                    continue
                if (isinstance(payload, dict) and payload.get('status') == 'applied' and
                        payload.get('receipt_path') == receipt['receipt_path'] and
                        payload.get('receipt_sha256') == receipt_hash and
                        payload.get('candidate_sha256') == receipt['candidate_sha256'] and
                        payload.get('operation_count') == receipt['operation_count']):
                    evidence.append({'call_file': filename, 'call_line': line,
                                     'output_file': output_file, 'output_line': output_line,
                                     'tool_call_id': key[1], **command_evidence})
    return {'passed': not errors and bool(evidence), 'parse_errors': errors,
            'evidence': evidence, 'receipt_sha256': receipt_hash,
            'scope': 'Paired native tool execution and exact receipt output; not an adversarial shell-security proof.'}


def _preflight(episode, result):
    context = patch.episode_context(episode/'episode-request.json')
    binding, request = context['binding'], context['request']
    require(not result.get('error') and not result.get('shutdown_error'),
            'Execution/shutdown error requires separate review')
    require(all(result.get(k) == binding[k] for k in ('protocol_fingerprint', 'task_fingerprint')) and
            result.get('task_slug') == request['task_slug'] and result.get('planned_rounds') == 1,
            'Result is not the bound one-update episode')
    sources = {}
    def source(raw, expected=None):
        path = patch.inside(raw, episode)
        value = sha(path)
        require(expected is None or value == expected, 'Source digest mismatch: '+path.name)
        sources[str(path)] = value
        return path
    source(context['request_path']); source(context['binding_path'])
    terminal = audit_terminal(episode/'private-runtime')
    require(terminal.get('status') in ('completed', 'max_turns') and
            bool(terminal.get('session_id')) and terminal.get('session_id') == result.get('outer_session_id') and
            result.get('outer_terminal_audit', {}).get('session_id') == terminal['session_id'] and
            result.get('outer_terminal_audit', {}).get('status') == terminal['status'],
            'Actual outer terminal does not match the result Session')
    thinking = audit_thinking(episode/'private-runtime', expected='max')
    toolkit = audit_toolkit_reads(episode/'private-runtime')
    require(thinking.get('passed') is True and result.get('outer_thinking_audit', {}).get('passed') is True,
            'Outer max-thinking evidence is incomplete')
    require(toolkit.get('passed') is True and result.get('official_toolkit_read_audit', {}).get('passed') is True,
            'Official Toolkit read evidence is incomplete')
    for path in _trace_files(episode/'private-runtime'):
        source(path)
    receipt = patch.verify_receipt(context['request_path'], already_locked=True)
    for path in (episode/'patch').iterdir():
        require(path.is_file() and path.name in ('intent.json', 'receipt.json', 'operations.json', 'reflection.json'),
                'Unexpected patch transaction artifact')
        source(path)
    source(receipt['candidate_path'], receipt['candidate_sha256'])
    patch_call = audit_patch_call(episode, receipt, terminal['session_id'])
    require(patch_call['passed'], 'Native patch tool execution is unproven')

    slots = {f'{kind}-r{index:02d}.json' for kind, index, _ in STAGES}
    for folder in ('measured', 'journals'):
        require({p.name for p in (episode/'target'/folder).glob('*.json')} == slots,
                'Expected exactly three sealed target stages')
    measured, budget_rows, trial_completions = {}, {}, {}
    for kind, index, limit in STAGES:
        slot = f'{kind}-r{index:02d}'
        mp = source(episode/'target/measured'/(slot+'.json'))
        jp = source(episode/'target/journals'/(slot+'.json'))
        m, journal = patch.object_at(mp), patch.object_at(jp)
        require(m.get('status') == journal.get('status') == 'completed' and
                journal.get('measured_sha256') == sha(mp), 'Target stage is unfinished/unsealed')
        require(all(journal.get(k) == v for k, v in binding.items()) and
                all(m.get(k) == binding[k] for k in ('protocol_fingerprint', 'task_fingerprint')) and
                m.get('task_slug') == request['task_slug'] and m.get('candidate_id') == slot and
                m.get('kind') == kind and m.get('round') == index,
                'Target stage identity mismatch')
        require(type(m.get('reward')) in (int, float) and math.isfinite(m['reward']), 'Unknown target reward')
        source(m['skill_path'], m['skill_sha256'])
        source(m['accepted_skill_path'], m['accepted_skill_sha256'])
        source(m['target_state_tar'], m['target_state_tar_sha256'])
        require(journal.get('target_state_tar_sha256') == m['target_state_tar_sha256'], 'Target archive is not sealed')
        require(set(m.get('raw_sha256', {})) == {'result', 'metrics', 'reward'}, 'Raw verifier hashes are incomplete')
        raw = {key: patch.object_at(source(m['raw_paths'][key], value)) for key, value in m['raw_sha256'].items()}
        completion = classify_harbor_completion(m, raw['result'])
        require(completion['accepted'], 'Harbor trial is unfinished/failed')
        trial_completions[kind] = completion
        expected_reward = reward_fields(raw['metrics'], raw['reward'].get('reward'), request['protocol_config'])
        require(expected_reward['reward'] == m['reward'] and verifier_metrics_match(m, raw['metrics']),
                'Measurement disagrees with actual verifier output')
        if expected_reward.get('reward_metric') == SPEEDUP_REWARD:
            require(all(m.get(key) == value for key, value in expected_reward.items()),
                    'Optimization reward provenance disagrees with sealed verifier evidence')
        trial = Path(m['raw_paths']['trial_dir'])
        require(trial.is_dir() and trial.resolve().is_relative_to(episode), 'Trial is outside the episode')
        target_thinking = audit_thinking(trial/'agent/penguin/traces', expected='max')
        require(target_thinking.get('passed') is True and m.get('target_thinking_audit', {}).get('passed') is True,
                'Target max-thinking evidence is incomplete')
        for path in _trace_files(trial/'agent/penguin/traces'):
            source(path)
        capture = patch.object_at(source(m['candidate_capture_record_path']))
        no_candidate = (request['protocol_config'].get('execution_boundary') == 'broker_seccomp_v1' and
                        (m.get('candidate_budget', {}).get('finalization', {}).get('decision') == 'no_candidate_submitted' or
                         (m.get('reused_from') == 'initial-r00' and measured.get('initial', {}).get('candidate_budget', {}).get('finalization', {}).get('decision') == 'no_candidate_submitted')))
        if no_candidate:
            require(m['candidate_source_path'] is None and m['candidate_source_sha256'] is None and
                    m['reward'] == 0 and m['compiled'] is False and m['correctness'] is False and
                    capture.get('status') == 'missing' and capture.get('sha256') is None,
                    'Zero-submission stage must have no source and zero reward')
        else:
            source(m['candidate_source_path'], m['candidate_source_sha256'])
            require(capture.get('status') == 'captured' and capture.get('sha256') == m['candidate_source_sha256'],
                    'Final target source capture is unverified')
        require(capture.get('stage') == 'after_target_before_verifier', 'Final capture stage is unverified')
        cost = m.get('target_cost', {})
        require(cost.get('complete') is True and type(cost.get('cost_usd')) in (int, float) and
                math.isfinite(cost['cost_usd']) and cost['cost_usd'] >= 0, 'Target API cost is not complete')
        for attempt in cost.get('attempts', []):
            if attempt.get('usage_path'):
                source(attempt['usage_path'])
        budget = m.get('candidate_budget', {})
        require(budget.get('complete') is True and budget.get('stage') == kind and budget.get('limit') == limit and
                type(budget.get('used')) is int and 0 <= budget['used'] <= limit, 'Target candidate budget is invalid')
        if m.get('reused_from'):
            require(kind == 'selection' and m['reused_from'] == budget.get('reused_from') == 'initial-r00' and
                    budget['used'] == 0 and cost['cost_usd'] == 0 and not cost.get('attempts') and receipt['unchanged'],
                    'Only a zero-cost unchanged selection may reuse initial evidence')
            initial = measured['initial']
            require(all(m.get(key) == initial.get(key) for key in
                        ('raw_paths', 'raw_sha256', 'reward', 'candidate_source_sha256')),
                    'Reused selection does not reference the actual initial evidence')
            budget_rows[kind] = dict(budget)
        else:
            directory = trial/'agent/candidate-budget'
            config = candidate_config({**request, '_task_fingerprint': binding['task_fingerprint']}, kind)
            checked_budget = validate_budget_artifacts(directory, config)
            require(checked_budget.get('complete') is True and
                    all(budget.get(key) == value for key, value in checked_budget.items()) and
                    budget.get('artifact_directory') == str(directory) and
                    checked_budget.get('final_source_sha256') == m['candidate_source_sha256'],
                    'Candidate budget ledger disagrees with the sealed measurement')
            for relative, value in checked_budget['artifact_manifest'].items():
                source(directory/relative, value)
            budget_rows[kind] = checked_budget
        measured[kind] = m
    initial, rollout, selection = (measured[k] for k in ('initial', 'rollout', 'selection'))
    require(initial['skill_sha256'] == receipt['parent_sha256'] and
            rollout['skill_sha256'] == initial['skill_sha256'] and
            selection['skill_sha256'] == receipt['candidate_sha256'], 'Patch does not bind the three measured Skills')
    # Verify the recorded decision; do not create a replacement decision/score.
    accepted = selection['reward'] > initial['reward']
    chosen = selection if accepted else initial
    require(initial.get('method_accepted') is True and rollout.get('method_accepted') is False and
            selection.get('method_accepted') is accepted and
            selection.get('accepted_reward_after') == chosen['reward'] and
            selection.get('accepted_skill_path') == chosen['skill_path'] and
            selection.get('accepted_skill_sha256') == chosen['skill_sha256'],
            'Recorded strict acceptance decision is inconsistent')
    for m in (rollout, selection):
        require(m.get('incumbent_reward_before') == initial['reward'], 'Recorded incumbent reward changed')
    used = sum(value['used'] for value in budget_rows.values())
    total = result.get('candidate_budget', {})
    require(total.get('complete') is True and total.get('limit') == 10 and
            type(total.get('used')) is int and total['used'] == used <= 10,
            'Episode candidate accounting is inconsistent')
    outer_usage = source(episode/'outer-usage.json')
    outer_cost = normalize_usage(patch.object_at(outer_usage))
    costs = result.get('costs', {})
    require(outer_cost.get('complete') is True and costs.get('outer') == outer_cost,
            'Outer API costs disagree with original usage')
    require(costs.get('target', {}).get('complete') is True and
            costs['target'].get('cost_usd') == math.fsum(m['target_cost']['cost_usd'] for m in measured.values()),
            'Target API cost aggregation is incomplete')
    return {'context': context, 'sources': sources, 'receipt': receipt,
            'measurements': measured, 'accepted_path': Path(selection['accepted_skill_path']),
            'costs': costs, 'candidate_budget': dict(total), 'stage_budgets': budget_rows,
            'terminal': terminal, 'patch_call': patch_call,
            'audit_summary': {'outer_thinking': thinking, 'toolkit_reads': toolkit,
                              'target_trial_completion': trial_completions}}


def _replace(path, blob):
    fd, temporary = tempfile.mkstemp(prefix='.'+path.name+'.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(blob); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _export_locked(episode, result):
    plan = _preflight(episode, result)
    directory = episode/'controller-exports'
    patch.inside(directory, episode, must_exist=False)
    manifest_path = directory/'manifest.json'
    if manifest_path.exists():
        manifest = patch.object_at(patch.inside(manifest_path, episode))
        intent_path = patch.inside(directory/'intent.json', episode)
        intent = patch.object_at(intent_path)
        require(manifest.get('schema') == MANIFEST_SCHEMA and
                manifest.get('helper_sha256') == sha(__file__) and
                manifest.get('source_sha256') == plan['sources'], 'Export manifest/source set changed')
        require(manifest.get('intent_sha256') == sha(intent_path) and
                intent.get('source_sha256') == plan['sources'] and
                manifest.get('generated_files') == intent.get('generated_files') and
                set(manifest.get('generated_files', {})) == {
                    str(episode/'workspace/learning-history.json'), str(episode/'workspace/best_SKILL.md')} and
                manifest.get('native_archive_sha256') == {
                    str(episode/'native-exports'/name): value for name, value in intent.get('native_originals', {}).items()},
                'Export manifest lost its committed output/archive seals')
        require(manifest.get('costs') == plan['costs'] and
                manifest.get('candidate_budget') == plan['candidate_budget'] and
                manifest.get('native_terminal') == plan['terminal'] and
                all(manifest.get(key) == result.get(key) for key in
                    ('task_slug', 'task_fingerprint', 'protocol_fingerprint')),
                'Export manifest no longer matches the archived episode')
        for group in ('source_sha256', 'generated_files', 'native_archive_sha256'):
            for raw, value in manifest.get(group, {}).items():
                require(sha(patch.inside(raw, episode)) == value, 'Previously exported evidence changed')
        return {**manifest, 'manifest_path': str(manifest_path), 'manifest_sha256': sha(manifest_path)}

    directory.mkdir(exist_ok=True, mode=0o700)
    intent_path = directory/'intent.json'
    intent_old = patch.object_at(patch.inside(intent_path, episode)) if intent_path.exists() else None
    created = intent_old['created_at_utc'] if intent_old else datetime.now(timezone.utc).isoformat()
    receipt = plan['receipt']
    history = {'schema': 'kernelbench.controller-learning-history/v1', 'generated_by': 'controller',
               'created_at_utc': created, 'native_export_completed': False,
               'protocol_fingerprint': result['protocol_fingerprint'], 'task_fingerprint': result['task_fingerprint'],
               'task_slug': result['task_slug'], 'epoch': 1, 'fast_steps': 1, 'curve_kind': 'benchmark_score',
               'receipt': {'path': receipt['receipt_path'], 'sha256': sha(receipt['receipt_path'])},
               'native_reflection': {'path': receipt['reflection_snapshot_path'], 'sha256': receipt['reflection_sha256']},
               'operations': {'path': receipt['operations_snapshot_path'], 'sha256': receipt['operations_input_sha256'],
                              'canonical_sha256': receipt['operations_sha256'], 'count': receipt['operation_count']},
               'native_terminal': plan['terminal'], 'native_patch_call': plan['patch_call'],
               'stages': [{'step': index, 'measurement_role': kind,
                           'measurement_path': str(episode/'target/measured'/f'{kind}-r{round_index:02d}.json'),
                           'candidate': {key: plan['measurements'][kind].get(key) for key in
                               ('candidate_id', 'skill_path', 'skill_sha256', 'reward', 'reward_metric', 'evaluation_passed', 'verifier_reward', 'compiled', 'correctness',
                                'speedup_eager', 'kernel_ms', 'ref_eager_ms', 'candidate_source_sha256')},
                           'retained_checkpoint': {key: plan['measurements'][kind].get(key) for key in
                               ('method_accepted', 'accepted_skill_path', 'accepted_skill_sha256', 'accepted_reward_after')},
                           'candidate_budget': plan['stage_budgets'][kind],
                           'target_cost': plan['measurements'][kind]['target_cost'],
                           'reused_from': plan['measurements'][kind].get('reused_from')}
                          for index, (kind, round_index, _) in enumerate(STAGES)],
               'candidate_budget': plan['candidate_budget'], 'costs': plan['costs'],
               'additional_api_calls': 0, 'additional_gpu_evaluations': 0,
               'note': 'Controller archive of actual native reflection, mechanical patches, measured candidates and recorded acceptance; no new analysis, scores or optimization.'}
    outputs = {episode/'workspace/learning-history.json': patch.json_bytes(history),
               episode/'workspace/best_SKILL.md': plan['accepted_path'].read_bytes()}
    originals = {}
    if intent_old:
        originals = intent_old['native_originals']
    else:
        for path in outputs:
            patch.inside(path, episode, must_exist=False)
            if path.exists():
                originals[path.name] = sha(path)
    intent = {'schema': 'kernelbench.controller-export-intent/v1', 'created_at_utc': created,
              'helper_sha256': sha(__file__), 'source_sha256': plan['sources'], 'native_originals': originals,
              'generated_files': {str(path): patch.digest(blob) for path, blob in outputs.items()}}
    if intent_old:
        require(intent_old == intent, 'Interrupted export inputs changed; refusing a different export')
    else:
        require(not any(directory.iterdir()), 'Unrecognized partial export artifacts')
        patch.put_new(intent_path, patch.json_bytes(intent))
    archive = episode/'native-exports'
    patch.inside(archive, episode, must_exist=False)
    if originals:
        archive.mkdir(exist_ok=True, mode=0o700)
    archived = {}
    for name, value in originals.items():
        original_path, archive_path = episode/'workspace'/name, archive/name
        patch.inside(archive_path, episode, must_exist=False)
        if archive_path.exists():
            require(sha(archive_path) == value, 'Existing native archive conflicts')
        else:
            require(original_path.is_file() and sha(original_path) == value,
                    'Original native export changed before archival')
            patch.put_new(archive_path, original_path.read_bytes())
        archived[str(archive_path)] = value
    require(all(sha(Path(raw)) == value for raw, value in plan['sources'].items()),
            'Scientific evidence changed during export')
    for path, blob in outputs.items():
        patch.inside(path, episode, must_exist=False)
        if path.exists():
            current = sha(path)
            require(current == patch.digest(blob) or current == originals.get(path.name),
                    'Existing export conflicts with this transaction')
            if current == patch.digest(blob):
                continue
        _replace(path, blob)
    manifest = {'schema': MANIFEST_SCHEMA, 'generated_by': 'controller',
                'created_at_utc': created, 'helper_sha256': sha(__file__),
                'protocol_fingerprint': result['protocol_fingerprint'], 'task_fingerprint': result['task_fingerprint'],
                'task_slug': result['task_slug'], 'native_export_completed': False,
                'source_sha256': plan['sources'], 'generated_files': intent['generated_files'],
                'native_archive_sha256': archived, 'intent_sha256': sha(intent_path),
                'native_terminal': plan['terminal'], 'native_patch_call': plan['patch_call'],
                'audit_summary': plan['audit_summary'], 'candidate_budget': plan['candidate_budget'],
                'costs': plan['costs'], 'additional_api_calls': 0, 'additional_api_cost_usd': 0.0,
                'additional_gpu_evaluations': 0, 'scientific_measurements_changed': False}
    require(all(sha(Path(raw)) == value for raw, value in plan['sources'].items()),
            'Scientific evidence changed before export commit')
    patch.put_new(manifest_path, patch.json_bytes(manifest))
    return {**manifest, 'manifest_path': str(manifest_path), 'manifest_sha256': sha(manifest_path)}


def export_episode(episode, result, *, already_locked=False):
    """Return the sealed manifest; never promote the caller's result status."""
    episode = Path(episode)
    require(episode.is_absolute() and episode.resolve() == episode, 'Episode path must be canonical')
    context = patch.episode_context(episode/'episode-request.json')
    if already_locked:
        return _export_locked(episode, result)
    with patch.episode_lock(context):
        return _export_locked(episode, result)
