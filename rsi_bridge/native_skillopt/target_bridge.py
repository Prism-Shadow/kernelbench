"""Measured target-agent tool for a native PenguinHarness RSI controller.

This tool never proposes or edits a Skill. The outer PenguinHarness Agent runs
the official toolkit and supplies a Skill; this bridge creates a fresh target
state, runs Harbor, and reads the verifier's actual outputs. Version 1 supports
one SkillOpt outer update: initial(0), rollout(1), selection(1).

CLI: evaluate --episode /absolute/episode-request.json --kind initial|rollout|selection
              --round 0|1 --skill /absolute/episode-workspace/SKILL.md

Request fields (all paths absolute): schema=REQUEST_SCHEMA, protocol_config,
task_slug, task_source_sha256, seed, data_repo, legacy_runner_dir, harbor_bin,
install_bundle, adapter_dir, host_config_root, project_id, workspace_dir,
output_dir, target_base_state, gpu_lock_file, gpu_id. A seed identifies the
episode/repetition; the legacy target adapter has no model sampling-seed API.

The native controller must only receive ``feedback``/stdout. Journals and raw
Harbor artifacts are audit records, not agent instructions or grading code.
"""
from __future__ import annotations

import argparse
import copy
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
from typing import Any, Callable

from records import canonical_sha256, protocol_fingerprint, task_fingerprint, write_result_atomic
from runtime_audit import audit_thinking, normalize_usage

REQUEST_SCHEMA = 'kernelbench.native-episode-request/v1'
MEASUREMENT_SCHEMA = 'kernelbench.native-target-measurement/v1'
BASE_FILES = {'AGENTS.md', 'skills/kernelbench-optimization/SKILL.md'}
ORDER = [('initial', 0), ('rollout', 1), ('selection', 1)]
HERE = Path(__file__).resolve().parent
SPEEDUP_REWARD = 'correct_speedup_v1'


class BridgeError(RuntimeError):
    pass


class RecoveryRequired(BridgeError):
    pass


def reward_fields(metrics, verifier_reward, protocol_config):
    """Derive the optimization objective from sealed verifier measurements."""
    if type(verifier_reward) not in (int, float) or not math.isfinite(verifier_reward) or not 0 <= verifier_reward <= 1:
        raise BridgeError('Verifier reward is outside [0,1]')
    objective = protocol_config.get('optimization_reward', 'legacy_verifier_reward')
    if objective == 'legacy_verifier_reward':
        return {'reward': verifier_reward, 'score_100': 100 * verifier_reward}
    if objective != SPEEDUP_REWARD:
        raise BridgeError('Unknown optimization reward: ' + str(objective))
    for key in ('compiled', 'correctness'):
        if type(metrics.get(key)) is not bool:
            raise BridgeError('Invalid verifier flag ' + key)
    reward = 0.0
    # A verifier rejection (including static or timing checks) remains fatal
    # even when a partial metrics record contains correctness=True.
    if metrics['compiled'] and metrics['correctness'] and verifier_reward > 0:
        if metrics.get('error') or metrics.get('stream_hack_detected'):
            raise BridgeError('Successful verifier reward contradicts rejection diagnostics')
        for key in ('speedup_eager', 'kernel_ms', 'ref_eager_ms'):
            value = metrics.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise BridgeError('Invalid successful verifier timing: ' + key)
        reward = metrics['speedup_eager']
    elif verifier_reward > 0:
        raise BridgeError('Successful verifier reward requires compilation and correctness')
    return {'reward': reward, 'reward_metric': SPEEDUP_REWARD,
            'evaluation_passed': reward > 0,
            'verifier_reward': verifier_reward, 'verifier_score_100': 100 * verifier_reward}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hash_tree(path: str | Path) -> str:
    """Hash source files, excluding Python caches/.git and rejecting symlinks."""
    root = Path(path)
    if not root.is_dir() or root.is_symlink():
        raise BridgeError(f'Expected a real directory: {root}')
    files = {}
    for p in sorted(root.rglob('*')):
        if any(part in ('__pycache__', '.git') for part in p.relative_to(root).parts):
            continue
        if p.is_symlink():
            raise BridgeError(f'Symbolic link in immutable input: {p}')
        if p.is_file():
            files[p.relative_to(root).as_posix()] = file_sha256(p)
    return canonical_sha256(files)


def _absolute(value: Any, name: str, *, directory: bool | None = None) -> Path:
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise BridgeError(f'{name} must be an absolute path')
    p = Path(value).resolve()
    if directory is True and not p.is_dir():
        raise BridgeError(f'{name} directory does not exist')
    if directory is False and not p.is_file():
        raise BridgeError(f'{name} file does not exist')
    return p


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def load_request(path: str | Path) -> dict[str, Any]:
    request_path = _absolute(str(path), 'episode', directory=False)
    d = json.loads(request_path.read_text(encoding='utf-8'))
    if d.get('schema') != REQUEST_SCHEMA:
        raise BridgeError('Unsupported episode request schema')
    config = d['protocol_config']
    if config.get('method') != 'skillopt' or config.get('rounds') != 1:
        raise BridgeError('This bridge supports SkillOpt with one outer update only; slow/meta rounds require separate implementation')
    protocol = protocol_fingerprint(config)
    slug = d.get('task_slug')
    task = task_fingerprint(protocol, slug, d.get('task_source_sha256'), d.get('seed'))
    for key in ('data_repo', 'legacy_runner_dir', 'adapter_dir', 'host_config_root',
                'workspace_dir', 'target_base_state'):
        d[key] = _absolute(d.get(key), key, directory=True)
    for key in ('harbor_bin', 'install_bundle'):
        d[key] = _absolute(d.get(key), key, directory=False)
    for key in ('output_dir', 'gpu_lock_file'):
        d[key] = _absolute(d.get(key), key)
    if _inside(d['output_dir'], d['workspace_dir']):
        raise BridgeError('Audit output_dir must be outside the outer agent workspace')
    if not isinstance(d.get('project_id'), str) or not re.fullmatch(r'[A-Za-z0-9_-]+', d['project_id']):
        raise BridgeError('Invalid host project_id')
    if str(d.get('gpu_id', '0')) != '0':
        raise BridgeError('Pilot bridge only supports GPU 0')
    d['gpu_id'] = '0'
    target = config['target']
    if target.get('thinking') != 'max' or config['outer'].get('thinking') != 'max':
        raise BridgeError('This requested pilot requires max thinking for outer and target agents')
    if not isinstance(target.get('model'), str) or '/' not in target['model']:
        raise BridgeError('Target model must be provider/model')
    budget = target['budget']
    submissions = budget.get('candidate_submissions', {})
    if submissions.get('total') != 10 or submissions.get('stage_limits') != {'initial':3,'rollout':4,'selection':3}:
        raise BridgeError('This protocol requires the fixed 3/4/3 candidate submission budget')
    if type(budget.get('max_turns')) is not int or budget['max_turns'] <= 0:
        raise BridgeError('Explicit positive target budget.max_turns is required')
    timeout = budget.get('run_timeout', budget.get('timeout'))
    if timeout is None and type(budget.get('timeout_seconds')) is int:
        timeout = str(budget['timeout_seconds']) + 's'
    if not isinstance(timeout, str) or not re.fullmatch(r'[1-9][0-9]*[smh]', timeout):
        raise BridgeError('Finite target budget.run_timeout or timeout_seconds is required')
    d['_run_timeout'] = timeout
    expected_cli = config.get('verifier', {}).get('development_cli_sha256')
    if expected_cli and file_sha256(d['data_repo']/'harbor_kit/kb_eval_cli.py') != expected_cli:
        raise BridgeError('Development evaluator differs from the frozen protocol')
    task_path = d['data_repo'] / 'canonical_tasks' / slug
    if hash_tree(task_path) != d['task_source_sha256']:
        raise BridgeError('Task files differ from the locked task fingerprint')
    base = d['target_base_state']
    files = {p.relative_to(base).as_posix() for p in base.rglob('*') if p.is_file()}
    if files != BASE_FILES:
        raise BridgeError('Target initial state must contain exactly AGENTS.md and the baseline optimization SKILL.md')
    if hash_tree(base) != config['initial_state']['target_sha256']:
        raise BridgeError('Target initial state differs from the locked protocol')
    if hash_tree(d['adapter_dir']/'penguin_agent') != config.get('adapter_tree_sha256'):
        raise BridgeError('Penguin target adapter changed since protocol creation')
    if hash_tree(d['adapter_dir']/'penguin_agent') != config.get('effective_target_adapter_sha256'):
        raise BridgeError('Effective Penguin target adapter changed since protocol creation')
    code = {p.name: file_sha256(p) for p in Path(__file__).resolve().parent.glob('*.py')
            if not p.name.startswith('test_')}
    code['target_runner'] = file_sha256(d['legacy_runner_dir']/'run_rsi_kernelbench.py')
    if canonical_sha256(code) != config['code_sha256']:
        raise BridgeError('Native bridge or target execution code changed since protocol creation')
    if config.get('cli_bundle_sha256') and file_sha256(d['install_bundle']) != config['cli_bundle_sha256']:
        raise BridgeError('Target CLI bundle changed since protocol creation')
    compose_sha = config['verifier']['settings'].get('compose_sha256')
    if compose_sha and file_sha256(d['data_repo']/'docker/gpu-compose.yaml') != compose_sha:
        raise BridgeError('GPU compose configuration changed since protocol creation')
    d.update(_request_path=request_path, _request_sha256=file_sha256(request_path),
             _protocol_fingerprint=protocol, _task_fingerprint=task)
    return d


def _load_runner(d: dict[str, Any]):
    directory = d['legacy_runner_dir']
    source = HERE / 'target_execution.py'
    if not source.is_file():
        raise BridgeError('Missing legacy target execution helper')
    for p in (directory, d['data_repo'] / 'adapters', d['adapter_dir']):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    spec = importlib.util.spec_from_file_location('_native_target_harbor_runner', source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.PREPARE_WORKERS = 1
    module.HARNESS_IMPORT_PATHS['penguin'] = ('strict_native_agent:StrictNativeAgent'
        if d.get('protocol_config', {}).get('execution_boundary') == 'broker_seccomp_v1'
        else 'isolated_native_agent:IsolatedNativeAgent')
    return module


def package_target_state_tar(skill_data: bytes, agents_data: bytes, out_path: str | Path) -> Path:
    """Package the two fixed state paths without altering either file's bytes.

    Tar metadata and gzip timestamps are fixed, so identical initial state yields
    identical artifacts independently of packaging time, host user, and path.
    No mutable memory or optimizer state is eligible for this archive.
    """
    if not isinstance(skill_data, bytes) or not isinstance(agents_data, bytes):
        raise TypeError('Target state files must be exact bytes')
    files = {'AGENTS.md':agents_data, 'skills/kernelbench-optimization/SKILL.md':skill_data}
    out_path = Path(out_path)
    with out_path.open('wb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode='w', format=tarfile.USTAR_FORMAT) as archive:
                for name, content in sorted(files.items()):
                    member = tarfile.TarInfo(name)
                    member.size = len(content)
                    member.mode = 0o644
                    member.mtime = member.uid = member.gid = 0
                    member.uname = member.gname = ''
                    archive.addfile(member, io.BytesIO(content))
    return out_path


@contextmanager
def _lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise BridgeError(f'Another native target evaluation holds lock: {path}') from e
        yield


@contextmanager
def _environment(d, kind=None, seed_path=None):
    env = {
        'KB_INSTALL_BUNDLE': str(d['install_bundle']),
        'ADAPTER_DIR': f'{HERE}:{d["adapter_dir"]}',
        'PENGUIN_HOME': str(d['host_config_root']),
        'PENGUIN_PROJECT_ID': d['project_id'],
        'KB_GPU_ID': d['gpu_id'],
        'PYTHONPATH': ':'.join(map(str, (Path(__file__).resolve().parent, d['legacy_runner_dir'], d['data_repo']/'adapters', d['adapter_dir']))),
    }
    if kind is not None:
        env.update(KB_CANDIDATE_STAGE=kind, KB_CANDIDATE_BUDGET_SEED=str(seed_path))
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def candidate_config(d, kind):
    value = {'schema':'kernelbench.candidate-budget/v1', 'stage':kind,
            'limit':{'initial':3,'rollout':4,'selection':3}[kind],
            'task_slug':d['task_slug'], 'episode_id':d['_task_fingerprint'],
            'task_budget_total':10, 'real_cli':'/opt/kernelbench/kb_eval_cli.py',
            'real_cli_sha256':file_sha256(Path(d['data_repo'])/'harbor_kit/kb_eval_cli.py'),
            'reference_sha256':file_sha256(Path(d['data_repo'])/'canonical_tasks'/d['task_slug']/'environment/model.py'),
            'timeout_seconds':180,
            'eval_args':{'ref':'/workspace/model.py','backend':'auto','precision':'fp32',
                         'level':int(d['task_slug'][5]),
                         'build_dir':'/root/.cache/torch_extensions/dev_build'}}
    if d['protocol_config'].get('execution_boundary') == 'broker_seccomp_v1':
        value['eval_args']['build_dir'] = '/home/kbworker/build'
        value['worker_prefix'] = ['python3', '-I', '/opt/kb-budget/gpu_guard.py', 'worker', '--']
    return value


def candidate_budget_evidence(measured, d, kind):
    from candidate_budget import validate_budget_artifacts
    trial = Path(measured['raw_paths']['trial_dir'])
    evidence = validate_budget_artifacts(trial/'agent/candidate-budget', candidate_config(d,kind))
    if evidence.get('complete') is not True:
        raise RecoveryRequired('Candidate submission ledger is incomplete')
    if evidence.get('final_source_sha256') != measured.get('candidate_source_sha256'):
        raise RecoveryRequired('Final verifier candidate was not admitted by the candidate budget')
    evidence['artifact_directory'] = str(trial/'agent/candidate-budget')
    return evidence


@contextmanager
def _audit_stdout(path: Path):
    """Capture Python and child-process output; stdout remains one feedback JSON."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = (os.dup(1), os.dup(2))
    try:
        with path.open('a', encoding='utf-8') as log:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            with redirect_stdout(log), redirect_stderr(log):
                yield
    finally:
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        os.close(saved[0])
        os.close(saved[1])


def _costs(jobs: Path, job_name: str) -> dict[str, Any]:
    values = []
    missing = []
    partial = []
    attempts = []
    seen = set()
    for name in (job_name, job_name + '_retry1'):
        for path in (jobs / name).glob('*/result.json'):
            if path.resolve() in seen:
                continue
            seen.add(path.resolve())
            row = json.loads(path.read_text())
            agent = row.get('agent_result') or {}
            metadata = agent.get('metadata') or {}
            ledger_path = path.parent/'agent/penguin-cost-by-session.json'
            usage = normalize_usage(json.loads(ledger_path.read_text())) if ledger_path.is_file() else normalize_usage(None)
            value = usage['cost_usd'] if usage['cost_usd'] is not None else agent.get('cost_usd')
            pricing_complete = usage['complete'] if ledger_path.is_file() else metadata.get('cost_complete') is True
            if metadata.get('cost_complete') is False:
                pricing_complete = False
            if value is not None and not pricing_complete:
                partial.append(str(path))
            if value is None:
                missing.append(str(path))
            elif type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise BridgeError('Malformed target cost in Harbor artifact')
            else:
                values.append(float(value))
            attempts.append({'result_path': str(path), 'finished_at': row.get('finished_at'),
                             'cost_usd': value, 'cost_complete':pricing_complete,
                             'usage_path':str(ledger_path) if ledger_path.is_file() else None,
                             'usage':usage})
    total = math.fsum(values) if values else None
    complete = bool(attempts) and not missing and not partial and all(a['finished_at'] for a in attempts)
    tokens = {}
    known_tokens = {}
    for field in ('input','output','total','cache_read','cache_write'):
        counts=[a['usage']['tokens'][field] for a in attempts]
        known_tokens[field]=sum(c for c in counts if c is not None) if any(c is not None for c in counts) else None
        tokens[field]=sum(counts) if counts and all(c is not None for c in counts) else None
    return {'cost_usd': total, 'complete': complete,
            'status': 'known' if complete else ('lower_bound' if values else 'missing'),
            'attempts': attempts, 'missing_cost_attempts': missing, 'partial_cost_attempts':partial,
            'tokens':tokens, 'known_tokens':known_tokens,
            'token_breakdown_complete':bool(attempts) and all(a['usage']['token_breakdown_complete'] for a in attempts)}


def _finite(value: Any, name: str) -> float:
    if type(value) not in (float, int) or not math.isfinite(value):
        raise BridgeError(f'Invalid verifier numeric field {name}')
    return float(value)


def _measured(raw: Any, d: dict[str, Any], jobs: Path, job_name: str) -> dict[str, Any]:
    m = asdict(raw) if is_dataclass(raw) else dict(raw)
    trial = Path(m.get('trial_dir', '')).resolve()
    allowed = (jobs / job_name, jobs / (job_name + '_retry1'))
    if not any(_inside(trial, p) and trial != p for p in allowed):
        raise RecoveryRequired('Target returned an unexpected trial location')
    if m.get('infra_error') or m.get('agent_ran') is False:
        raise RecoveryRequired('Target infrastructure failure requires recovery; no scored completion')
    result_path = trial / 'result.json'
    metrics_path = trial / 'verifier/kernelbench_metrics.json'
    reward_path = trial / 'verifier/reward.json'
    if not all(p.is_file() for p in (result_path, metrics_path, reward_path)):
        raise RecoveryRequired('Missing authoritative target verifier artifacts')
    result = json.loads(result_path.read_text())
    metrics = json.loads(metrics_path.read_text())
    rewards = json.loads(reward_path.read_text())
    if not result.get('finished_at'):
        raise RecoveryRequired('Target result has not finished')
    reward = _finite(rewards.get('reward') if isinstance(rewards, dict) else rewards, 'reward')
    if not 0 <= reward <= 1:
        raise BridgeError('Verifier reward is outside [0,1]')
    for key in ('compiled', 'correctness'):
        if type(metrics.get(key)) is not bool:
            raise BridgeError(f'Invalid verifier flag {key}')
    measured = {
        **reward_fields(metrics, reward, d['protocol_config']),
        'compiled': metrics['compiled'], 'correctness': metrics['correctness'],
        'speedup_eager': _finite(metrics.get('speedup_eager', 0), 'speedup_eager'),
        'kernel_ms': _finite(metrics.get('kernel_ms', 0), 'kernel_ms'),
        'ref_eager_ms': _finite(metrics.get('ref_eager_ms', 0), 'ref_eager_ms'),
        'error': metrics.get('error'),
        'wall_seconds': m.get('wall_seconds'), 'llm_calls': m.get('llm_calls'),
        'n_input_tokens': (result.get('agent_result') or {}).get('n_input_tokens'),
        'n_output_tokens': (result.get('agent_result') or {}).get('n_output_tokens'),
        'raw_paths': {'trial_dir': str(trial), 'result': str(result_path),
                      'metrics': str(metrics_path), 'reward': str(reward_path)},
        'raw_sha256': {k: file_sha256(p) for k, p in [('result', result_path), ('metrics', metrics_path), ('reward', reward_path)]},
        'target_cost': _costs(jobs, job_name),
        'seed_semantics': 'episode_repetition_identifier; gateway_sampling_seed_not_supported_by_target_adapter',
    }
    correct = measured['compiled'] and measured['correctness'] and measured.get('evaluation_passed', True)
    measured.update(fast_0=int(correct), fast_1=int(correct and measured['speedup_eager'] > 1),
                    fast_2=int(correct and measured['speedup_eager'] > 2))
    measured['target_thinking_audit'] = audit_thinking(trial/'agent/penguin/traces', expected='max')
    source = trial/'agent/candidate.py'
    capture_path = trial/'agent/candidate-capture.json'
    capture = json.loads(capture_path.read_text()) if capture_path.is_file() else {}
    captured = (source.is_file() and _inside(source.resolve(), trial/'agent')
                and capture.get('schema') == 'kernelbench.candidate-capture/v1'
                and capture.get('status') == 'captured'
                and capture.get('stage') == 'after_target_before_verifier'
                and capture.get('sha256') == file_sha256(source))
    source = source if captured else None
    measured['candidate_capture_verified'] = captured
    measured['candidate_capture_record_path'] = str(capture_path) if capture_path.is_file() else None
    measured['candidate_source_available'] = source is not None
    measured['candidate_source_path'] = str(source) if source else None
    measured['candidate_source_sha256'] = file_sha256(source) if source else None
    return measured


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: ('<redacted>' if k.lower() in ('api_key', 'apikey', 'authorization', 'access_token', 'secret', 'password') else _redact(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v) for v in value]
    if isinstance(value, str):
        return re.sub(r'\b(?:ep_|sk-)[A-Za-z0-9_-]{16,}', '<redacted>', value)
    return value


def _feedback(measured: dict[str, Any], d, slot: str) -> dict[str, Any]:
    dest = d['workspace_dir'] / 'feedback' / slot
    dest.mkdir(parents=True, exist_ok=True)
    trial = Path(measured['raw_paths']['trial_dir'])
    trajectories = []
    src = trial / 'agent/trajectory.json'
    sources = [src] if src.is_file() else []
    for extension in ('*.json', '*.jsonl'):
        sources.extend(sorted((trial/'agent/penguin/traces').rglob(extension)))
    for source in sources:
        if source.is_symlink() or not _inside(source.resolve(), trial/'agent'):
            continue
        relative = source.relative_to(trial/'agent')
        target = dest/'trajectories'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        text = source.read_text(encoding='utf-8', errors='replace')
        try:
            if source.suffix == '.jsonl':
                text = '\n'.join(json.dumps(_redact(json.loads(line)), ensure_ascii=False) for line in text.splitlines() if line.strip()) + '\n'
            else:
                text = json.dumps(_redact(json.loads(text)), ensure_ascii=False, indent=2) + '\n'
        except ValueError:
            text = _redact(text)
        target.write_text(text, encoding='utf-8')
        trajectories.append(str(target))
    feedback = {k: measured.get(k) for k in (
        'task_slug', 'kind', 'round', 'candidate_id', 'reward', 'score_100', 'compiled', 'correctness',
        'speedup_eager', 'kernel_ms', 'ref_eager_ms', 'fast_0', 'fast_1', 'fast_2',
        'method_accepted', 'incumbent_reward_before', 'accepted_reward_after', 'skill_sha256',
        'accepted_skill_sha256', 'candidate_source_available', 'candidate_source_sha256', 'target_thinking_audit',
        'reused_from')}
    if measured.get('reward_metric') == SPEEDUP_REWARD:
        feedback.pop('score_100', None)
        feedback.update({key: measured[key] for key in
                         ('reward_metric', 'evaluation_passed', 'verifier_reward', 'verifier_score_100')})
    feedback.update(status='completed', trajectories=trajectories,
                    cost={k: measured['target_cost'][k] for k in ('cost_usd', 'complete', 'status')},
                    diagnostic=_redact(str(measured.get('error') or '')))
    # The model can inspect its generated candidate, never a grader script.
    if measured['candidate_source_available']:
        target = dest / 'model_new.py'
        shutil.copyfile(measured['candidate_source_path'], target)
        feedback['candidate_source'] = str(target)
    skill_target = dest / 'accepted_SKILL.md'
    shutil.copyfile(measured['accepted_skill_path'], skill_target)
    feedback['accepted_skill_path'] = str(skill_target)
    write_result_atomic(dest/'feedback.json', feedback)
    return feedback


def _recover_raw(jobs: Path, job_name: str) -> dict[str, Any]:
    """Read the last attempt only; never launch/retry a target evaluation."""
    latest = jobs/(job_name+'_retry1')
    if not latest.exists():
        latest = jobs/job_name
    results = list(latest.glob('*/result.json'))
    if len(results) != 1:
        raise RecoveryRequired('Recovery requires exactly one finished trial in the last Harbor attempt')
    result = json.loads(results[0].read_text())
    if not result.get('finished_at') or result.get('exception_info'):
        raise RecoveryRequired('The last Harbor attempt is unfinished or has an exception')
    wall = None
    if result.get('started_at'):
        try:
            wall = (datetime.fromisoformat(result['finished_at'].replace('Z','+00:00'))
                    - datetime.fromisoformat(result['started_at'].replace('Z','+00:00'))).total_seconds()
        except (TypeError, ValueError):
            pass
    return {'trial_dir':str(results[0].parent), 'agent_ran':True,
            'infra_error':None, 'wall_seconds':wall, 'llm_calls':None}


def _reuse_incumbent(incumbent: dict[str, Any]) -> dict[str, Any]:
    measured = copy.deepcopy(incumbent)
    measured.pop('feedback', None)
    zero_tokens = {k:0 for k in ('input','output','total','cache_read','cache_write')}
    measured.update(reused_from='initial-r00', wall_seconds=0,
                    llm_calls=0, n_input_tokens=0, n_output_tokens=0,
                    target_cost={'cost_usd':0., 'complete':True, 'status':'known',
                        'attempts':[], 'missing_cost_attempts':[], 'partial_cost_attempts':[],
                        'tokens':zero_tokens, 'known_tokens':dict(zero_tokens),
                        'token_breakdown_complete':True, 'reason':'No target request; unchanged candidate reuses incumbent selection'})
    return measured


def evaluate(episode: str | Path, kind: str, round_index: int, skill: str | Path,
             *, runner_loader: Callable = _load_runner, _recover: bool = False) -> dict[str, Any]:
    d = load_request(episode)
    if (kind, round_index) not in ORDER:
        raise BridgeError('Expected initial round 0, rollout round 1, or selection round 1')
    skill_path = _absolute(str(skill), 'skill', directory=False)
    frozen_skill = d['output_dir']/'states'/f'{kind}-r{round_index:02d}.SKILL.md'
    if not _inside(skill_path, d['workspace_dir']) and not (_recover and skill_path == frozen_skill):
        raise BridgeError('Skill must be inside this episode workspace')
    skill_data = skill_path.read_bytes()
    if len(skill_data) > 1024 * 1024:
        raise BridgeError('Skill exceeds one MiB')
    skill_data.decode('utf-8')
    skill_hash = hashlib.sha256(skill_data).hexdigest()
    base = d['target_base_state']
    base_skill = base/'skills/kernelbench-optimization/SKILL.md'
    if kind == 'initial' and skill_data != base_skill.read_bytes():
        raise BridgeError('Initial Skill must exactly match the fixed baseline')
    out = d['output_dir']
    out.mkdir(parents=True, exist_ok=True)
    with _lock(out/'episode.lock'), _lock(d['gpu_lock_file']):
        for name in ('journals', 'measured', 'states', 'harbor_jobs', 'logs', 'budget-seeds'):
            (out/name).mkdir(exist_ok=True)
        binding_path = out/'episode-binding.json'
        binding = {'request_sha256': d['_request_sha256'],
                   'protocol_fingerprint': d['_protocol_fingerprint'],
                   'task_fingerprint': d['_task_fingerprint']}
        if binding_path.exists():
            if json.loads(binding_path.read_text()) != binding:
                raise BridgeError('Output directory is bound to a different immutable episode request')
        else:
            write_result_atomic(binding_path, binding)
        slot = f'{kind}-r{round_index:02d}'
        journal_path = out/'journals'/(slot+'.json')
        measured_path = out/'measured'/(slot+'.json')
        previous = None
        if journal_path.exists():
            previous = json.loads(journal_path.read_text())
            if previous.get('skill_sha256') != skill_hash:
                raise BridgeError('An evaluation slot cannot be reused with a different Skill')
            if previous.get('status') != 'completed' and not _recover:
                raise RecoveryRequired('This evaluation was already started; recover its artifacts before retrying to avoid duplicate charges')
            if previous.get('status') == 'completed':
                if not measured_path.is_file() or file_sha256(measured_path) != previous.get('measured_sha256'):
                    raise RecoveryRequired('Completed measurement artifact changed or is missing')
                measured = json.loads(measured_path.read_text())
                saved = measured.get('candidate_budget', {})
                reuse = kind == 'selection' and saved.get('reused_from') == 'initial-r00'
                verified = candidate_budget_evidence(measured, d, 'initial' if reuse else kind)
                if reuse:
                    if saved.get('used') != 0 or saved.get('final_source_sha256') != verified.get('final_source_sha256'):
                        raise RecoveryRequired('Reused candidate budget evidence changed')
                elif any(saved.get(k) != verified.get(k) for k in
                         ('used','limit','manifest_sha256','ledger_sha256','final_source_sha256')):
                    raise RecoveryRequired('Completed candidate budget evidence changed')
                if kind == 'selection':
                    from skill_patch import verify_receipt
                    receipt = verify_receipt(d['_request_path'], already_locked=True)
                    if receipt.get('candidate_sha256') != skill_hash:
                        raise RecoveryRequired('Completed selection patch evidence changed')
                return measured['feedback']
        elif _recover:
            raise RecoveryRequired('No previous evaluation journal exists to recover')
        prior = {}
        for pkind, pround in ORDER[:ORDER.index((kind, round_index))]:
            path = out/'journals'/f'{pkind}-r{pround:02d}.json'
            if not path.is_file() or json.loads(path.read_text()).get('status') != 'completed':
                raise BridgeError(f'{kind} requires completed {pkind} round {pround}')
            prior_path = out/'measured'/f'{pkind}-r{pround:02d}.json'
            if not prior_path.is_file() or file_sha256(prior_path) != json.loads(path.read_text()).get('measured_sha256'):
                raise RecoveryRequired('Earlier completed measurement artifact changed or is missing')
            prior[pkind] = json.loads(prior_path.read_text())
            verified_prior = candidate_budget_evidence(prior[pkind], d, pkind)
            if any(prior[pkind].get('candidate_budget', {}).get(k) != verified_prior.get(k)
                   for k in ('used','limit','manifest_sha256','ledger_sha256','final_source_sha256')):
                raise RecoveryRequired('Earlier candidate budget evidence changed')
        incumbent = prior.get('initial')
        if kind == 'rollout' and skill_hash != incumbent['accepted_skill_sha256']:
            raise BridgeError('Rollout must use the current accepted Skill')
        if kind == 'selection':
            from skill_patch import verify_receipt
            receipt = verify_receipt(d['_request_path'], already_locked=True)
            if receipt.get('candidate_sha256') != skill_hash:
                raise BridgeError('Selection Skill does not match the sealed bounded native patch')
        jobs = out/'harbor_jobs'
        job_name = f'native_{d["task_slug"][:45]}_{kind}_r{round_index}_{d["_task_fingerprint"][:10]}'
        if not _recover and any((jobs/name).exists() for name in (job_name, job_name+'_retry1')):
            raise RecoveryRequired('Existing Harbor artifacts have no completed journal; refusing to run again')
        journal = previous if _recover else {**binding, 'kind': kind, 'round': round_index,
                   'skill_sha256': skill_hash, 'job_name': job_name,
                   'status': 'running', 'started_at_utc': now()}
        if not _recover:
            write_result_atomic(journal_path, journal)
        skill_snapshot = out/'states'/(slot+'.SKILL.md')
        if not _recover:
            skill_snapshot.write_bytes(skill_data)
        tar_path = out/'states'/(slot+'.tar.gz')
        seed_path = out/'budget-seeds'/(slot+'.json')
        seed = candidate_config(d, kind)
        if seed_path.exists():
            if json.loads(seed_path.read_text()) != seed:
                raise RecoveryRequired('Candidate budget seed changed')
        elif _recover:
            raise RecoveryRequired('Candidate budget seed is missing')
        else:
            write_result_atomic(seed_path, seed)
        try:
            unchanged = kind == 'selection' and skill_hash == incumbent['accepted_skill_sha256']
            if _recover:
                if journal.get('job_name') != job_name or not tar_path.is_file() or file_sha256(tar_path) != journal.get('target_state_tar_sha256'):
                    raise RecoveryRequired('Frozen target state is missing or changed; cannot recover')
                measured = _reuse_incumbent(incumbent) if unchanged else _measured(_recover_raw(jobs, job_name), d, jobs, job_name)
                journal['recovered_at_utc'] = now()
            elif unchanged:
                shutil.copyfile(incumbent['target_state_tar'], tar_path)
                measured = _reuse_incumbent(incumbent)
            else:
                runner = runner_loader(d)
                package_target_state_tar(skill_data, (base/'AGENTS.md').read_bytes(), tar_path)
                journal['target_state_tar_sha256'] = file_sha256(tar_path)
                write_result_atomic(journal_path, journal)
                with _environment(d, kind, seed_path), _audit_stdout(out/'logs'/(slot+'.log')):
                    raw = runner.run_harbor_trial(
                        harbor_bin=str(d['harbor_bin']), data_repo_dir=d['data_repo'],
                        split_name='native-tasklocal', task_slug=d['task_slug'], harness='penguin',
                        model_name=d['protocol_config']['target']['model'], thinking='max',
                        penguin_version=d['protocol_config']['penguin_cli_version'],
                        run_timeout=d['_run_timeout'], max_turns=d['protocol_config']['target']['budget']['max_turns'],
                        agent_state_tar=tar_path, jobs_dir=jobs, job_name=job_name, gpu_id=d['gpu_id'])
                measured = _measured(raw, d, jobs, job_name)
            if unchanged:
                measured['candidate_budget'] = {
                    'complete':True,'stage':'selection','limit':3,'used':0,'remaining':3,
                    'reused_from':'initial-r00','reason':'Unchanged Skill reuses the incumbent; no new candidate submission',
                    'final_source_sha256':measured.get('candidate_source_sha256')}
            else:
                measured['candidate_budget'] = candidate_budget_evidence(measured, d, kind)
            prior_used = sum(m['candidate_budget']['used'] for m in prior.values())
            if prior_used + measured['candidate_budget']['used'] > 10:
                raise RecoveryRequired('Per-question candidate submission budget exceeded')
            journal['target_state_tar_sha256'] = file_sha256(tar_path)
            accepted = kind == 'initial' or (kind == 'selection' and measured['reward'] > incumbent['accepted_reward_after'])
            accepted_path = skill_snapshot if accepted else Path(incumbent['accepted_skill_path'])
            accepted_hash = skill_hash if accepted else incumbent['accepted_skill_sha256']
            accepted_reward = measured['reward'] if accepted else incumbent['accepted_reward_after']
            measured.update(schema=MEASUREMENT_SCHEMA, status='completed',
                            protocol_fingerprint=d['_protocol_fingerprint'], task_fingerprint=d['_task_fingerprint'],
                            task_slug=d['task_slug'], seed=d['seed'], kind=kind, round=round_index,
                            candidate_id=slot, skill_sha256=skill_hash, skill_path=str(skill_snapshot),
                            target_state_tar=str(tar_path), target_state_tar_sha256=file_sha256(tar_path),
                            method_accepted=accepted, incumbent_reward_before=incumbent['accepted_reward_after'] if incumbent else None,
                            accepted_reward_after=accepted_reward, accepted_skill_path=str(accepted_path),
                            accepted_skill_sha256=accepted_hash, finished_at_utc=now())
            reason = None
            if not measured['target_thinking_audit']['passed']:
                reason = 'Target runtime trace does not establish max thinking for all requests'
            elif measured['correctness'] and not measured['candidate_source_available']:
                reason = 'Correct target candidate source was not exported'
            if reason:
                measured.update(status='needs_recovery', recovery_reason=reason)
                write_result_atomic(measured_path, measured)
                raise RecoveryRequired(reason)
            measured['feedback'] = _feedback(measured, d, slot)
            write_result_atomic(measured_path, measured)
            journal.update(status='completed', finished_at_utc=now(),
                           measured_path=str(measured_path), measured_sha256=file_sha256(measured_path))
            write_result_atomic(journal_path, journal)
            return measured['feedback']
        except BaseException as exc:
            costs = _costs(jobs, job_name)
            journal.update(status='needs_recovery', failed_at_utc=now(),
                           error_type=type(exc).__name__, target_cost=costs)
            write_result_atomic(journal_path, journal)
            if not measured_path.exists():
                write_result_atomic(measured_path, {**binding, 'schema': MEASUREMENT_SCHEMA,
                    'status':'needs_recovery', 'kind':kind, 'round':round_index,
                    'task_slug':d['task_slug'], 'skill_sha256':skill_hash,
                    'target_cost':costs, 'error_type':type(exc).__name__})
            raise


def recover(episode: str | Path, kind: str, round_index: int) -> dict[str, Any]:
    """Finalize retained completed artifacts without any API or Harbor call."""
    d = load_request(episode)
    frozen = d['output_dir']/'states'/f'{kind}-r{round_index:02d}.SKILL.md'
    return evaluate(episode, kind, round_index, frozen, _recover=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    command = commands.add_parser('evaluate')
    command.add_argument('--episode', required=True, type=Path)
    command.add_argument('--kind', required=True, choices=['initial','rollout','selection'])
    command.add_argument('--round', required=True, type=int, dest='round_index')
    command.add_argument('--skill', required=True, type=Path)
    command = commands.add_parser('recover')
    command.add_argument('--episode', required=True, type=Path)
    command.add_argument('--kind', required=True, choices=['initial','rollout','selection'])
    command.add_argument('--round', required=True, type=int, dest='round_index')
    args = parser.parse_args()
    try:
        result = (recover(args.episode, args.kind, args.round_index) if args.command == 'recover'
                  else evaluate(args.episode, args.kind, args.round_index, args.skill))
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except Exception as exc:
        # Keep raw exception text/paths out of the agent channel. The journal
        # and audit log retain recovery evidence without pretending success.
        print(json.dumps({'status':'error', 'error_type':type(exc).__name__,
                          'message':str(exc) if isinstance(exc, BridgeError) else 'Target evaluation failed; inspect host audit journal',
                          'recovery_required':isinstance(exc, RecoveryRequired)}))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
