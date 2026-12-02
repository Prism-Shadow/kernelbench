#!/usr/bin/env python3
"""Meter immutable KernelBench submissions, not drafts, model turns, or RSI.

The native Agents still generate kernels and optimize Skills. This module only
admits submissions and invokes the existing developer evaluator. It is an
ordinary experiment budget gate, not a hostile-process security sandbox.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
STAGE_LIMITS = {'initial': 3, 'rollout': 4, 'selection': 3}
SCHEMA = 'kernelbench.candidate-budget/v1'
SCOPE = ('Counts submission attempts through this entry point, including failed '
         'and duplicate-source submissions; does not count unsubmitted drafts, '
         'hidden internal autotuning, or execution bypassing this entry point.')


class BudgetError(RuntimeError):
    pass


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def atomic_bytes(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.'+path.name+'.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def atomic_json(path, value):
    atomic_bytes(path, canonical(value)+b'\n')


def read_json(path):
    value = json.loads(Path(path).read_bytes())
    if not isinstance(value, dict):
        raise BudgetError('Expected an object: '+str(path))
    return value


def normalize_config(config):
    stage = config.get('stage')
    if (config.get('schema') != SCHEMA or stage not in STAGE_LIMITS or
            type(config.get('limit')) is not int or config['limit'] != STAGE_LIMITS[stage] or
            config.get('task_budget_total') != 10):
        raise BudgetError('Expected fixed candidate10 stage budget 3/4/3')
    if any(not isinstance(config.get(k), str) or not config[k] for k in ('task_slug','episode_id','real_cli')):
        raise BudgetError('Missing task, episode or evaluator identity')
    real_cli = Path(config['real_cli'])
    if not real_cli.is_absolute():
        raise BudgetError('real_cli must be the original evaluator file')
    options = config.get('eval_args', {})
    allowed = {'ref', 'backend', 'precision', 'level', 'build_dir'}
    if not isinstance(options, dict) or set(options)-allowed:
        raise BudgetError('Unknown fixed evaluator options')
    options = {'ref':'/workspace/model.py', 'backend':'auto', 'precision':'fp32',
               'level':0, 'build_dir':'/root/.cache/torch_extensions/dev_build', **options}
    if options['backend'] not in ('auto','cuda','triton','cute','tilelang','thunderkittens'):
        raise BudgetError('Unsupported backend')
    if options['precision'] not in ('fp32','fp16','bf16') or type(options['level']) is not int:
        raise BudgetError('Invalid precision or level')
    for key in ('ref','build_dir'):
        if not isinstance(options[key], str) or not Path(options[key]).is_absolute():
            raise BudgetError('Evaluator paths must be absolute')
    timeout = config.get('timeout_seconds', 180)
    if isinstance(timeout, bool) or not isinstance(timeout, (int,float)) or not math.isfinite(timeout) or timeout <= 0:
        raise BudgetError('timeout_seconds must be positive')
    return {**config, 'eval_args':options, 'timeout_seconds':timeout}


def load_config(path):
    config = normalize_config(read_json(path))
    real_cli, reference = Path(config['real_cli']), Path(config['eval_args']['ref'])
    if not real_cli.is_file() or real_cli.resolve() == Path(__file__).resolve() or not reference.is_file():
        raise BudgetError('Original evaluator or fixed reference is missing')
    actual = {'real_cli_sha256':sha(real_cli.read_bytes()),'reference_sha256':sha(reference.read_bytes())}
    if any(key in config and config[key] != value for key,value in actual.items()):
        raise BudgetError('Evaluator/reference fingerprint changed')
    effective = {**config, **actual}
    return effective, sha(canonical(effective))


@contextlib.contextmanager
def locked(ledger_dir):
    root = Path(ledger_dir)
    root.mkdir(parents=True, exist_ok=True)
    with (root/'budget.lock').open('a+b') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield root


def _empty(config, fingerprint):
    return {'schema':'kernelbench.candidate-ledger/v1','config_fingerprint':fingerprint,
            'task_slug':config['task_slug'],'episode_id':config['episode_id'],
            'stage':config['stage'],'limit':config['limit'],'task_budget_total':10,
            'scope':SCOPE,'effective_config':config,'attempts':[]}


def _result(root, entry):
    directory = root/'attempts'/entry['attempt_id']
    request_path = directory/'request.json'
    if sha(request_path.read_bytes()) != entry['request_sha256']:
        raise BudgetError('Attempt request changed')
    request = read_json(request_path)
    if (request['attempt_id'] != entry['attempt_id'] or request['source_sha256'] != entry['source_sha256'] or
            sha((directory/'source.py').read_bytes()) != entry['source_sha256']):
        raise BudgetError('Sealed candidate changed')
    path = directory/'result.json'
    if not path.is_file():
        if entry['status'] != 'running':
            raise BudgetError('Completed result is missing')
        return None
    raw = path.read_bytes()
    if entry.get('result_sha256') and sha(raw) != entry['result_sha256']:
        raise BudgetError('Attempt result changed')
    result = read_json(path)
    if (result.get('request_sha256') != entry['request_sha256'] or
            result.get('attempt_id') != entry['attempt_id'] or
            result.get('source_sha256') != entry['source_sha256'] or
            result.get('candidate_fingerprint') != request['candidate_fingerprint']):
        raise BudgetError('Result is not bound to this attempt')
    if result.get('status') not in ('completed','incomplete'):
        raise BudgetError('Unknown result status')
    for name in ('stdout','stderr'):
        output = (directory/(name+'.txt')).read_bytes()
        if sha(output) != result[name+'_sha256'] or output.decode() != result[name]:
            raise BudgetError('Evaluator output changed')
    return result


def _ledger(root, config, fingerprint):
    path = root/'ledger.json'
    ledger = read_json(path) if path.exists() else _empty(config, fingerprint)
    if (ledger.get('schema') != 'kernelbench.candidate-ledger/v1' or
            ledger.get('config_fingerprint') != fingerprint or ledger.get('limit') != config['limit'] or
            ledger.get('effective_config') != config):
        raise BudgetError('Ledger/config identity mismatch; no quota reset allowed')
    rows = ledger.get('attempts')
    if not isinstance(rows, list) or len(rows) > config['limit']:
        raise BudgetError('Invalid attempt count')
    for index, entry in enumerate(rows, 1):
        if entry.get('attempt_id') != f'attempt-{index:04d}' or entry.get('status') not in ('running','completed','incomplete'):
            raise BudgetError('Invalid attempt identity or state')
        result = _result(root, entry)
        request = read_json(root/'attempts'/entry['attempt_id']/'request.json')
        if (request.get('config_fingerprint') != fingerprint or request.get('fixed_eval_args') != config['eval_args'] or
                request.get('candidate_fingerprint') != sha(canonical({'source_sha256':entry['source_sha256'],'config_fingerprint':fingerprint}))):
            raise BudgetError('Attempt evaluator configuration changed')
        if result is not None:
            # A result committed before interruption is readable without
            # repeating the evaluator or mutating the source journal.
            entry['status'] = result['status']
            entry['result_sha256'] = sha((root/'attempts'/entry['attempt_id']/'result.json').read_bytes())
    return ledger


def _require_settled(ledger):
    if any(row['status'] != 'completed' for row in ledger['attempts']):
        raise BudgetError('A previous attempt is running/incomplete; inspect it, do not repeat feedback')


def _metrics(stdout):
    decoder = json.JSONDecoder()
    candidates = []
    for index, char in enumerate(stdout):
        if char == '{':
            try:
                value, _ = decoder.raw_decode(stdout[index:])
                if isinstance(value,dict) and type(value.get('compiled')) is bool:
                    candidates.append(value)
            except ValueError:
                pass
    if not candidates:
        return None
    value = candidates[-1]
    if value['compiled'] is False:
        return value
    if type(value.get('correctness')) is not bool or type(value.get('static_check_valid')) is not bool:
        return None
    if value['correctness'] and value.get('static_check_valid') is not False:
        performance = value.get('performance', {})
        for key in ('kernel_ms','ref_eager_ms','speedup_over_eager'):
            number = performance.get(key)
            if isinstance(number,bool) or not isinstance(number,(int,float)) or not math.isfinite(number) or number <= 0:
                return None
    return value


def _argv(config, command, source=None):
    argv = [sys.executable, config['real_cli'], command]
    if source is not None:
        argv.append(str(source))
    for key, value in config['eval_args'].items():
        argv.extend(['--'+key.replace('_','-'),str(value)])
    return list(config.get('worker_prefix', [])) + argv


def _submit_locked(config, fingerprint, root, ledger, source_path):
    if (root/'finalization.json').exists():
        raise BudgetError('Stage is already finalized; no extra submissions allowed')
    _require_settled(ledger)
    if len(ledger['attempts']) >= config['limit']:
        raise BudgetError('Candidate submission quota exhausted')
    source_path = Path(source_path)
    source = source_path.read_bytes()
    attempt_id = f'attempt-{len(ledger["attempts"])+1:04d}'
    directory = root/'attempts'/attempt_id
    if directory.exists():
        raise BudgetError('Unjournaled attempt directory exists; manual evidence recovery required')
    directory.mkdir(parents=True)
    atomic_bytes(directory/'source.py', source)
    if config.get('worker_prefix'):
        (directory/'source.py').chmod(0o444)
    candidate_identity = {'source_sha256':sha(source),'config_fingerprint':fingerprint}
    request = {'schema':'kernelbench.candidate-request/v1','attempt_id':attempt_id,
               'created_at_utc':now(),'source_original_path':str(source_path.resolve()),
               'source_sha256':sha(source),'source_path':str((directory/'source.py').resolve()),
               'candidate_fingerprint':sha(canonical(candidate_identity)),
               'config_fingerprint':fingerprint,'stage':config['stage'],
               'task_slug':config['task_slug'],'episode_id':config['episode_id'],
               'evaluator_command':_argv(config,'bench',(directory/'source.py').resolve()),
               'fixed_eval_args':config['eval_args'],
               'source_dependency_scope':'Single submitted source plus fixed evaluator/reference; external imports and internal autotuning are not independently counted'}
    atomic_json(directory/'request.json', request)
    entry = {'attempt_id':attempt_id,'status':'running','source_sha256':sha(source),
             'request_sha256':sha((directory/'request.json').read_bytes())}
    ledger['attempts'].append(entry)
    # Reserve before any evaluator process starts; crashes never refund quota.
    atomic_json(root/'ledger.json', ledger)
    started, process, error = now(), None, None
    stdout, stderr, returncode = '', '', None
    try:
        process = subprocess.Popen(request['evaluator_command'], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, encoding='utf-8', errors='replace', start_new_session=True)
        try:
            stdout, stderr = process.communicate(timeout=config['timeout_seconds'])
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
            error = 'evaluator_timeout'
        returncode = process.returncode
    except BaseException as exc:
        if process is not None and process.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
            returncode = process.returncode
        error = 'evaluator_interrupted:'+type(exc).__name__
    if config.get('worker_prefix'):
        subprocess.run(['pkill', '-KILL', '-u', '2002'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    metric = _metrics(stdout) if not error else None
    if returncode is not None and returncode < 0 and error is None:
        error = 'evaluator_terminated_by_signal'
    if metric is None and error is None:
        error = 'evaluator_did_not_return_a_complete_measurement'
    atomic_bytes(directory/'stdout.txt', stdout.encode())
    atomic_bytes(directory/'stderr.txt', stderr.encode())
    result = {'schema':'kernelbench.candidate-feedback/v1','attempt_id':attempt_id,
              'status':'incomplete' if error else 'completed','error':error,
              'source_sha256':sha(source),'source_path':request['source_path'],
              'candidate_fingerprint':request['candidate_fingerprint'],'request_sha256':entry['request_sha256'],
              'started_at_utc':started,'finished_at_utc':now(),'returncode':returncode,'metrics':metric,
              'stdout':stdout,'stderr':stderr,'stdout_sha256':sha(stdout.encode()),'stderr_sha256':sha(stderr.encode()),
              'cost_accounting':'API costs are recorded by the external native Agent ledger',
              'used':len(ledger['attempts']),'limit':config['limit'],'scope':SCOPE}
    atomic_json(directory/'result.json', result)
    entry.update(status=result['status'], result_sha256=sha((directory/'result.json').read_bytes()))
    atomic_json(root/'ledger.json', ledger)
    return result


def submit(config_path, ledger_dir, source_path='/workspace/model_new.py'):
    config, fingerprint = load_config(config_path)
    with locked(ledger_dir) as root:
        ledger = _ledger(root, config, fingerprint)
        return _submit_locked(config, fingerprint, root, ledger, source_path)


def status(config_path, ledger_dir, attempt_id=None):
    config, fingerprint = load_config(config_path)
    root = Path(ledger_dir)
    # A read-only snapshot; an atomically replaced journal never contains a
    # half-written entry. This command neither acquires quota nor runs a model.
    ledger = _ledger(root, config, fingerprint)
    if attempt_id is not None:
        entry = next((row for row in ledger['attempts'] if row['attempt_id'] == attempt_id), None)
        if entry is None:
            raise BudgetError('Unknown attempt')
        result = _result(root,entry)
        if result is None:
            return {**entry,'error':'unfinished_attempt_requires_inspection','recover_runs_evaluator':False}
        return result
    return {**ledger,'used':len(ledger['attempts']),'remaining':config['limit']-len(ledger['attempts']),
            'recover_runs_evaluator':False}


def _correct(result):
    metric = result.get('metrics') or {}
    return (result.get('status') == 'completed' and result.get('returncode') == 0 and
            metric.get('compiled') is True and metric.get('correctness') is True and
            metric.get('static_check_valid') is not False)


def finalize(config_path, ledger_dir, final_path='/workspace/model_new.py', *, allow_submit=True):
    config, fingerprint = load_config(config_path)
    final_path = Path(final_path)
    with locked(ledger_dir) as root:
        if config.get('worker_prefix') and not (root/'ledger.json').is_file():
            raise BudgetError('Strict broker initialization evidence is missing')
        ledger = _ledger(root, config, fingerprint)
        _require_settled(ledger)
        original_sha = sha(final_path.read_bytes()) if final_path.is_file() else None
        if (root/'finalization.json').exists():
            report = validate_budget_artifacts(root, config)
            if original_sha != report['final_source_sha256']:
                raise BudgetError('Final source changed after stage finalization')
            return report['finalization']
        completed = [_result(root,entry) for entry in ledger['attempts']]
        matching = [row for row in completed if row['source_sha256'] == original_sha]
        if not matching and original_sha is not None and allow_submit and len(completed) < config['limit']:
            measured = _submit_locked(config, fingerprint, root, ledger, final_path)
            if measured['status'] != 'completed':
                raise BudgetError('Final candidate evaluation is incomplete; no unmetered fallback')
            completed.append(measured)
            matching = [measured]
            decision = 'submitted_final_source_with_remaining_quota'
        else:
            decision = 'retained_already_submitted_final_source'
        if matching:
            chosen = matching[-1]
        else:
            correct = [row for row in completed if _correct(row)]
            if correct:
                chosen = max(correct,key=lambda row:row['metrics']['performance']['speedup_over_eager'])
                decision = 'fallback_best_admitted_correct'
            elif completed:
                chosen = completed[-1]
                decision = 'fallback_last_admitted_measured_failure'
            elif config.get('worker_prefix') and not allow_submit:
                # A real, initialized zero-attempt stage is a measured failure,
                # never permission to evaluate an unsubmitted draft for free.
                if original_sha is not None:
                    atomic_bytes(root/'unsubmitted-final.py', final_path.read_bytes())
                    final_path.unlink()
                result = {'schema':'kernelbench.candidate-finalization/v1','status':'completed',
                          'decision':'no_candidate_submitted','chosen_attempt_id':None,
                          'source_path':None,'source_sha256':None,'candidate_fingerprint':None,
                          'final_path':str(final_path.resolve()),'original_final_source_sha256':original_sha,
                          'copied_back':False,'used':0,'limit':config['limit'],'stage':config['stage'],
                          'config_fingerprint':fingerprint,'allow_submit':False,'scope':SCOPE}
                atomic_json(root/'finalization.json', result)
                return result
            else:
                raise BudgetError('No admitted measured candidate available for final verifier')
        source_path = root/'attempts'/chosen['attempt_id']/'source.py'
        content = source_path.read_bytes()
        if sha(content) != chosen['source_sha256']:
            raise BudgetError('Chosen candidate snapshot changed')
        if original_sha != chosen['source_sha256']:
            atomic_bytes(final_path, content)
        result = {'schema':'kernelbench.candidate-finalization/v1','status':'completed',
                  'decision':decision,'chosen_attempt_id':chosen['attempt_id'],
                  'source_path':str(source_path.resolve()),'source_sha256':chosen['source_sha256'],
                  'candidate_fingerprint':chosen['candidate_fingerprint'],
                  'final_path':str(final_path.resolve()),'original_final_source_sha256':original_sha,
                  'copied_back':original_sha != chosen['source_sha256'],
                  'used':len(ledger['attempts']),'limit':config['limit'],'stage':config['stage'],
                  'config_fingerprint':fingerprint,'allow_submit':allow_submit,'scope':SCOPE,
                  'final_verifier_note':'Final verifier rechecks this admitted snapshot; it is not a new generated candidate'}
        atomic_json(root/'finalization.json', result)
        return result


def validate_budget_artifacts(directory, expected_config):
    """Read-only host audit; never dereferences in-container absolute paths.

The caller independently binds the returned final hash to the adapter's final
capture. File hashes establish integrity relative to this transcript, not
adversarial security against a process allowed to rewrite the whole directory.
"""
    root = Path(directory)
    raw = read_json(root/'ledger.json')
    recorded = raw.get('effective_config')
    if not isinstance(recorded,dict):
        raise BudgetError('Missing effective evaluator config')
    expected = normalize_config(expected_config)
    for key in ('real_cli_sha256','reference_sha256'):
        value = recorded.get(key)
        if not isinstance(value,str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise BudgetError('Invalid evaluator/reference fingerprint')
        if key in expected and expected[key] != value:
            raise BudgetError('Unexpected evaluator/reference fingerprint')
        expected[key] = value
    fingerprint = sha(canonical(expected))
    ledger = _ledger(root,expected,fingerprint)
    _require_settled(ledger)
    final = read_json(root/'finalization.json')
    if (final.get('schema') != 'kernelbench.candidate-finalization/v1' or final.get('status') != 'completed' or
            final.get('config_fingerprint') != fingerprint or final.get('stage') != expected['stage'] or
            final.get('used') != len(ledger['attempts']) or final.get('limit') != expected['limit']):
        raise BudgetError('Finalization is not bound to completed ledger')
    rows, manifest = [], {}
    for entry in ledger['attempts']:
        result = _result(root,entry)
        if result is None or result.get('status') != 'completed' or result.get('error') is not None:
            raise BudgetError('Unfinished candidate cannot be finalized')
        if _metrics(result['stdout']) != result.get('metrics'):
            raise BudgetError('Recorded feedback disagrees with evaluator output')
        rows.append({'attempt_id':entry['attempt_id'],'status':result['status'],
                     'source_sha256':entry['source_sha256'],'candidate_fingerprint':result['candidate_fingerprint'],
                     'request_sha256':entry['request_sha256'],'result_sha256':entry['result_sha256'],
                     'returncode':result['returncode'],'correct':_correct(result),'metrics':result['metrics']})
        for name in ('source.py','request.json','result.json','stdout.txt','stderr.txt'):
            relative = f'attempts/{entry["attempt_id"]}/{name}'
            manifest[relative] = sha((root/relative).read_bytes())
    chosen = next((row for row in rows if row['attempt_id'] == final.get('chosen_attempt_id')),None)
    no_candidate = (bool(expected.get('worker_prefix')) and not rows and
                    final.get('decision') == 'no_candidate_submitted' and
                    final.get('allow_submit') is False and
                    all(final.get(key) is None for key in ('chosen_attempt_id','source_sha256','source_path','candidate_fingerprint')))
    if no_candidate and final.get('original_final_source_sha256') is not None:
        manifest['unsubmitted-final.py'] = sha((root/'unsubmitted-final.py').read_bytes())
        if manifest['unsubmitted-final.py'] != final['original_final_source_sha256']:
            raise BudgetError('Unsubmitted draft quarantine changed')
    if not no_candidate and (chosen is None or chosen['source_sha256'] != final.get('source_sha256') or
            chosen['candidate_fingerprint'] != final.get('candidate_fingerprint')):
        raise BudgetError('Final source was not admitted and measured')
    for name in ('ledger.json','finalization.json'):
        manifest[name] = sha((root/name).read_bytes())
    return {'complete':True,'stage':expected['stage'],'limit':expected['limit'],
            'used':len(rows),'remaining':expected['limit']-len(rows),'ledger_sha256':manifest['ledger.json'],
            'manifest_sha256':sha(canonical(manifest)),'artifact_manifest':manifest,
            'final_source_sha256':chosen['source_sha256'] if chosen else None,
            'final_attempt_id':chosen['attempt_id'] if chosen else None,
            'attempts':rows,'finalization':final,'config_fingerprint':fingerprint,'scope':SCOPE}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default=os.environ.get('KB_CANDIDATE_CONFIG','/opt/kernelbench/candidate-budget.json'))
    parser.add_argument('--ledger',default=os.environ.get('KB_CANDIDATE_LEDGER','/logs/agent/candidate-budget'))
    sub = parser.add_subparsers(dest='command',required=True)
    sub.add_parser('info')
    sub.add_parser('submit').add_argument('path',nargs='?',default='/workspace/model_new.py')
    sub.add_parser('status').add_argument('attempt_id',nargs='?')
    sub.add_parser('recover').add_argument('attempt_id')
    fin = sub.add_parser('finalize')
    fin.add_argument('path',nargs='?',default='/workspace/model_new.py')
    fin.add_argument('--no-submit',action='store_true')
    # Explicit messages for old commands prevent silently multiplying feedback.
    for command in ('compile','check','bench','profile'):
        sub.add_parser(command).add_argument('ignored',nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    try:
        if args.command in ('compile','check','bench','profile'):
            raise BudgetError('Use kb-eval submit PATH: compile/check/bench are one metered feedback attempt; direct '+args.command+' is disabled')
        if args.command == 'info':
            config, _ = load_config(args.config)
            return subprocess.call(_argv(config,'info'))
        if args.command == 'submit':
            value = submit(args.config,args.ledger,args.path)
        elif args.command == 'finalize':
            value = finalize(args.config,args.ledger,args.path,allow_submit=not args.no_submit)
        else:
            value = status(args.config,args.ledger,args.attempt_id)
        print(json.dumps(value,sort_keys=True,allow_nan=False))
        return 0 if value.get('status') not in ('incomplete','running') else 2
    except (BudgetError,OSError,ValueError,KeyError) as exc:
        print(json.dumps({'status':'error','error':str(exc),'scope':SCOPE}))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
