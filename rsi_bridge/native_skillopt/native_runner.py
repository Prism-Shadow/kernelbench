"""Native PenguinHarness SkillOpt coordinator, one isolated runtime per question.

Python provisions, measures and records; all reflection and Skill edits occur
inside the official-toolkit PenguinHarness Agent's continuing Session.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request

from records import (RESULT_SCHEMA, canonical_sha256, load_reusable_result,
                     protocol_fingerprint, select_best_correct, summarize_results,
                     task_fingerprint, write_result_atomic)
from runtime_audit import audit_thinking, normalize_usage, audit_terminal
from native_evidence import audit_toolkit_reads
from controller_exports import export_episode

HERE = Path(__file__).resolve().parent
PROJECT = 'default_project'
AGENT = 'rsi_optimizer'
BASE_SKILL = '''---
name: kernelbench-optimization
description: Optimize the supplied GPU operator using the documented KernelBench tools.
version: baseline-1
---
# GPU operator optimization
Read the supplied task and inspect hardware and tensor shapes with kb-eval info.
Implement ModelNew in /workspace/model_new.py with CUDA C++ or Triton.
Use kb-eval submit /workspace/model_new.py for combined compilation, correctness
and timing feedback. Every submission counts, including failed or duplicate code.
Submit the final source before ending; only submitted, measured sources are retained.
<!-- SLOW_UPDATE_START -->
<!-- SLOW_UPDATE_END -->
'''
TARGET_READER = '''# KernelBench target Agent
Complete only the supplied task. Read skills/kernelbench-optimization/SKILL.md
and apply it to this task. Do not run an RSI optimizer. Keep model_new.py valid.
Each invocation is a fresh solving Session. No previous answers or memory exist.
Use only kb-eval info and kb-eval submit for development feedback. Do not bypass
the submission gate or invoke the underlying evaluator directly.
'''
OUTER_READER = '''# Independent KernelBench SkillOpt learner
Read training-request.json in the Workspace, then use read_file to read the
complete installed official skillopt-rsi-toolkit SKILL.md and references/training.md
before acting. Use their absolute paths so the audit can confirm these reads.
Follow the task-local protocol in the request. You are the native RSI Agent;
perform reflection, rank localized edits, and author the candidate Skill yourself.
Use the supplied target_bridge command to invoke a separate PenguinHarness target
Agent and receive real GPU verifier feedback. Do not call a model API directly,
write candidate kernel code yourself, edit the bridge, evaluator, or configuration,
or read any other question's results, Skill, memory, or conversations.
Keep optimizer notes in this Workspace only. Never change model or turn budgets.
'''


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_sha(path):
    path = Path(path)
    files = {}
    for f in sorted(path.rglob('*')):
        if f.is_symlink():
            raise ValueError('Immutable source contains symbolic link: '+str(f))
        if f.is_file() and '__pycache__' not in f.parts and '.git' not in f.parts:
            files[f.relative_to(path).as_posix()] = sha(f)
    return canonical_sha256(files)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def last_json(raw):
    for line in reversed(raw.strip().splitlines()):
        try:
            return json.loads(line)
        except ValueError:
            pass
    raise ValueError('CLI did not return JSON')


def command(argv, *, env=None, cwd=None, timeout=180):
    proc = subprocess.run([str(x) for x in argv], env=env, cwd=cwd,
                          text=True, capture_output=True, timeout=timeout)
    if proc.returncode:
        # Never print stderr wholesale: CLI errors could echo connection config.
        raise RuntimeError(f'Command failed ({proc.returncode}): {Path(str(argv[0])).name} {str(argv[1])[:80]}')
    return proc.stdout


def api(root, method, route, body=None):
    lock = json.loads((root / 'server.lock').read_text())
    token = (root / 'api-token').read_text().strip()
    headers = {'Authorization': 'Bearer ' + token}
    payload = None
    if body is not None:
        headers['Content-Type'] = 'application/json'
        payload = json.dumps(body).encode()
    request = urllib.request.Request(f'http://localhost:{lock["port"]}{route}',
                                     data=payload, headers=headers, method=method)
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


class NativeRuntime:
    def __init__(self, runtime, root, logs):
        self.root, self.logs = Path(root), Path(logs)
        self.node = Path(runtime) / 'node/bin/node'
        self.cli = Path(runtime) / 'npm/lib/node_modules/@prismshadow/penguin-cli/dist/penguin.js'
        self.env = dict(os.environ)
        for key in ('PENGUIN_API_URL', 'PENGUIN_SESSION_ID', 'PENGUIN_AGENT_ID',
                    'PENGUIN_API_TOKEN', 'PENGUIN_PROFILE'):
            self.env.pop(key, None)
        self.env.update(PENGUIN_HOME=str(self.root), PENGUIN_PROJECT_ID=PROJECT,
                        HOST='127.0.0.1', PORT='0',
                        PATH=str(self.node.parent) + ':' + self.env.get('PATH', ''))
        self.server = None
        self.stream = None

    def cli_call(self, *args, timeout=180):
        return command([self.node, self.cli, *args], env=self.env,
                       cwd=self.root, timeout=timeout)

    def run_json(self,*args,timeout):
        # A normal max-turn budget stop exits 1. Preserve its structured
        # outcome and let artifact/trace checks decide scientific completion.
        proc=subprocess.run([str(self.node),str(self.cli),*map(str,args)],env=self.env,
                            cwd=self.root,text=True,capture_output=True,timeout=timeout)
        try:outcome=last_json(proc.stdout)
        except ValueError:outcome={'status':'unparsed_cli_exit'}
        outcome['cli_exit_code']=proc.returncode
        return outcome

    def start(self):
        self.logs.mkdir(parents=True, exist_ok=True)
        self.stream = (self.logs/'server.log').open('a')
        os.chmod(self.logs/'server.log', 0o600)
        self.server = subprocess.Popen([str(self.node),str(self.cli),'server'],
                                       env=self.env, cwd=self.root,
                                       stdout=self.stream, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        for _ in range(120):
            if self.server.poll() is not None:
                raise RuntimeError('Isolated Penguin server exited during startup')
            try:
                api(self.root,'GET',f'/api/projects/{PROJECT}/usage')
                return
            except (OSError, ValueError, KeyError):
                time.sleep(.5)
        raise TimeoutError('Isolated project failed to become ready')

    def stop(self):
        if self.server is None:
            return
        try:
            self.cli_call('server','stop','--root',str(self.root), timeout=60)
        finally:
            try:
                self.server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.server.terminate()
                self.server.wait(timeout=20)
            if self.stream:
                self.stream.close()


def write_private_model(root, args):
    sys.path.insert(0,str(args.adapter_dir))
    from penguin_agent import host_config
    from penguin_agent.agent import render_project_config
    provider,model=args.model.split('/',1)
    entry,sources=host_config.read_model(provider, model, root=str(args.host_config_root), project=PROJECT)
    entry,shape=host_config.container_entry(entry,sources['host_config'],args.cli_version)
    project=root/'projects'/PROJECT
    project.mkdir(parents=True,exist_ok=True)
    if not (root/PROJECT).exists():
        (root/PROJECT).symlink_to(Path('projects')/PROJECT, target_is_directory=True)
    p=project/'.project_config.toml'
    if not p.exists():p.write_text(render_project_config(entry,shape))
    p.chmod(0o600)
    return entry['api_key']


def redact(root, key):
    # Keep private model configuration for recoverable sessions. Scrub logs only.
    needle=key.encode()
    for p in Path(root).rglob('*'):
        if p.is_file() and p.suffix in ('.json','.jsonl','.log','.txt','.stderr'):
            raw=p.read_bytes()
            if needle in raw:
                p.write_bytes(raw.replace(needle,b'[REDACTED]'))


def select_tasks(args):
    manifest=json.loads((args.data_repo/'splits/rep35_no_split.json').read_text())
    # The canonical manifest structure is checked explicitly, not inferred by count.
    if args.tasks:
        tasks=args.tasks
    else:
        tasks=[]
        def walk(x):
            if isinstance(x,str) and x.startswith('level') and (args.data_repo/'canonical_tasks'/x/'task.toml').is_file():
                tasks.append(x)
            elif isinstance(x,dict):
                for v in x.values():walk(v)
            elif isinstance(x,list):
                for v in x:walk(v)
        walk(manifest)
        tasks=list(dict.fromkeys(tasks))
        if len(tasks)!=35:
            raise ValueError('Official representative manifest must resolve exactly 35 tasks')
    if len(set(tasks))!=len(tasks):raise ValueError('Duplicate task IDs')
    for task in tasks:
        if '/' in task or not (args.data_repo/'canonical_tasks'/task/'task.toml').is_file():
            raise ValueError('Unknown task '+task)
    return tasks


def build_protocol(args):
    gpu=command(['nvidia-smi','--query-gpu=name,uuid,driver_version','--format=csv,noheader']).strip()
    image=command(['docker','image','inspect',args.verifier_image,'--format','{{.Id}}']).strip()
    checker_output=command(['docker','run','--rm','--network','none','--entrypoint','sha256sum',
                            args.verifier_image,'/opt/kernelbench/repo/src/kernelbench/kernel_static_checker.py'])
    checker_sha=checker_output.split()[0] if checker_output.split() else ''
    if checker_sha != sha(HERE/'kernel_static_checker.py'):
        raise RuntimeError('Verifier image does not contain the pinned static checker fix')
    source_commit=command(['git','-C',args.data_repo,'rev-parse','HEAD']).strip()
    code={f.name:sha(f) for f in HERE.glob('*.py') if not f.name.startswith('test_')}
    code['target_runner']=sha(args.legacy_runner_dir/'run_rsi_kernelbench.py')
    return dict(method='skillopt', rounds=args.rounds,
                outer=dict(model=args.model,thinking=args.thinking,budget=dict(max_turns=args.outer_turns,timeout_seconds=args.outer_timeout)),
                target=dict(model=args.model,thinking=args.thinking,budget=dict(
                    max_turns=args.target_turns,timeout=args.target_timeout,
                    lifecycle_grace_seconds=480,
                    finalization='no new submissions after target Agent ends; retain an admitted measured source only',
                    candidate_submissions=dict(total=10,stage_limits=dict(initial=3,rollout=4,selection=3),
                        unit='registered immutable candidate submission and unified feedback',
                        failed_submissions_count=True,independent_duplicate_submissions_count=True,
                        unsubmitted_drafts_are_not_counted=True))),
                toolkit=dict(package='@penguinharness/skillopt-rsi-toolkit',version='0.2.19-rc.1',sha256=sha(args.toolkit_tar),
                             installed_tree_sha256=tree_sha(args.toolkit_dir)),
                penguin_cli_version=args.cli_version, cli_bundle_sha256=sha(args.install_bundle),
                adapter_tree_sha256=tree_sha(args.adapter_dir/'penguin_agent'),
                effective_target_adapter_sha256=tree_sha(args.adapter_dir/'penguin_agent'),
                code_sha256=canonical_sha256(code), gpu=dict(model=gpu.split(',')[0],identity=gpu,image=image),
                verifier=dict(sha256=canonical_sha256({'image':image,'task_source_commit':source_commit,
                                                       'static_checker_sha256':checker_sha}),
                              image_tag=args.verifier_image,static_checker_sha256=checker_sha,
                              development_cli_sha256=sha(args.data_repo/'harbor_kit/kb_eval_cli.py'),
                              settings=dict(correctness_seeds=[1001,1002,1003,1004,1005],gpu_exclusive=True,compose_sha256=sha(args.data_repo/'docker/gpu-compose.yaml'))),
                initial_state=dict(outer_sha256=canonical_sha256(OUTER_READER),target_sha256=canonical_sha256({'AGENTS.md':hashlib.sha256(TARGET_READER.encode()).hexdigest(),'skills/kernelbench-optimization/SKILL.md':hashlib.sha256(BASE_SKILL.encode()).hexdigest()})),
                source_commit=source_commit, seed_scope='task identity and ordering; no provider seed override; verifier seeds fixed',
                protocol='native_single_task_online_candidate10_v7_brokered_gpu_no_transfer',
                execution_boundary='broker_seccomp_v1',
                optimization_reward='correct_speedup_v1',
                mechanical_exports='controller-owned history and accepted Skill after sealed bounded native patch and all measurements',
                rollout_policy='initial selection, one fresh learning rollout, one candidate selection per epoch; no-op candidate reuses initial selection',
                selection_rule='strict improvement of correct verified speedup_eager; rejected kernels score zero; ties retain parent')


def training_request(args, episode, slug):
    bridge=f'{sys.executable} {HERE/"target_bridge.py"} evaluate --episode {episode/"episode-request.json"}'
    patch=f'{sys.executable} {HERE/"skill_patch.py"} apply --episode {episode/"episode-request.json"}'
    work=episode/'workspace'
    return dict(protocol='single-task online; no train/test split; no cross-question state',
                task=slug, train_tasks=[slug],selection_tasks=[slug],selection_source='train_all',
                epochs=args.rounds,rollout_batch_size=1,reflection_minibatch=1,analyst_refinement_passes=1,
                target_model=args.model,optimizer_model=args.model,thinking=args.thinking,
                candidate_submission_budget=dict(total=10,initial=3,rollout=4,selection=3,
                    note='This limits registered kernel submissions, not optimizer turns or unsubmitted drafts. Target stages use the common submit gate. No quota borrowing or extra retries.'),
        acceptance='reward is verified speedup_eager for correct kernels and zero for rejected kernels; no upper cap; strict improvement over initial accepts the candidate; ties retain parent',
                initial_skill=str(work/'initial_SKILL.md'),
                execution_note='Each target evaluation may take several minutes. Use the longest supported tool wait and avoid rapid polling. The outer interaction cap is 80; it is separate from one SkillOpt update and the ten submitted kernels.',
                steps=[
                    'Read the installed official skillopt-rsi-toolkit SKILL.md and references/training.md.',
                    f'Evaluate the fixed initial Skill: {bridge} --kind initial --round 0 --skill {work/"initial_SKILL.md"}',
                    f'Collect the learning rollout using that same Skill: {bridge} --kind rollout --round 1 --skill {work/"initial_SKILL.md"}',
                    'Read returned trajectory evidence and actual evaluator feedback. Reflect on failures/successes, propose localized add/delete/replace edits, merge and rank them. Save reflection.json with supporting evidence and edits. For one fast step the official edit budget is at most 4 operations; preserve the protected slow block.',
                    'Write patch-operations.json as an ordered JSON list of at most 4 localized edits. Every version change also counts. replace: {"op":"replace","old_text":"unique old text","new_text":"new text"}; delete: {"op":"delete","old_text":"unique old text"}; add: {"op":"add","anchor":"unique existing text","position":"before or after","text":"inserted text"}. No useful edits means an empty list. Save your actual analysis, evidence, merge and ranking in reflection.json.',
                    f'Apply the mechanical patch once: {patch} --operations {work/"patch-operations.json"} --reflection {work/"reflection.json"} --candidate {work/"candidate_SKILL.md"}. Do not write candidate_SKILL.md yourself or generate kernel answers. The tool verifies the bounded patch and protected slow section; it does not choose edits for you.',
                    f'Evaluate the candidate once: {bridge} --kind selection --round 1 --skill {work/"candidate_SKILL.md"}',
                    'Read the returned strict acceptance decision and end the Task. The controller will mechanically export learning-history.json and the measured accepted best_SKILL.md from sealed measurements and the patch receipt after your Task ends; do not manually copy scores or protocol fingerprints. Keep your native reflection and patch evidence. There is no held-out test and no later question in this Session.'
                ],
                forbidden='Do not inspect other task results, run direct model HTTP calls, edit evaluator/source/configuration, repeat completed measurements, or fabricate scores. Only use the bridge for GPU execution.')


def run_episode(args, config, protocol_id, slug, destination):
    source_sha=tree_sha(args.data_repo/'canonical_tasks'/slug)
    task_id=task_fingerprint(protocol_id,slug,source_sha,args.seed)
    episode=destination/'episodes'/task_id
    result_path=episode/'result.json'
    cached=load_reusable_result(result_path,protocol_id,task_id,expected_rounds=args.rounds)
    if cached:
        checked=collect_episode(episode,cached)
        if checked['status']=='completed':
            print(json.dumps({'task':slug,'status':'reused','result':str(result_path)}),flush=True)
            return checked
        raise RuntimeError('Cached episode failed artifact verification: '+str(episode))
    if episode.exists():
        if args.resume:
            return resume_episode(args,config,protocol_id,task_id,episode)
        raise RuntimeError(f'Incomplete episode retained at {episode}; collect/recover it before launching another paid attempt')
    work=episode/'workspace'
    work.mkdir(parents=True)
    runtime_root=episode/'private-runtime'
    runtime_root.mkdir(mode=0o700)
    base=episode/'target-base'
    (base/'skills/kernelbench-optimization').mkdir(parents=True)
    (base/'AGENTS.md').write_text(TARGET_READER)
    (base/'skills/kernelbench-optimization/SKILL.md').write_text(BASE_SKILL)
    (work/'initial_SKILL.md').write_text(BASE_SKILL)
    (work/'task.md').write_text((args.data_repo/'canonical_tasks'/slug/'instruction.md').read_text())
    request=dict(schema='kernelbench.native-episode-request/v1',protocol_config=config,task_slug=slug,
                 task_source_sha256=source_sha,seed=args.seed,data_repo=str(args.data_repo),
                 legacy_runner_dir=str(args.legacy_runner_dir),harbor_bin=str(args.harbor_bin),
                 install_bundle=str(args.install_bundle),adapter_dir=str(args.adapter_dir),
                 host_config_root=str(args.host_config_root),project_id=PROJECT,
                 workspace_dir=str(work),output_dir=str(episode/'target'),target_base_state=str(base),
                 gpu_lock_file=str(args.output_dir/'native-gpu0.lock'),gpu_id='0')
    write_result_atomic(episode/'episode-request.json',request)
    write_result_atomic(work/'training-request.json',training_request(args,episode,slug))
    result=dict(schema=RESULT_SCHEMA,protocol_fingerprint=protocol_id,task_fingerprint=task_id,
                task_slug=slug,planned_rounds=args.rounds,status='running',rounds=[],
                costs={'outer':{'cost_usd':None,'complete':False},'target':{'cost_usd':None,'complete':False}},
                started_at_utc=now(),isolation=dict(new_runtime_root=str(runtime_root),new_workspace=str(work),target_state_sha256=tree_sha(base)))
    write_result_atomic(result_path,result)
    key=write_private_model(runtime_root,args)
    native=NativeRuntime(args.runtime,runtime_root,episode/'outer-logs')
    active_start=time.monotonic()
    try:
        native.start()
        install=last_json(native.cli_call('plugin','install',str(args.toolkit_dir),'--project-id',PROJECT,'--json'))
        write_result_atomic(episode/'plugin-install.json',install)
        create=last_json(native.cli_call('agent','create','--agent-id',AGENT,'--no-default-plugins',
                                        '--plugins','software-development,skillopt-rsi-toolkit','--project-id',PROJECT,'--json'))
        write_result_atomic(episode/'agent-create.json',create)
        state=runtime_root/'projects'/PROJECT/'agents'/AGENT/'agent_state'
        (state/'AGENTS.md').write_text(OUTER_READER)
        shutil.copyfile(work/'training-request.json',state/'training-request.json')
        route=f'/api/projects/{PROJECT}/agents/{AGENT}/config'
        settings=api(runtime_root,'PUT',route,{'config':{'maxTurns':args.outer_turns,
                     'model':{'thinkingLevel':args.thinking},'memory':{'enabled':False},
                     'hooks':{'enabled':False},'schedules':{'enabled':False},'skills':{'enabled':True}}})
        readback=api(runtime_root,'GET',route)
        actual=readback.get('config',{})
        if (actual.get('maxTurns')!=args.outer_turns or
                actual.get('model',{}).get('thinkingLevel')!=args.thinking or
                actual.get('memory',{}).get('enabled') is not False):
            raise RuntimeError('Native outer budget/thinking/isolation settings were not applied')
        write_result_atomic(episode/'outer-config-readback.json',readback)
        provider,model=args.model.split('/',1)
        prompt='Execute the complete single-question online SkillOpt experiment in training-request.json in this Workspace. Read the official installed SkillOpt Toolkit and its training reference before running it. This is one independent episode; all requested details are provided. Finish every declared step and save the requested history.'
        outcome=native.run_json('run','--message',prompt,'--project-id',PROJECT,'--agent-id',AGENT,
                              '--workspace',str(work),'--provider',provider,'--model-id',model,
                              '--thinking',args.thinking,'--approve','allow-all','--timeout',str(args.outer_timeout)+'s',
                              '--title',slug+' independent SkillOpt','--json',timeout=args.outer_timeout+120)
        write_result_atomic(episode/'outer-outcome.json',outcome)
        if outcome.get('status')=='running' and outcome.get('sessionId'):
            api(runtime_root,'POST',f'/api/sessions/{outcome["sessionId"]}/abort')
            raise RuntimeError('Outer time budget reached; partial episode retained')
        usage=last_json(native.cli_call('cost','--by','session','--days','7','--project-id',PROJECT,'--json'))
        write_result_atomic(episode/'outer-usage.json',usage)
        result['outer_session_id']=outcome.get('sessionId')
        result['outer_native_status']=outcome.get('status')
        # Certify only after shutdown/redaction, so sealed traces cannot change
        # as a side effect of normal runtime cleanup.
    except Exception as exc:
        result['status']='incomplete'
        result['error']=type(exc).__name__+': '+str(exc)[:500]
        try:
            usage=last_json(native.cli_call('cost','--by','session','--days','7','--project-id',PROJECT,'--json'))
            write_result_atomic(episode/'outer-usage.json',usage)
        except Exception:
            pass
    finally:
        try:
            native.stop()
        except Exception as exc:
            result['shutdown_error']=type(exc).__name__
            result['status']='incomplete'
        redact(episode,key)
        result['outer_active_seconds']=time.monotonic()-active_start
        result['finished_at_utc']=now()
        try:
            result=collect_episode(episode,result,allow_complete=not result.get('shutdown_error'))
        except Exception as exc:
            result['status']='incomplete'
            result['collection_error']=type(exc).__name__+': '+str(exc)[:500]
        write_result_atomic(result_path,result)
    print(json.dumps({'task':slug,'status':result['status'],'result':str(result_path),'error':result.get('error')}),flush=True)
    return result


def revalidate_candidate_budgets(episode, complete, result):
    """Audit submitted sources again before accepting completion or reuse."""
    from target_bridge import load_request, candidate_budget_evidence
    from skill_patch import verify_receipt
    request = load_request(Path(episode)/'episode-request.json')
    if (request['_protocol_fingerprint'] != result['protocol_fingerprint'] or
            request['_task_fingerprint'] != result['task_fingerprint']):
        raise ValueError('Episode budget identity differs from result')
    used = 0
    for kind, measured in complete.items():
        reuse = measured.get('reused_from')
        checked = candidate_budget_evidence(measured, request, 'initial' if reuse else kind)
        saved = measured.get('candidate_budget', {})
        if reuse:
            receipt = verify_receipt(Path(episode)/'episode-request.json')
            if not (kind == 'selection' and reuse == 'initial-r00' and
                    receipt['unchanged'] and saved.get('used') == 0):
                raise ValueError('Invalid zero-submission selection reuse')
        elif any(saved.get(key) != checked.get(key) for key in
                 ('used','limit','manifest_sha256','ledger_sha256','final_source_sha256')):
            raise ValueError('Sealed candidate budget changed: '+kind)
        used += saved['used']
    if used > 10:
        raise ValueError('Episode candidate budget exceeds ten submissions')
    return {'complete':set(complete)=={'initial','rollout','selection'},
            'limit':10,'used':used,'stage_limits':{'initial':3,'rollout':4,'selection':3}}


def collect_episode(episode, result, allow_complete=True):
    """Certify completion from native traces and immutable evaluator journals."""
    episode=Path(episode)
    measured=[]
    problems=[]
    for p in sorted((episode/'target/measured').glob('*.json')):
        m=json.loads(p.read_text())
        if m.get('status')=='completed':
            jp=episode/'target/journals'/p.name
            j=json.loads(jp.read_text()) if jp.is_file() else {}
            if (j.get('status')!='completed' or j.get('measured_sha256')!=sha(p) or
                    m.get('protocol_fingerprint')!=result['protocol_fingerprint'] or
                    m.get('task_fingerprint')!=result['task_fingerprint']):
                problems.append('Measurement journal/fingerprint mismatch: '+p.name)
                m={**m,'status':'invalid'}
            else:
                for key,digest in m.get('raw_sha256',{}).items():
                    raw=Path(m['raw_paths'][key])
                    if not raw.is_file() or sha(raw)!=digest:
                        problems.append('Verifier artifact changed: '+p.name+':'+key)
                        m={**m,'status':'invalid'}
        measured.append(m)
    result['measurements']=measured
    result['measurement_files']=[str(p) for p in sorted((episode/'target/measured').glob('*.json'))]
    complete={m['kind']:m for m in measured if m.get('status')=='completed'}
    try:
        result['candidate_budget']=revalidate_candidate_budgets(episode,complete,result)
    except Exception as exc:
        result['candidate_budget']={'complete':False,'limit':10,'used':None}
        problems.append('Candidate budget validation failed: '+str(exc))
    result['rounds']=[]
    for index,kinds in ((0,['initial']),(1,['rollout','selection'])):
        candidates=[complete[k] for k in kinds if k in complete]
        result['rounds'].append({'round':index,'status':'completed' if len(candidates)==len(kinds) else 'incomplete',
                                 'candidates':candidates})
    costs=[m.get('target_cost',{}) for m in measured]
    values=[c['cost_usd'] for c in costs if c.get('cost_usd') is not None]
    result['costs']['target']={'cost_usd':math.fsum(values) if values else None,
                               'complete':len(costs)==3 and all(c.get('complete') is True for c in costs)}
    up=episode/'outer-usage.json'
    result['costs']['outer']=normalize_usage(json.loads(up.read_text()) if up.is_file() else {})
    audit=audit_thinking(episode/'private-runtime',expected='max')
    result['outer_thinking_audit']=audit
    terminal=audit_terminal(episode/'private-runtime')
    result['outer_terminal_audit']=terminal
    expected_session=result.get('outer_session_id')
    terminal_session=terminal.get('session_id')
    terminal_valid=(terminal.get('status') in ('completed','max_turns') and
                    isinstance(terminal_session,str) and bool(terminal_session))
    if not terminal_valid:
        problems.append('Latest outer native Task has no confirmed terminal state and Session')
    elif expected_session and terminal_session!=expected_session:
        terminal_valid=False
        problems.append('Native terminal evidence belongs to a different outer Session')
    if terminal_valid:
        result['outer_native_status']=terminal['status']
        result['outer_budget_exhausted']=terminal['status']=='max_turns'
        result['outer_session_id']=terminal_session
    else:
        # Never let a stale CLI/cached status certify a newer unfinished Task,
        # a timeout, or the terminal state of an unrelated child Session.
        result['outer_native_status']='unknown'
        result['outer_budget_exhausted']=False
    result['official_toolkit_read_audit']=audit_toolkit_reads(episode/'private-runtime')
    if not result['official_toolkit_read_audit']['passed']:
        problems.append('Official SkillOpt Toolkit/training reads not evidenced by native tools')
    if not audit.get('passed'):problems.append('Outer request traces do not certify max thinking')
    result['iteration_curve']=[{'round':m['round'],'kind':m['kind'],
                               'measured_reward':m['reward'],'retained_skill_reward':m['accepted_reward_after'],
                               'correctness':m['correctness'],'speedup_eager':m['speedup_eager']}
                              for k in ('initial','rollout','selection') if (m:=complete.get(k))]
    for k,m in complete.items():
        if not m.get('target_thinking_audit',{}).get('passed'):
            problems.append('Target request traces do not certify max: '+k)
    best=select_best_correct(complete.values())
    if best:
        source=Path(best['candidate_source_path']) if best.get('candidate_source_path') else None
        if source is None or not source.is_file() or sha(source)!=best.get('candidate_source_sha256'):
            problems.append('Best correct kernel source is missing or changed')
        else:
            artifact=episode/'best_correct_model_new.py'
            shutil.copyfile(source,artifact)
            result['best_correct_kernel']={'candidate_id':best['candidate_id'],'path':str(artifact),
                                          'sha256':sha(artifact),'speedup_eager':best['speedup_eager'],
                                          'kernel_ms':best['kernel_ms']}
    else:
        result['best_correct_kernel']=None
    if allow_complete and not problems and set(complete)=={'initial','rollout','selection'}:
        try:
            manifest=export_episode(episode,result)
            result['controller_export_manifest']=manifest
        except Exception as exc:
            problems.append('Controller export certification failed: '+str(exc))
    for name in ('reflection.json','learning-history.json'):
        path=episode/'workspace'/name
        try:
            content=json.loads(path.read_text())
            if not isinstance(content,(dict,list)) or not content:raise ValueError('empty')
        except (OSError,ValueError):
            problems.append('Missing native optimizer artifact: '+name)
    selection=complete.get('selection')
    exported=episode/'workspace/best_SKILL.md'
    if selection:
        if not exported.is_file() or sha(exported)!=selection['accepted_skill_sha256']:
            problems.append('Exported Skill differs from measured acceptance decision')
        result['accepted_checkpoint']={k:selection[k] for k in ('accepted_reward_after','accepted_skill_sha256','accepted_skill_path')}
    if set(complete)!={'initial','rollout','selection'}:
        problems.append('Not all three declared target measurements are complete')
    result['completion_problems']=problems
    result['status']='completed' if allow_complete and not problems else 'incomplete'
    return result


def resume_episode(args,config,protocol_id,task_id,episode):
    """Continue the same question, never reset its cumulative paid budget."""
    from resume_support import recovery_budget
    result=json.loads((episode/'result.json').read_text())
    if result.get('protocol_fingerprint')!=protocol_id or result.get('task_fingerprint')!=task_id:
        raise RuntimeError('Interrupted episode configuration does not match')
    result=collect_episode(episode,result)
    if result['status']=='completed':
        write_result_atomic(episode/'result.json',result)
        return result
    budget=recovery_budget(episode,args.outer_turns,args.outer_timeout)
    root=episode/'private-runtime'
    key=write_private_model(root,args)
    native=NativeRuntime(args.runtime,root,episode/'outer-logs')
    active_start=time.monotonic()
    before=result.get('outer_active_seconds',0)
    try:
        native.start()
        session=budget['session_id']
        # A running Task must be reattached/aborted by the operator. Do not
        # create a second Task in the same Session while a first is active.
        session_info=api(root,'GET',f'/api/sessions/{session}')
        if session_info.get('status')=='running' or session_info.get('session',{}).get('status')=='running':
            raise RuntimeError('Original native Session is still running; refusing another Task')
        route=f'/api/projects/{PROJECT}/agents/{AGENT}/config'
        api(root,'PUT',route,{'config':{'maxTurns':budget['remaining_turns']}})
        prompt=('Resume this same single-question experiment from its saved state. '
                'Read training-request.json and your existing feedback/history. '
                'Completed target bridge slots are immutable and idempotent; reuse them. '
                'Finish only missing work, without changing the declared protocol or budgets.')
        outcome=native.run_json('run','--session',session,'--message',prompt,
                              '--project-id',PROJECT,'--thinking',args.thinking,'--approve','allow-all',
                              '--timeout',str(budget['remaining_seconds'])+'s','--json',
                              timeout=budget['remaining_seconds']+120)
        write_result_atomic(episode/'outer-outcome.json',outcome)
        result['outer_session_id']=outcome.get('sessionId',session)
        result['outer_native_status']=outcome.get('status')
        if outcome.get('status')=='running':
            api(root,'POST',f'/api/sessions/{session}/abort')
            raise RuntimeError('Remaining original outer budget exhausted')
        usage=last_json(native.cli_call('cost','--by','session','--days','7','--project-id',PROJECT,'--json'))
        write_result_atomic(episode/'outer-usage.json',usage)
    except Exception as exc:
        result['error']=type(exc).__name__+': '+str(exc)[:500]
        try:
            usage=last_json(native.cli_call('cost','--by','session','--days','7','--project-id',PROJECT,'--json'))
            write_result_atomic(episode/'outer-usage.json',usage)
        except Exception:pass
    finally:
        try:native.stop()
        except Exception as exc:
            result['status']='incomplete';result['shutdown_error']=type(exc).__name__
        redact(episode,key)
        result['outer_active_seconds']=before+time.monotonic()-active_start
        result.setdefault('resume_events',[]).append({'at':now(),'budget':budget})
        result['finished_at_utc']=now()
        try:
            result=collect_episode(episode,result,allow_complete=not result.get('shutdown_error'))
        except Exception as exc:
            result['status']='incomplete'
            result['collection_error']=type(exc).__name__+': '+str(exc)[:500]
        write_result_atomic(episode/'result.json',result)
    return result


def parser():
    root=HERE.parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-repo',type=Path,default=root)
    p.add_argument('--runtime',type=Path,required=True,help='Penguin runtime containing node/bin/node and npm/lib/node_modules' )
    p.add_argument('--legacy-runner-dir',type=Path,default=HERE.parent)
    p.add_argument('--harbor-bin',type=Path,default=Path(shutil.which('harbor') or (Path(sys.executable).parent/'harbor')))
    p.add_argument('--adapter-dir',type=Path,required=True,help='Shared penguin-harness-benchmark/agents directory')
    p.add_argument('--host-config-root',type=Path,default=Path.home()/'.penguin/data')
    p.add_argument('--install-bundle',type=Path,required=True,help='Offline Penguin CLI Linux x64 bundle')
    p.add_argument('--toolkit-tar',type=Path,required=True,help='Official SkillOpt 0.2.19-rc.1 package archive')
    p.add_argument('--toolkit-dir',type=Path,required=True,help='Extracted official SkillOpt package directory')
    p.add_argument('--output-dir',type=Path,default=root/'jobs/native-skillopt-v7')
    p.add_argument('--cli-version',default='0.2.20')
    p.add_argument('--model',default='penguin-go/deepseek-flash')
    p.add_argument('--thinking',choices=['max'],default='max')
    p.add_argument('--verifier-image',default='kernelbench-harbor:cuda12.4-a100')
    p.add_argument('--rounds',type=int,choices=[1],default=1)
    p.add_argument('--outer-turns',type=int,default=80)
    p.add_argument('--outer-timeout',type=int,default=2700)
    p.add_argument('--target-turns',type=int,default=8)
    p.add_argument('--target-timeout',default='5m')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--tasks',nargs='+')
    p.add_argument('--execute',action='store_true',help='Launch paid native Agent calls; default only validates and writes the plan')
    p.add_argument('--resume',action='store_true',help='Resume an interrupted native Session using only its remaining original budget')
    return p


def main():
    args=parser().parse_args()
    os.umask(0o077)
    tasks=select_tasks(args)
    config=build_protocol(args)
    protocol_id=protocol_fingerprint(config)
    destination=args.output_dir/protocol_id
    destination.mkdir(parents=True,exist_ok=True)
    write_result_atomic(destination/'protocol.json',config)
    write_result_atomic(destination/'launch-plan.json',{'protocol_fingerprint':protocol_id,'tasks':tasks,'execution_requested':args.execute})
    print(json.dumps({'protocol_fingerprint':protocol_id,'tasks':len(tasks),'destination':str(destination),'execute':args.execute}),flush=True)
    if not args.execute:return 0
    # The previous shared-Skill run is intentionally suspended. Refuse a
    # concurrent GPU workload, even if its scheduler uses another lock file.
    compute=command(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
    if compute:
        raise RuntimeError('GPU compute process is active; native verifier requires an idle exclusive GPU')
    records=[]
    for task in tasks:
        record=run_episode(args,config,protocol_id,task,destination)
        records.append(record)
        summary=summarize_results(records)
        summary.update(planned_tasks=tasks,pending_tasks=tasks[len(records):],
                       planned_task_count=len(tasks),
                       metric_scope='best correct observed kernel per completed independent task',
                       iteration_curve_scope='best observed kernels through each round; retained Skill rewards are in per-task iteration_curve')
        write_result_atomic(destination/'summary.json',summary)
        if record['status']!='completed':
            return 1
    return 0


if __name__=='__main__':
    raise SystemExit(main())
