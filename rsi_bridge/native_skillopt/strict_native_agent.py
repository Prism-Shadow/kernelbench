"""CPU-only target process tree and a separately privileged metered GPU broker."""
from __future__ import annotations
import json
from pathlib import Path
import shlex
import tempfile

from penguin_agent import PenguinAgent
from isolated_native_agent import (IsolatedNativeAgent, _load_seed_from_environment,
                                  _last_json, _capture_command, _fail_closed_command)

ROOT = '/opt/kb-budget'
GUARD = ROOT + '/gpu_guard.py'
LEDGER = ROOT + '/ledger'
CONFIG = ROOT + '/config.json'
BROKER = ROOT + '/evaluation_broker.py'
SOLVER_UID = 2001
WORKER_UID = 2002


class StrictNativeAgent(IsolatedNativeAgent):
    async def _checked_root(self, environment, *, command, timeout_sec=None):
        outcome = await self.exec_as_root(environment, command=command, timeout_sec=timeout_sec)
        if outcome.return_code != 0:
            raise RuntimeError('Strict boundary controller command failed: rc=' + str(outcome.return_code))
        return outcome

    async def exec_as_agent(self, environment, command, env=None, cwd=None, timeout_sec=None):
        if not getattr(self, '_strict_ready', False):
            raise RuntimeError('CPU-only target boundary has not been installed')
        wrapped = f'python3 -I {GUARD} solver -- /bin/bash -c {shlex.quote(command)}'
        return await self._exec(environment, wrapped, user='root', env=env,
                                cwd=cwd, timeout_sec=timeout_sec)

    async def install(self, environment):
        seed_path, config = _load_seed_from_environment()
        # UID-separated processes are per ephemeral Harbor container, not host users.
        await self._checked_root(environment, command=f'''set -eu
! getent passwd {SOLVER_UID}
! getent passwd {WORKER_UID}
useradd -u {SOLVER_UID} -m -s /bin/bash kbsolver
useradd -u {WORKER_UID} -m -s /bin/bash kbworker
mkdir -p {ROOT} {LEDGER} /logs/agent
chmod 0755 {ROOT} {LEDGER}
chown root:root /workspace /workspace/model.py
chmod 1777 /workspace
chmod 0444 /workspace/model.py
chown {SOLVER_UID}:{SOLVER_UID} /logs/agent
''')
        for name in ('gpu_guard.py', 'evaluation_broker.py', 'candidate_budget.py'):
            await environment.upload_file(Path(__file__).with_name(name), ROOT + '/' + name)
        await self._checked_root(environment, command=f'chown -R root:root {ROOT} && chmod 0555 {ROOT}/*.py')
        self._strict_ready = True
        await PenguinAgent.install(self, environment)
        # Shared adapter is installed as the solver UID; its server and tool children
        # inherit the same syscall filter from exec_as_agent above.
        effective = {**config, 'worker_prefix': ['python3', '-I', GUARD, 'worker', '--']}
        effective['eval_args'] = {**config['eval_args'], 'build_dir':'/home/kbworker/build'}
        with tempfile.TemporaryDirectory(prefix='strict-budget-') as directory:
            seed = Path(directory)/'config.json'
            seed.write_text(json.dumps(effective))
            await environment.upload_file(seed, CONFIG)
        await self._checked_root(environment, command=f'''set -eu
chmod 0444 {CONFIG}
python3 /opt/kernelbench/kb_eval_cli.py info > {ROOT}/info.json
chmod 0444 {ROOT}/info.json
chown {WORKER_UID}:{WORKER_UID} /tmp/kernelbench_gpu.lock
printf '#!/bin/sh\\nexec python3 {BROKER} "$@"\\n' > {ROOT}/kb-eval
chmod 0555 {ROOT}/kb-eval
rm -f /usr/local/bin/kb-eval
ln -s {ROOT}/kb-eval /usr/local/bin/kb-eval
nohup python3 {BROKER} serve > {ROOT}/broker.log 2>&1 < /dev/null &
echo $! > {ROOT}/broker.pid
''', timeout_sec=180)
        # Polling the socket is local setup only, not a model/GPU invocation.
        await self._checked_root(environment, command=f'''python3 - <<'CHECK'
import pathlib, time
p=pathlib.Path('{ROOT}/submit.sock')
for _ in range(100):
    if p.is_socket(): break
    time.sleep(0.1)
else: raise RuntimeError('Evaluation broker did not start')
CHECK''', timeout_sec=15)
        preflight = await self.exec_as_agent(environment, command='kb-eval status', timeout_sec=30)
        status = _last_json(preflight.stdout)
        if status.get('used') != 0 or status.get('remaining') != config['limit']:
            raise RuntimeError('Invalid durable zero-use budget evidence')
        # Fail closed before any model request if the process can reach CUDA.
        probe = await self.exec_as_agent(environment, command="python3 -c 'import os,torch; assert os.getuid()==2001; assert not torch.cuda.is_available()'", timeout_sec=30)
        if probe.return_code != 0:
            raise RuntimeError('Solver GPU-denial preflight failed')
        self._candidate_budget_config = config
        self._candidate_budget_ready = True

    async def run(self, instruction, environment, context):
        note = ("GPU access from your shell and all child processes is disabled. "
                "Do not write tuning scripts, benchmark/timing loops, dynamic parameter searches, or use triton.autotune. Each submission must implement one fixed strategy; shape-based dispatch is allowed. "
                "Write a complete candidate and run kb-eval submit /workspace/model_new.py "
                "in the same tool call, within your first four model requests. "
                "Only the broker can evaluate code; every submitted source uses one slot, including failures. "
                "kb-eval info returns cached hardware/reference information.\n\n")
        await super().run(note + instruction, environment, context)

    async def _finalize_budget(self, environment):
        # Kill leftover solver descendants, close admission, and allow an already
        # reserved evaluator to finish. No post-task candidate is admitted.
        await self._checked_root(environment, command=f'touch {ROOT}/closed; pkill -KILL -u {SOLVER_UID} || true', timeout_sec=30)
        outcome = await self._checked_root(environment, command=(
            f'python3 {ROOT}/candidate_budget.py --config {CONFIG} --ledger {LEDGER} '
            'finalize /workspace/model_new.py --no-submit'), timeout_sec=210)
        result = _last_json(outcome.stdout)
        if result.get('status') != 'completed' or result.get('allow_submit') is not False:
            raise RuntimeError('No admitted measured candidate to finalize')
        return result

    async def _fail_closed(self, environment):
        command = _fail_closed_command().replace('/logs/agent/candidate-budget', LEDGER)
        await self._checked_root(environment, command=command, timeout_sec=30)

    async def _capture(self, environment):
        # Root exports the protected ledger after all solver processes have ended.
        logs = str(self.environment_logs_dir)
        await self._checked_root(environment, command=f'''set -eu
pkill -KILL -u {SOLVER_UID} || true
kill "$(cat {ROOT}/broker.pid)" || true
pkill -KILL -u {WORKER_UID} || true
chown root:root /tmp/kernelbench_gpu.lock
chmod 0600 /tmp/kernelbench_gpu.lock
rm -rf {shlex.quote(logs + '/candidate-budget')}
cp -a {LEDGER} {shlex.quote(logs + '/candidate-budget')}
chown -R root:root {shlex.quote(logs + '/candidate-budget')}
''', timeout_sec=30)
        await self._checked_root(environment, command=_capture_command(logs), timeout_sec=30)
