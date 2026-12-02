"""Candidate-budgeted Penguin target with byte-preserving final capture.

The underlying Target remains the shared :class:`penguin_agent.PenguinAgent`.
This adapter adds one task-local protocol boundary around KernelBench feedback:

* ``kb-eval info`` remains read-only;
* every ``kb-eval submit`` is one charged candidate attempt, even when its
  source bytes equal an earlier submission; and
* the final Harbor verifier only receives a source snapshot admitted by the
  candidate ledger.

The host bridge supplies an immutable JSON seed through
``KB_CANDIDATE_BUDGET_SEED`` and the stage again through
``KB_CANDIDATE_STAGE``. Nothing here changes the shared Penguin adapter or the
KernelBench verifier image on the host.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shlex
import tempfile
from typing import Any

from penguin_agent import PenguinAgent


CONFIG_PATH = '/opt/kernelbench/candidate-budget.json'
LEDGER_DIR = '/logs/agent/candidate-budget'
MODULE_PATH = '/opt/kernelbench/candidate_budget.py'
GATE_PATH = '/opt/kernelbench/kb-eval-budget'
PUBLIC_CLI = '/usr/local/bin/kb-eval'
REAL_CLI = '/opt/kernelbench/kb_eval_cli.py'
FINAL_SOURCE = '/workspace/model_new.py'
STAGE_LIMITS = {'initial': 3, 'rollout': 4, 'selection': 3}
TOTAL_LIMIT = 10
# The shared adapter reserves 120 s after its soft Task timeout for server/cost
# cleanup. Candidate10 performs no post-Task GPU work; it needs a small extra
# window only to validate/restore ledger bytes and capture the verifier source.
BASE_CLEANUP_MARGIN_SECONDS = 120
BUDGET_FINALIZATION_MARGIN_SECONDS = 60
_DIGEST = re.compile(r'^[0-9a-f]{64}$')
_FIXED_EVAL_ARGS = {
    'ref': '/workspace/model.py',
    'backend': 'auto',
    'precision': 'fp32',
    'build_dir': '/root/.cache/torch_extensions/dev_build',
}

_GATE_SCRIPT = f'''#!/bin/sh
export KB_CANDIDATE_CONFIG={CONFIG_PATH}
export KB_CANDIDATE_LEDGER={LEDGER_DIR}
case "${{1:-}}" in
  info|submit|status|recover) ;;
  compile|check|bench|profile)
    echo "Use kb-eval submit PATH: compile/check/bench/profile are one metered feedback attempt" >&2
    exit 2
    ;;
  *)
    echo "Allowed kb-eval commands: info, submit, status, recover" >&2
    exit 2
    ;;
esac
exec python3 {MODULE_PATH} "$@"
'''

_BUDGET_NOTE = '''Candidate feedback protocol (mechanically enforced):
- This candidate10 protocol replaces any legacy `kb-eval compile`, `check`,
  `bench`, or `profile` command examples in the benchmark task text below.
  Keep its mathematical task, implementation, and correctness requirements;
  only its old evaluator workflow is superseded.
- Use `kb-eval info` only for read-only task/hardware information.
- To obtain compilation, correctness, and timing feedback for one kernel,
  write `/workspace/model_new.py` and run exactly
  `kb-eval submit /workspace/model_new.py`. Do not add backend, precision,
  level, reference, or build-directory flags; those are fixed automatically.
- Each submit is a new candidate attempt and consumes one slot, even if the
  submitted bytes equal an earlier attempt. `status` and `recover` only read an
  already reserved attempt; they never grant a free retry or new GPU run.
- Legacy `kb-eval compile`, `check`, `bench`, and `profile` commands are
  disabled. Do not invoke the evaluator by another path.
- Before ending the Task, submit the exact final draft you want Harbor to
  verify. The adapter never starts a post-Task GPU evaluation. If the final
  file was not submitted, it restores the best measured correct attempt (or
  the last completed measured failure when none is correct); with no completed
  submission the stage is incomplete.
This {stage} stage has at most {limit} submit attempts; the task-wide fixed
allocation is initial=3, rollout=4, selection=3.
'''


_CAPTURE_SCRIPT = r'''
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

logs = Path(sys.argv[1])
logs.mkdir(parents=True, exist_ok=True)
source = Path('/workspace/model_new.py')
candidate = logs / 'candidate.py'
temporary = logs / '.candidate.py.capture.tmp'
record = {
    'schema': 'kernelbench.candidate-capture/v1',
    'source': str(source),
    # Preserve the bridge's existing capture contract. Candidate-budget
    # finalization is now the immediately preceding adapter step.
    'stage': 'after_target_before_verifier',
    'candidate_budget_finalized': True,
    'captured_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
}
if source.is_file():
    shutil.copyfile(source, temporary)
    temporary.chmod(0o644)
    os.replace(temporary, candidate)
    content = candidate.read_bytes()
    record.update(status='captured', filename='candidate.py',
                  sha256=hashlib.sha256(content).hexdigest(), size_bytes=len(content))
else:
    # Never let a stale artifact look like the output of this invocation.
    candidate.unlink(missing_ok=True)
    temporary.unlink(missing_ok=True)
    record.update(status='missing', filename=None, sha256=None, size_bytes=None)
metadata = logs / '.candidate-capture.json.tmp'
metadata.write_text(json.dumps(record, sort_keys=True) + '\n', encoding='utf-8')
metadata.chmod(0o644)
os.replace(metadata, logs / 'candidate-capture.json')
'''


_FAIL_CLOSED_SCRIPT = r'''
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

source = Path('/workspace/model_new.py')
ledger = Path(sys.argv[1])
ledger.mkdir(parents=True, exist_ok=True)
quarantine = ledger / 'unapproved-final.py'
record = {
    'schema': 'kernelbench.candidate-budget-fail-closed/v1',
    'at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'reason': 'candidate budget finalization did not certify a verifier source',
}
if source.is_file():
    temporary = ledger / '.unapproved-final.py.tmp'
    shutil.copyfile(source, temporary)
    os.replace(temporary, quarantine)
    data = quarantine.read_bytes()
    record.update(source_sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data))
    source.unlink()
else:
    quarantine.unlink(missing_ok=True)
    record.update(source_sha256=None, size_bytes=None)
temporary = ledger / '.adapter-fail-closed.json.tmp'
temporary.write_text(json.dumps(record, sort_keys=True) + '\n', encoding='utf-8')
os.replace(temporary, ledger / 'adapter-fail-closed.json')
'''


def _capture_command(logs_dir: str) -> str:
    return "python3 - " + shlex.quote(logs_dir) + " <<'PY'\n" + _CAPTURE_SCRIPT + "\nPY"


def _fail_closed_command() -> str:
    return "python3 - " + shlex.quote(LEDGER_DIR) + " <<'PY'\n" + _FAIL_CLOSED_SCRIPT + "\nPY"


def _last_json(raw: str | None) -> dict[str, Any]:
    for line in reversed((raw or '').splitlines()):
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError('candidate-budget command did not return a JSON object')


def _load_seed_from_environment() -> tuple[Path, dict[str, Any]]:
    """Load and independently validate the host-created immutable stage seed."""
    raw_path = os.environ.get('KB_CANDIDATE_BUDGET_SEED')
    stage = os.environ.get('KB_CANDIDATE_STAGE')
    if not raw_path or not Path(raw_path).is_absolute():
        raise ValueError('KB_CANDIDATE_BUDGET_SEED must be an absolute host JSON path')
    supplied = Path(raw_path)
    if supplied.is_symlink():
        raise ValueError('candidate budget seed must be a regular non-symlink file')
    path = supplied.resolve(strict=True)
    if not path.is_file():
        raise ValueError('candidate budget seed must be a regular non-symlink file')
    try:
        config = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise ValueError('candidate budget seed is not readable JSON') from exc
    if not isinstance(config, dict):
        raise ValueError('candidate budget seed must be a JSON object')
    allowed = {
        'schema', 'stage', 'limit', 'task_slug', 'episode_id',
        'task_budget_total', 'real_cli', 'eval_args', 'timeout_seconds',
        'real_cli_sha256', 'reference_sha256', 'worker_prefix',
    }
    unknown = set(config) - allowed
    if unknown:
        raise ValueError('candidate budget seed has unknown fields: ' + ', '.join(sorted(unknown)))
    if config.get('schema') != 'kernelbench.candidate-budget/v1':
        raise ValueError('unsupported candidate budget seed schema')
    if stage not in STAGE_LIMITS or config.get('stage') != stage:
        raise ValueError('candidate budget stage environment and seed disagree')
    if config.get('limit') != STAGE_LIMITS[stage]:
        raise ValueError('candidate budget seed has the wrong fixed stage limit')
    if config.get('task_budget_total') != TOTAL_LIMIT:
        raise ValueError('candidate budget seed has the wrong task-wide limit')
    if config.get('real_cli') != REAL_CLI:
        raise ValueError('candidate budget seed must name the immutable real kb-eval entry')
    if not isinstance(config.get('task_slug'), str) or not config['task_slug'] or '/' in config['task_slug']:
        raise ValueError('candidate budget seed has an invalid task_slug')
    match = re.match(r'^level([123])-', config['task_slug'])
    expected_eval = {**_FIXED_EVAL_ARGS, 'level': int(match.group(1))} if match else None
    if 'worker_prefix' in config:
        if config['worker_prefix'] != ['python3', '-I', '/opt/kb-budget/gpu_guard.py', 'worker', '--']:
            raise ValueError('Unexpected strict worker launcher')
        if expected_eval is not None:
            expected_eval['build_dir'] = '/home/kbworker/build'
    if expected_eval is None or config.get('eval_args') != expected_eval:
        raise ValueError('candidate budget seed changed the fixed task-level evaluator arguments')
    if not isinstance(config.get('episode_id'), str) or not _DIGEST.fullmatch(config['episode_id']):
        raise ValueError('candidate budget seed episode_id must be a task fingerprint')
    for field in ('real_cli_sha256', 'reference_sha256'):
        if not isinstance(config.get(field), str) or not _DIGEST.fullmatch(config[field]):
            raise ValueError('candidate budget seed must lock '+field)
    timeout = config.get('timeout_seconds', 180)
    if type(timeout) is not int or not 1 <= timeout <= 180:
        raise ValueError('candidate budget timeout_seconds must be an integer in [1, 180]')
    return path, config


def _install_command(uid: str, gid: str) -> str:
    if not uid.isdigit() or not gid.isdigit():
        raise ValueError('container agent uid/gid are not numeric')
    return f'''set -eu
test "$(readlink -f {PUBLIC_CLI})" = {REAL_CLI}
test -f {REAL_CLI}
install -o root -g root -m 0555 /tmp/candidate_budget.py.upload {MODULE_PATH}
install -o root -g root -m 0444 /tmp/candidate-budget.json.upload {CONFIG_PATH}
install -o root -g root -m 0555 /tmp/kb-eval-budget.upload {GATE_PATH}
rm -f {PUBLIC_CLI}
ln -s {GATE_PATH} {PUBLIC_CLI}
mkdir -p {LEDGER_DIR}
chown {uid}:{gid} {LEDGER_DIR}
chmod 0700 {LEDGER_DIR}
rm -f /tmp/candidate_budget.py.upload /tmp/candidate-budget.json.upload /tmp/kb-eval-budget.upload
'''


class IsolatedNativeAgent(PenguinAgent):
    """Real PenguinAgent with a task-local candidate submission gate."""

    def check_timeout_budget(self) -> None:
        """Require Harbor to leave room for candidate10's mechanical finalizer."""
        super().check_timeout_budget()
        run_timeout = self.run_timeout_sec()
        effective, how = self.harbor_agent_timeout_sec()
        if run_timeout is None:
            return
        if effective is None:
            raise ValueError('Candidate10 requires a known Harbor agent timeout: '+how)
        needed = (run_timeout + self.options.abort_wait_sec +
                  BASE_CLEANUP_MARGIN_SECONDS + BUDGET_FINALIZATION_MARGIN_SECONDS)
        if effective < needed:
            raise ValueError(
                f'Candidate10 needs Harbor agent timeout at least {needed} s '
                f'(Target {run_timeout} + abort {self.options.abort_wait_sec} + '
                f'base cleanup {BASE_CLEANUP_MARGIN_SECONDS} + candidate finalization '
                f'{BUDGET_FINALIZATION_MARGIN_SECONDS}), but received {effective:g} s ({how})'
            )

    async def install(self, environment) -> None:
        # Validate the host seed before the shared adapter performs any slow or
        # networked installation work.
        seed_path, config = _load_seed_from_environment()
        module_source = Path(__file__).with_name('candidate_budget.py')
        if not module_source.is_file():
            raise RuntimeError('candidate_budget.py is missing beside the native adapter')
        await super().install(environment)
        ids = await self.exec_as_agent(environment, command='id -u && id -g')
        values = (ids.stdout or '').split()
        if len(values) < 2:
            raise RuntimeError('could not determine the container agent uid/gid')
        with tempfile.TemporaryDirectory(prefix='candidate-budget-adapter-') as directory:
            gate = Path(directory) / 'kb-eval-budget'
            gate.write_text(_GATE_SCRIPT, encoding='utf-8')
            await environment.upload_file(module_source, '/tmp/candidate_budget.py.upload')
            await environment.upload_file(seed_path, '/tmp/candidate-budget.json.upload')
            await environment.upload_file(gate, '/tmp/kb-eval-budget.upload')
        outcome = await self.exec_as_root(
            environment,
            command=_install_command(values[0], values[1]),
            timeout_sec=30,
        )
        if outcome.return_code != 0:
            raise RuntimeError('Could not install the candidate-budget kb-eval gate')
        preflight = await self.exec_as_agent(
            environment,
            command=(f'python3 {MODULE_PATH} --config {CONFIG_PATH} '
                     f'--ledger {LEDGER_DIR} status'),
            env={'KB_CANDIDATE_CONFIG': CONFIG_PATH, 'KB_CANDIDATE_LEDGER': LEDGER_DIR},
            timeout_sec=30,
        )
        if preflight.return_code != 0:
            raise RuntimeError('Candidate-budget gate failed its no-GPU preflight')
        status = _last_json(getattr(preflight, 'stdout', None))
        if (status.get('stage') != config['stage'] or status.get('used') != 0 or
                status.get('remaining') != config['limit']):
            raise RuntimeError('Candidate-budget gate returned an invalid initial ledger')
        self._candidate_budget_config = config
        self._candidate_budget_ready = True

    async def _finalize_budget(self, environment) -> dict[str, Any]:
        command = (
            f'python3 {MODULE_PATH} --config {CONFIG_PATH} --ledger {LEDGER_DIR} '
            f'finalize {FINAL_SOURCE} --no-submit'
        )
        outcome = await self.exec_as_agent(
            environment,
            command=command,
            env={'KB_CANDIDATE_CONFIG': CONFIG_PATH, 'KB_CANDIDATE_LEDGER': LEDGER_DIR},
            timeout_sec=30,
        )
        if outcome.return_code != 0:
            raise RuntimeError('candidate budget finalization failed: rc=' + str(outcome.return_code))
        result = _last_json(getattr(outcome, 'stdout', None))
        if result.get('status') != 'completed':
            raise RuntimeError('candidate budget finalization did not certify completion')
        if result.get('allow_submit') is not False:
            raise RuntimeError('candidate budget finalization unexpectedly allowed post-Task evaluation')
        if result.get('used') is not None and (
                type(result['used']) is not int or not 0 <= result['used'] <= self._candidate_budget_config['limit']):
            raise RuntimeError('candidate budget finalization returned an invalid used count')
        digest = result.get('source_sha256')
        if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
            raise RuntimeError('candidate budget finalization returned no source digest')
        return result

    async def _fail_closed(self, environment) -> None:
        outcome = await self.exec_as_root(
            environment,
            command=_fail_closed_command(),
            timeout_sec=30,
        )
        if outcome.return_code != 0:
            raise RuntimeError('Could not quarantine the uncertified final candidate')

    async def _capture(self, environment) -> None:
        outcome = await self.exec_as_root(
            environment,
            command=_capture_command(str(self.environment_logs_dir)),
            timeout_sec=30,
        )
        if outcome.return_code != 0:
            raise RuntimeError('Candidate capture command failed')

    async def run(self, instruction, environment, context) -> None:
        if not getattr(self, '_candidate_budget_ready', False):
            raise RuntimeError('Candidate-budget gate was not installed before target execution')
        config = self._candidate_budget_config
        note = _BUDGET_NOTE.format(stage=config['stage'], limit=config['limit']).strip()
        primary_error = None
        cleanup_errors: list[BaseException] = []
        try:
            # The inherited method retains the real Penguin prompt, model,
            # tools, turn cap and timeout cleanup.
            await super().run(note + '\n\n' + instruction, environment, context)
        except BaseException as exc:
            primary_error = exc
            raise
        finally:
            finalized = False
            try:
                # Every counted candidate must be submitted by the real Target
                # during its 5-minute interaction window and receive feedback.
                # Adapter cleanup never extends that scientific GPU budget.
                await self._finalize_budget(environment)
                finalized = True
            except BaseException as exc:
                cleanup_errors.append(exc)
                try:
                    await self._fail_closed(environment)
                except BaseException as quarantine_error:
                    cleanup_errors.append(quarantine_error)
            try:
                await self._capture(environment)
            except BaseException as exc:
                cleanup_errors.append(exc)
            if primary_error is not None:
                if hasattr(primary_error, 'add_note'):
                    for error in cleanup_errors:
                        primary_error.add_note(
                            'Candidate-budget cleanup also failed: ' + type(error).__name__
                        )
            elif cleanup_errors:
                raise RuntimeError(
                    'Could not certify and preserve the budget-admitted target candidate'
                ) from cleanup_errors[0]
            elif not finalized:  # Defensive: all failed paths above append an error.
                raise RuntimeError('Candidate budget finalization did not run')
