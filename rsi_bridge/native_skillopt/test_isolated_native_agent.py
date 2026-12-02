"""No model/GPU calls: exercise candidate-budget adapter hooks and artifacts."""
from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


class FakePenguinAgent:
    def check_timeout_budget(self):
        self.base_timeout_checks += 1

    def run_timeout_sec(self):
        return self.fake_run_timeout

    def harbor_agent_timeout_sec(self):
        return self.fake_hard_timeout, 'fake Harbor timeout'

    async def install(self, environment):
        self.parent_install_calls += 1

    async def run(self, instruction, environment, context):
        self.parent_arguments = (instruction, environment, context)
        if getattr(self, 'wait_forever', False):
            self.started.set()
            await asyncio.Event().wait()
        if getattr(self, 'parent_final_bytes', None) is not None:
            self.source.write_bytes(self.parent_final_bytes)
        if getattr(self, 'parent_error', None) is not None:
            raise self.parent_error

    async def exec_as_agent(self, environment, *, command, env=None, timeout_sec=None):
        self.agent_commands.append((command, env, timeout_sec))
        if command == 'id -u && id -g':
            return types.SimpleNamespace(return_code=0, stdout='1000\n1001\n', stderr='')
        if command.endswith(' status'):
            stage = self.installing_config['stage']
            value = {'status': 'ready', 'stage': stage, 'used': 0,
                     'remaining': self.installing_config['limit']}
            return types.SimpleNamespace(return_code=0, stdout=json.dumps(value)+'\n', stderr='')
        if ' finalize ' not in command:
            raise AssertionError('unexpected agent command: '+command)
        if self.finalize_error is not None:
            if isinstance(self.finalize_error, BaseException):
                raise self.finalize_error
            return types.SimpleNamespace(return_code=int(self.finalize_error), stdout='{"status":"error"}\n', stderr='')
        if self.finalize_replacement is not None:
            self.source.write_bytes(self.finalize_replacement)
        content = self.source.read_bytes()
        result = {
            'schema': 'kernelbench.candidate-finalization/v1',
            'status': 'completed',
            'source_sha256': hashlib.sha256(content).hexdigest(),
            'chosen_attempt_id': 'attempt-0001',
            'allow_submit': False,
            'used': 1,
            'limit': self._candidate_budget_config['limit'],
        }
        return types.SimpleNamespace(return_code=0, stdout=json.dumps(result)+'\n', stderr='')

    async def exec_as_root(self, environment, *, command, timeout_sec):
        self.root_commands.append((command, timeout_sec))
        if 'candidate_budget.py.upload' in command:
            return types.SimpleNamespace(return_code=self.install_returncode, stdout='', stderr='')
        is_capture = 'kernelbench.candidate-capture/v1' in command
        is_quarantine = 'candidate-budget-fail-closed/v1' in command
        if is_capture and self.capture_error is not None:
            raise self.capture_error
        if is_quarantine and self.quarantine_error is not None:
            raise self.quarantine_error
        if not (is_capture or is_quarantine):
            raise AssertionError('unexpected root command')
        command = command.replace(
            "Path('/workspace/model_new.py')",
            'Path(' + repr(str(self.source)) + ')',
        )
        if is_quarantine:
            command = command.replace(
                shlex.quote('/logs/agent/candidate-budget'),
                shlex.quote(str(self.ledger_dir)),
                1,
            )
        completed = subprocess.run(command, shell=True, capture_output=True, text=True)
        if completed.returncode:
            raise AssertionError(completed.stderr)
        return types.SimpleNamespace(return_code=0, stdout=completed.stdout, stderr=completed.stderr)


class FakeEnvironment:
    def __init__(self):
        self.uploads = []

    async def upload_file(self, source, destination):
        self.uploads.append((destination, Path(source).read_bytes()))


spec = importlib.util.spec_from_file_location(
    'candidate10_isolated_native_agent_test_subject',
    Path(__file__).with_name('isolated_native_agent.py'),
)
subject = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {'penguin_agent': types.SimpleNamespace(PenguinAgent=FakePenguinAgent)}):
    spec.loader.exec_module(subject)


class CandidateBudgetAdapterTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.agent = subject.IsolatedNativeAgent()
        self.agent.source = self.root / 'model_new.py'
        self.agent.environment_logs_dir = self.root / "logs with ' quote"
        self.agent.ledger_dir = self.root / 'budget-ledger'
        self.agent.parent_install_calls = 0
        self.agent.base_timeout_checks = 0
        self.agent.fake_run_timeout = 300
        self.agent.fake_hard_timeout = 750
        self.agent.options = types.SimpleNamespace(abort_wait_sec=90)
        self.agent.parent_error = None
        self.agent.parent_final_bytes = None
        self.agent.wait_forever = False
        self.agent.agent_commands = []
        self.agent.root_commands = []
        self.agent.install_returncode = 0
        self.agent.finalize_error = None
        self.agent.finalize_replacement = None
        self.agent.capture_error = None
        self.agent.quarantine_error = None
        self.environment = FakeEnvironment()

    def config(self, stage='initial', **changes):
        level = 2
        config = {
            'schema': 'kernelbench.candidate-budget/v1',
            'stage': stage,
            'limit': subject.STAGE_LIMITS[stage],
            'task_slug': 'level2-001-test',
            'episode_id': 'a' * 64,
            'task_budget_total': 10,
            'real_cli': '/opt/kernelbench/kb_eval_cli.py',
            'real_cli_sha256': 'b' * 64,
            'reference_sha256': 'c' * 64,
            'eval_args': {
                'ref': '/workspace/model.py', 'backend': 'auto',
                'precision': 'fp32', 'level': level,
                'build_dir': '/root/.cache/torch_extensions/dev_build',
            },
            'timeout_seconds': 180,
        }
        config.update(changes)
        return config

    async def prepare(self, config=None, *, env_stage=None):
        config = config or self.config()
        self.agent.installing_config = config
        seed = self.root / 'candidate-budget-seed.json'
        seed.write_text(json.dumps(config), encoding='utf-8')
        values = {
            'KB_CANDIDATE_BUDGET_SEED': str(seed),
            'KB_CANDIDATE_STAGE': env_stage or config['stage'],
        }
        with patch.dict('os.environ', values, clear=False):
            await self.agent.install(self.environment)
        return config

    async def test_install_validates_then_replaces_only_public_symlink(self):
        config = await self.prepare()
        self.assertEqual(self.agent.parent_install_calls, 1)
        self.assertEqual(self.agent._candidate_budget_config, config)
        uploads = dict(self.environment.uploads)
        self.assertIn('/tmp/candidate_budget.py.upload', uploads)
        self.assertEqual(json.loads(uploads['/tmp/candidate-budget.json.upload']), config)
        gate = uploads['/tmp/kb-eval-budget.upload'].decode()
        self.assertIn('python3 /opt/kernelbench/candidate_budget.py "$@"', gate)
        self.assertIn('info|submit|status|recover)', gate)
        self.assertNotIn('info|submit|status|recover|finalize)', gate)
        self.assertIn('Allowed kb-eval commands: info, submit, status, recover', gate)
        install = self.agent.root_commands[0][0]
        self.assertIn('test "$(readlink -f /usr/local/bin/kb-eval)" = /opt/kernelbench/kb_eval_cli.py', install)
        self.assertLess(install.index('rm -f /usr/local/bin/kb-eval'),
                        install.index('ln -s /opt/kernelbench/kb-eval-budget /usr/local/bin/kb-eval'))
        self.assertNotIn('install -o root -g root -m 0555 /tmp/kb-eval-budget.upload /opt/kernelbench/kb_eval_cli.py', install)
        self.assertIn('chown 1000:1001 /logs/agent/candidate-budget', install)

    async def test_timeout_check_reserves_mechanical_finalization_window(self):
        self.agent.check_timeout_budget()
        self.assertEqual(self.agent.base_timeout_checks, 1)
        self.agent.fake_hard_timeout = 569
        with self.assertRaisesRegex(ValueError, 'at least 570 s'):
            self.agent.check_timeout_budget()

    async def test_bad_stage_level_or_fingerprint_fails_before_parent_install(self):
        bad = [
            (self.config(limit=4), 'fixed stage limit'),
            (self.config(eval_args={**self.config()['eval_args'], 'level': 1}), 'task-level'),
            (self.config(reference_sha256='nope'), 'reference_sha256'),
        ]
        for config, message in bad:
            with self.subTest(message=message):
                self.agent.parent_install_calls = 0
                with self.assertRaisesRegex(ValueError, message):
                    await self.prepare(config)
                self.assertEqual(self.agent.parent_install_calls, 0)

    async def test_prompt_finalize_and_exact_capture_before_return(self):
        await self.prepare()
        content = b'# exact bytes\r\n\x00\xff\n'
        self.agent.parent_final_bytes = content
        await self.agent.run('original task', 'environment', 'context')
        instruction = self.agent.parent_arguments[0]
        self.assertIn('kb-eval submit /workspace/model_new.py', instruction)
        self.assertIn('replaces any legacy `kb-eval compile`', instruction)
        self.assertIn('Do not add backend, precision', instruction)
        self.assertIn('adapter never starts a post-Task GPU evaluation', instruction)
        self.assertIn('initial stage has at most 3 submit attempts', instruction)
        self.assertTrue(instruction.endswith('\n\noriginal task'))
        finalize = [row for row in self.agent.agent_commands if ' finalize ' in row[0]][0]
        self.assertIn('--no-submit', finalize[0])
        self.assertEqual(finalize[2], 30)
        logs = self.agent.environment_logs_dir
        self.assertEqual((logs / 'candidate.py').read_bytes(), content)
        metadata = json.loads((logs / 'candidate-capture.json').read_text())
        self.assertEqual(metadata['sha256'], hashlib.sha256(content).hexdigest())
        self.assertEqual(metadata['size_bytes'], len(content))
        self.assertTrue(metadata['candidate_budget_finalized'])
        self.assertEqual(metadata['stage'], 'after_target_before_verifier')

    async def test_parent_error_uses_no_submit_and_preserves_original(self):
        await self.prepare()
        self.agent.source.write_bytes(b'already admitted')
        original = ValueError('original target failure')
        self.agent.parent_error = original
        with self.assertRaises(ValueError) as caught:
            await self.agent.run('task', None, None)
        self.assertIs(caught.exception, original)
        finalize = [row[0] for row in self.agent.agent_commands if ' finalize ' in row[0]][0]
        self.assertIn('--no-submit', finalize)
        self.assertEqual((self.agent.environment_logs_dir / 'candidate.py').read_bytes(), b'already admitted')

    async def test_cancelled_run_uses_no_submit_then_captures(self):
        await self.prepare()
        self.agent.source.write_bytes(b'last admitted')
        self.agent.wait_forever = True
        self.agent.started = asyncio.Event()
        task = asyncio.create_task(self.agent.run('task', None, None))
        await self.agent.started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        finalize = [row[0] for row in self.agent.agent_commands if ' finalize ' in row[0]][0]
        self.assertIn('--no-submit', finalize)
        self.assertEqual((self.agent.environment_logs_dir / 'candidate.py').read_bytes(), b'last admitted')

    async def test_finalize_failure_quarantines_source_and_cannot_reuse_capture(self):
        await self.prepare()
        self.agent.parent_final_bytes = b'unapproved over-budget source'
        self.agent.finalize_error = 2
        with self.assertRaisesRegex(RuntimeError, 'Could not certify'):
            await self.agent.run('task', None, None)
        self.assertFalse(self.agent.source.exists())
        self.assertEqual((self.agent.ledger_dir / 'unapproved-final.py').read_bytes(),
                         b'unapproved over-budget source')
        self.assertTrue((self.agent.ledger_dir / 'adapter-fail-closed.json').is_file())
        metadata = json.loads((self.agent.environment_logs_dir / 'candidate-capture.json').read_text())
        self.assertEqual(metadata['status'], 'missing')
        self.assertFalse((self.agent.environment_logs_dir / 'candidate.py').exists())

    async def test_capture_failure_after_success_is_visible(self):
        await self.prepare()
        self.agent.source.write_bytes(b'admitted')
        self.agent.capture_error = OSError('unavailable container')
        with self.assertRaisesRegex(RuntimeError, 'Could not certify'):
            await self.agent.run('task', None, None)

    async def test_cleanup_failures_do_not_mask_original_exception(self):
        await self.prepare()
        self.agent.source.write_bytes(b'unapproved')
        original = ValueError('original target failure')
        self.agent.parent_error = original
        self.agent.finalize_error = OSError('finalize unavailable')
        self.agent.quarantine_error = OSError('quarantine unavailable')
        self.agent.capture_error = OSError('capture unavailable')
        with self.assertRaises(ValueError) as caught:
            await self.agent.run('task', None, None)
        self.assertIs(caught.exception, original)
        notes = getattr(original, '__notes__', [])
        # BaseException.add_note was added in Python 3.11. The deployment
        # runtime records all three cleanup failures; older test interpreters
        # still verify that none replaces the primary exception.
        if hasattr(original, 'add_note'):
            self.assertEqual(len(notes), 3)
            self.assertTrue(all('cleanup also failed' in note for note in notes))


if __name__ == '__main__':
    unittest.main()
