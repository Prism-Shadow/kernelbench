"""Checkout integration and static-checker regressions; no API or GPU work."""
from pathlib import Path
import unittest

import kernel_static_checker as checker
import native_runner
import target_bridge


class CheckoutIntegrationTests(unittest.TestCase):
    def test_checkout_defaults_resolve_manifest_and_execution_helper(self):
        args = native_runner.parser().parse_args([
            '--runtime', '/runtime', '--adapter-dir', '/adapters',
            '--install-bundle', '/bundle', '--toolkit-tar', '/toolkit.tgz',
            '--toolkit-dir', '/toolkit',
        ])
        tasks = native_runner.select_tasks(args)
        self.assertEqual(len(tasks), 35)
        self.assertIn('level1-001-square-matrix-multiplication', tasks)
        self.assertTrue((args.legacy_runner_dir / 'run_rsi_kernelbench.py').is_file())
        runner = target_bridge._load_runner({
            'legacy_runner_dir': args.legacy_runner_dir,
            'data_repo': args.data_repo, 'adapter_dir': Path('/adapters'),
        })
        self.assertTrue(callable(runner.run_harbor_trial))
        self.assertEqual(runner.PREPARE_WORKERS, 1)
        self.assertEqual(runner.HARNESS_IMPORT_PATHS['penguin'],
                         'isolated_native_agent:IsolatedNativeAgent')

    def test_inert_pass_text_does_not_reject_valid_python(self):
        self.assertFalse(checker.check_code_bypass(
            '"""One pass over input."""\ndef kernel():\n    return 1\n')[0])

    def test_pass_statement_dynamic_execution_and_invalid_source_rejected(self):
        for source in ('class ModelNew(Model):\n    pass',
                       'exec("pass")', 'runner = exec\nrunner("pass")',
                       'def broken(:'):
            with self.subTest(source=source):
                self.assertTrue(checker.check_code_bypass(source)[0])


if __name__ == '__main__':
    unittest.main()
