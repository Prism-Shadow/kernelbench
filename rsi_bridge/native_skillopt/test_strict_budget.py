"""Broker protocol and candidate policy regressions (no model/GPU calls)."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import candidate_budget as budget
import evaluation_broker as broker
from gpu_guard import candidate_policy
from test_candidate_budget import FAKE_CLI


class BrokerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        real = self.root/'cli.py'; real.write_text(FAKE_CLI)
        ref = self.root/'model.py'; ref.write_text('# fixed reference')
        self.config = self.root/'config.json'
        budget.atomic_json(self.config, {'schema':budget.SCHEMA,'stage':'initial','limit':3,
            'task_budget_total':10,'task_slug':'level1-test','episode_id':'a'*64,
            'real_cli':str(real),'timeout_seconds':2,
            'eval_args':{'ref':str(ref),'build_dir':str(self.root/'build')}})
        for key,value in [('ROOT',self.root),('CONFIG',self.config),('LEDGER',self.root/'ledger')]:
            p=patch.object(broker,key,value);p.start();self.addCleanup(p.stop)

    def submit(self, source='# speed=2'):
        return broker.dispatch({'operation':'submit','source':source},2001)

    def test_worker_and_foreign_uid_cannot_recursively_submit(self):
        for uid in (2002,1000,65534):
            with self.subTest(uid=uid), self.assertRaises(PermissionError):
                broker.dispatch({'operation':'submit','source':'# speed=2'},uid)
        self.assertFalse((self.root/'ledger').exists())

    def test_solver_cannot_choose_paths_commands_or_evaluator_options(self):
        for extra in ({'command':'touch /tmp/bypass'}, {'path':'/etc/shadow'},
                      {'limit':100}, {'eval_args':{'backend':'cuda'}}):
            with self.subTest(extra=extra),self.assertRaises(ValueError):
                broker.dispatch({'operation':'submit','source':'# speed=2',**extra},2001)
        self.assertFalse((self.root/'ledger').exists())

    def test_failed_duplicate_and_valid_sources_all_consume_slots(self):
        self.assertEqual(self.submit('# FAIL')['used'],1)
        self.assertEqual(self.submit()['used'],2)
        self.assertEqual(self.submit()['used'],3)
        with self.assertRaises(budget.BudgetError): self.submit()
        self.assertEqual(len((self.root/'calls.jsonl').read_text().splitlines()),3)

    def test_closed_target_never_admits_new_source(self):
        (self.root/'closed').touch()
        with self.assertRaises(budget.BudgetError): self.submit()
        self.assertFalse((self.root/'ledger').exists())

    def test_client_edit_cannot_change_frozen_admitted_source(self):
        result=self.submit('# speed=2')
        (self.root/'submitted.py').write_text('# speed=99')
        self.assertEqual(Path(result['source_path']).read_text(),'# speed=2')
        self.assertEqual(budget.status(self.config,self.root/'ledger')['used'],1)

    def strict_zero(self):
        config=budget.read_json(self.config)
        config['worker_prefix']=['python3','-I','/opt/kb-budget/gpu_guard.py','worker','--']
        budget.atomic_json(self.config,config)
        effective,fingerprint=budget.load_config(self.config)
        budget.atomic_json(self.root/'ledger/ledger.json',budget._empty(effective,fingerprint))
        return config

    def test_strict_zero_submissions_scores_no_candidate_and_never_evaluates_draft(self):
        config=self.strict_zero()
        final=self.root/'draft.py';final.write_text('# speed=99')
        result=budget.finalize(self.config,self.root/'ledger',final,allow_submit=False)
        self.assertEqual(result['decision'],'no_candidate_submitted')
        self.assertEqual(result['used'],0)
        self.assertFalse(final.exists())
        self.assertFalse((self.root/'calls.jsonl').exists())
        audit=budget.validate_budget_artifacts(self.root/'ledger',config)
        self.assertTrue(audit['complete']);self.assertIsNone(audit['final_source_sha256'])
        self.assertEqual(budget.finalize(self.config,self.root/'ledger',final,allow_submit=False),result)
        (self.root/'ledger/unsubmitted-final.py').write_text('tampered')
        with self.assertRaises(budget.BudgetError): budget.validate_budget_artifacts(self.root/'ledger',config)

    def test_missing_strict_initialization_is_not_zero_submissions(self):
        self.strict_zero(); (self.root/'ledger/ledger.json').unlink()
        with self.assertRaises(budget.BudgetError):
            budget.finalize(self.config,self.root/'ledger',self.root/'absent',allow_submit=False)

    def test_legacy_zero_submissions_remains_fail_closed(self):
        with self.assertRaises(budget.BudgetError):
            budget.finalize(self.config,self.root/'ledger',self.root/'absent',allow_submit=False)

    def test_strict_worker_prefix_is_part_of_recorded_evaluator_command(self):
        c=budget.read_json(self.config)
        prefix=['python3','-I','/opt/kb-budget/gpu_guard.py','worker','--']
        c['worker_prefix']=prefix
        self.assertEqual(budget._argv(c,'bench','/candidate.py')[:len(prefix)],prefix)


class AdapterBoundaryTests(unittest.TestCase):
    def test_nonzero_controller_command_cannot_be_silently_ignored(self):
        import asyncio, importlib.util, sys, types
        fake=types.SimpleNamespace(IsolatedNativeAgent=object,
            _load_seed_from_environment=None,_last_json=None,_capture_command=None,_fail_closed_command=None)
        with patch.dict(sys.modules, {'penguin_agent':types.SimpleNamespace(PenguinAgent=object),
                                      'isolated_native_agent':fake}):
            spec=importlib.util.spec_from_file_location('_strict_test',Path(__file__).with_name('strict_native_agent.py'))
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        agent=module.StrictNativeAgent()
        async def fail(*args,**kwargs): return types.SimpleNamespace(return_code=1)
        agent.exec_as_root=fail
        with self.assertRaises(RuntimeError):
            asyncio.run(agent._checked_root(None,command='failed lock/permission setup'))


class CandidatePolicyTests(unittest.TestCase):
    def test_standard_autotune_and_timing_aliases_rejected(self):
        for source in ('@triton.autotune(configs=[])\ndef kernel(): return 0',
                       'from triton import autotune as tune\n',
                       'from time import perf_counter as clock\n',
                       'event=torch.cuda.Event(True)', 'triton.testing.do_bench(fn)'):
            with self.subTest(source=source): self.assertIsNotNone(candidate_policy(source))

    def test_plain_gpu_kernel_and_inert_prose_allowed(self):
        self.assertIsNone(candidate_policy('"""no autotune or Event measurement"""\n@triton.jit\ndef kernel(x):\n return tl.load(x)'))


if __name__=='__main__': unittest.main()
