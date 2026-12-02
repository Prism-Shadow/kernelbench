import concurrent.futures
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import candidate_budget as budget


FAKE_CLI = r'''
import json, re, sys, time
from pathlib import Path
command = sys.argv[1]
with (Path(__file__).parent/'calls.jsonl').open('a') as stream:
    stream.write(json.dumps(sys.argv[1:])+'\n')
if command == 'info':
    print(json.dumps({'gpu_name':'fake_test_gpu'}));sys.exit(0)
assert command == 'bench'
source = Path(sys.argv[2]).read_text()
if 'SLEEP' in source:time.sleep(0.5)
if 'BROKEN' in source:print('no valid evaluator result');sys.exit(3)
if 'FAIL' in source:
    print(json.dumps({'compiled':False,'compiler_exception':'fake syntax failure'}));sys.exit(1)
if 'INCORRECT' in source:
    print(json.dumps({'compiled':True,'correctness':False,'static_check_valid':True}));sys.exit(1)
speed = float(re.search(r'speed=(\d+(?:\.\d+)?)',source).group(1))
print('fake compiler chatter')
print('fake diagnostic',file=sys.stderr)
print(json.dumps({'compiled':True,'correctness':True,'static_check_valid':True,
                  'performance':{'speedup_over_eager':speed,'kernel_ms':10/speed,'ref_eager_ms':10}}))
'''


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.real = self.root/'real_cli.py';self.real.write_text(FAKE_CLI)
        self.ref = self.root/'model.py';self.ref.write_text('# fixed reference\n')
        self.source = self.root/'model_new.py';self.source.write_text('# speed=2\n')
        self.config = {'schema':budget.SCHEMA,'stage':'initial','limit':3,'task_budget_total':10,
                       'task_slug':'level1-test','episode_id':'test-episode','real_cli':str(self.real),
                       'eval_args':{'ref':str(self.ref),'backend':'auto','precision':'fp32','level':1,
                                    'build_dir':str(self.root/'build')},'timeout_seconds':2}
        self.config_path = self.root/'config.json';budget.atomic_json(self.config_path,self.config)
        self.ledger = self.root/'ledger'

    def calls(self):
        p=self.root/'calls.jsonl'
        return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []

    def submit(self):
        return budget.submit(self.config_path,self.ledger,self.source)

    def finalize(self,**kwargs):
        return budget.finalize(self.config_path,self.ledger,self.source,**kwargs)

    def test_duplicate_source_is_two_attempts_and_one_bench_each(self):
        a,b=self.submit(),self.submit()
        self.assertEqual((a['attempt_id'],b['attempt_id']),('attempt-0001','attempt-0002'))
        self.assertEqual(a['source_sha256'],b['source_sha256'])
        self.assertEqual(a['candidate_fingerprint'],b['candidate_fingerprint'])
        self.assertEqual(len(self.calls()),2)
        self.assertTrue(all(row[0]=='bench' for row in self.calls()))
        self.assertNotEqual(self.calls()[0][1],str(self.source))
        self.assertIn('fake diagnostic',a['stderr'])

    def test_failed_compile_and_incorrect_each_use_quota(self):
        self.source.write_text('# FAIL\n');a=self.submit()
        self.source.write_text('# INCORRECT\n');b=self.submit()
        self.assertEqual((a['status'],b['status']),('completed','completed'))
        self.assertEqual((a['returncode'],b['returncode']),(1,1))
        self.assertEqual(budget.status(self.config_path,self.ledger)['used'],2)
        self.assertFalse(budget._correct(a));self.assertFalse(budget._correct(b))

    def test_concurrent_reservation_cannot_exceed_stage_cap(self):
        def run(_):
            try:return self.submit()['attempt_id']
            except budget.BudgetError:return 'rejected'
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results=list(pool.map(run,range(4)))
        self.assertEqual(results.count('rejected'),1)
        self.assertEqual(len(self.calls()),3)
        self.assertEqual(budget.status(self.config_path,self.ledger)['remaining'],0)

    def test_recover_and_status_read_no_gpu_and_do_not_modify_evidence(self):
        first=self.submit()
        before={str(p):budget.sha(p.read_bytes()) for p in self.ledger.rglob('*') if p.is_file()}
        self.assertEqual(budget.status(self.config_path,self.ledger,first['attempt_id']),first)
        self.assertEqual(budget.status(self.config_path,self.ledger)['used'],1)
        after={str(p):budget.sha(p.read_bytes()) for p in self.ledger.rglob('*') if p.is_file()}
        self.assertEqual(before,after);self.assertEqual(len(self.calls()),1)

    def test_running_or_incomplete_never_retries_or_enters_verifier(self):
        self.source.write_text('# BROKEN\n');result=self.submit()
        self.assertEqual(result['status'],'incomplete')
        with self.assertRaises(budget.BudgetError):self.submit()
        with self.assertRaises(budget.BudgetError):self.finalize(allow_submit=False)
        self.assertEqual(len(self.calls()),1)
        entry=budget.read_json(self.ledger/'ledger.json')['attempts'][0]
        for name in ('result.json','stdout.txt','stderr.txt'):
            (self.ledger/'attempts'/entry['attempt_id']/name).unlink()
        ledger=budget.read_json(self.ledger/'ledger.json')
        ledger['attempts'][0]={'attempt_id':entry['attempt_id'],'status':'running',
            'source_sha256':entry['source_sha256'],'request_sha256':entry['request_sha256']}
        budget.atomic_json(self.ledger/'ledger.json',ledger)
        self.assertEqual(budget.status(self.config_path,self.ledger,entry['attempt_id'])['status'],'running')
        with self.assertRaises(budget.BudgetError):self.finalize()
        self.assertEqual(len(self.calls()),1)

    def test_result_committed_before_journal_interruption_is_recovered_readonly(self):
        first=self.submit();path=self.ledger/'ledger.json';ledger=budget.read_json(path)
        ledger['attempts'][0]['status']='running';ledger['attempts'][0].pop('result_sha256')
        budget.atomic_json(path,ledger);before=path.read_bytes()
        recovered=budget.status(self.config_path,self.ledger,first['attempt_id'])
        self.assertEqual(recovered['status'],'completed')
        self.assertEqual(path.read_bytes(),before);self.assertEqual(len(self.calls()),1)
        final=self.finalize(allow_submit=False)
        report=budget.validate_budget_artifacts(self.ledger,self.config)
        self.assertTrue(report['complete']);self.assertEqual(final['used'],1)

    def test_timeout_kills_evaluator_and_preserves_consumed_attempt(self):
        self.config['timeout_seconds']=0.05;budget.atomic_json(self.config_path,self.config)
        self.source.write_text('# SLEEP speed=2\n');result=self.submit()
        self.assertEqual(result['status'],'incomplete')
        self.assertEqual(result['error'],'evaluator_timeout')
        self.assertEqual(budget.status(self.config_path,self.ledger)['used'],1)
        with self.assertRaises(budget.BudgetError):self.submit()

    def test_finalize_registers_unsubmitted_source_with_remaining_quota(self):
        self.submit();self.source.write_text('# speed=3\n')
        final=self.finalize()
        self.assertEqual(final['decision'],'submitted_final_source_with_remaining_quota')
        self.assertEqual(final['used'],2);self.assertEqual(len(self.calls()),2)
        self.assertFalse(final['copied_back'])
        self.assertEqual(self.finalize(),final)
        with self.assertRaises(budget.BudgetError):self.submit()

    def test_finalize_same_hash_failure_does_not_repeat_feedback(self):
        self.source.write_text('# FAIL\n');self.submit();final=self.finalize()
        self.assertEqual(final['decision'],'retained_already_submitted_final_source')
        self.assertEqual(len(self.calls()),1)
        self.assertTrue(budget.validate_budget_artifacts(self.ledger,self.config)['complete'])

    def test_full_quota_unsubmitted_final_falls_back_best_correct_bytes(self):
        originals=[]
        for source in ('# speed=2\n','# speed=4\n','# INCORRECT\n'):
            self.source.write_text(source);originals.append(self.submit())
        self.source.write_text('# speed=99 # never evaluated\n');final=self.finalize()
        self.assertEqual(final['chosen_attempt_id'],'attempt-0002')
        self.assertEqual(final['decision'],'fallback_best_admitted_correct')
        self.assertEqual(self.source.read_bytes(),b'# speed=4\n')
        self.assertEqual(len(self.calls()),3)
        report=budget.validate_budget_artifacts(self.ledger,self.config)
        self.assertEqual(report['final_source_sha256'],originals[1]['source_sha256'])
        self.assertEqual(len(report['artifact_manifest']),17)

    def test_no_submit_fallback_and_no_correct_fallback(self):
        self.source.write_text('# FAIL\n');self.submit()
        self.source.write_text('# INCORRECT\n');self.submit()
        self.source.write_text('# speed=5\n');final=self.finalize(allow_submit=False)
        self.assertEqual(final['decision'],'fallback_last_admitted_measured_failure')
        self.assertEqual(self.source.read_bytes(),b'# INCORRECT\n')
        self.assertEqual(len(self.calls()),2)

    def test_no_candidate_cannot_be_fabricated_on_aborted_run(self):
        with self.assertRaises(budget.BudgetError):self.finalize(allow_submit=False)
        self.assertEqual(len(self.calls()),0)
        self.assertFalse((self.ledger/'finalization.json').exists())

    def test_config_or_source_tampering_is_rejected(self):
        result=self.submit()
        changed=copy.deepcopy(self.config);changed['eval_args']['precision']='bf16'
        budget.atomic_json(self.config_path,changed)
        with self.assertRaises(budget.BudgetError):budget.status(self.config_path,self.ledger)
        budget.atomic_json(self.config_path,self.config)
        (self.ledger/'attempts'/result['attempt_id']/'source.py').write_text('# speed=999\n')
        with self.assertRaises(budget.BudgetError):self.finalize()

    def test_host_audit_is_readonly_and_binds_feedback_and_final_choice(self):
        self.submit();self.finalize()
        before={str(p):budget.sha(p.read_bytes()) for p in self.ledger.rglob('*') if p.is_file()}
        report=budget.validate_budget_artifacts(self.ledger,self.config)
        self.assertTrue(report['complete']);self.assertEqual(report['used'],1)
        after={str(p):budget.sha(p.read_bytes()) for p in self.ledger.rglob('*') if p.is_file()}
        self.assertEqual(before,after)
        path=self.ledger/'attempts/attempt-0001/result.json';result=budget.read_json(path)
        result['metrics']['performance']['speedup_over_eager']=1000;budget.atomic_json(path,result)
        ledger=budget.read_json(self.ledger/'ledger.json')
        ledger['attempts'][0]['result_sha256']=budget.sha(path.read_bytes());budget.atomic_json(self.ledger/'ledger.json',ledger)
        with self.assertRaises(budget.BudgetError):budget.validate_budget_artifacts(self.ledger,self.config)

    def test_info_is_unmetered_and_legacy_commands_are_rejected(self):
        prefix=[sys.executable,str(Path(budget.__file__).resolve()),'--config',str(self.config_path),'--ledger',str(self.ledger)]
        info=subprocess.run(prefix+['info'],capture_output=True,text=True)
        self.assertEqual(info.returncode,0);self.assertEqual(json.loads(info.stdout)['gpu_name'],'fake_test_gpu')
        self.assertFalse((self.ledger/'ledger.json').exists())
        for command in ('compile','check','bench','profile'):
            result=subprocess.run(prefix+[command,str(self.source)],capture_output=True,text=True)
            self.assertEqual(result.returncode,2)
            self.assertIn('Use kb-eval submit',json.loads(result.stdout)['error'])
        self.assertEqual(len(self.calls()),1)


if __name__=='__main__':
    unittest.main()
