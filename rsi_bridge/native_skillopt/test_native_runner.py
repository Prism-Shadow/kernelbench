import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import native_runner as n
from records import RESULT_SCHEMA, write_result_atomic


class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        (self.root/'workspace').mkdir()
        for f in ('reflection.json','learning-history.json'):
            (self.root/'workspace'/f).write_text('{"evidence":"actual rollout"}')
        skill=self.root/'workspace/best_SKILL.md'
        skill.write_text('accepted baseline skill')
        self.result={'schema':RESULT_SCHEMA,'protocol_fingerprint':'a'*64,
                     'task_fingerprint':'b'*64,'task_slug':'task','planned_rounds':1,
                     'outer_native_status':'completed','outer_session_id':'session-outer','costs':{}}
        self.rows=[]
        for kind,r,correct,speed in [('initial',0,True,.8),('rollout',1,True,2),('selection',1,False,999)]:
            raw=self.root/kind
            raw.mkdir()
            candidate=raw/'candidate.py'; candidate.write_text(kind)
            metric=raw/'metrics.json'; metric.write_text('{}')
            row={'status':'completed','kind':kind,'round':r,'candidate_id':kind,
                 'protocol_fingerprint':'a'*64,'task_fingerprint':'b'*64,
                 'compiled':True,'correctness':correct,'speedup_eager':speed,'kernel_ms':1,
                 'reward':.4 if correct else 0,'accepted_reward_after':.4,
                 'accepted_skill_sha256':n.sha(skill),'accepted_skill_path':str(skill),
                 'candidate_source_path':str(candidate),'candidate_source_sha256':n.sha(candidate),
                 'raw_paths':{'metrics':str(metric)},'raw_sha256':{'metrics':n.sha(metric)},
                 'target_thinking_audit':{'passed':True},'target_cost':{'cost_usd':.2,'complete':True}}
            self.rows.append(row)
            self.save(row)
        self.mock=patch.object(n,'audit_thinking',return_value={'passed':True})
        self.mock.start();self.addCleanup(self.mock.stop)
        evidence=patch.object(n,'audit_toolkit_reads',return_value={'passed':True})
        evidence.start();self.addCleanup(evidence.stop)
        terminal=patch.object(n,'audit_terminal',return_value={'status':'completed','session_id':'session-outer'})
        terminal.start();self.addCleanup(terminal.stop)
        # These collector units isolate status/cost/artifact decisions. Real
        # budget evidence is exercised by CandidateBudgetIntegrationTests;
        # mechanical exports have their own transaction/provenance suite.
        budget_mock=patch.object(n,'revalidate_candidate_budgets',side_effect=lambda episode,complete,result: {
            'complete':set(complete)=={'initial','rollout','selection'},'limit':10,'used':len(complete),
            'stage_limits':{'initial':3,'rollout':4,'selection':3}})
        self.budget_check=budget_mock.start();self.addCleanup(budget_mock.stop)
        export_mock=patch.object(n,'export_episode',return_value={
            'generated_by':'controller_fixture','additional_model_calls':0,'additional_gpu_evaluations':0})
        self.export=export_mock.start();self.addCleanup(export_mock.stop)

    def save(self,row):
        name=f'{row["kind"]}-r{row["round"]:02d}.json'
        path=self.root/'target/measured'/name
        write_result_atomic(path,row)
        write_result_atomic(self.root/'target/journals'/name,
                            {'status':'completed','measured_sha256':n.sha(path)})

    def collect(self):
        return n.collect_episode(self.root,copy.deepcopy(self.result))

    def test_real_artifacts_choose_correct_kernel_and_keep_missing_cost_unknown(self):
        result=self.collect()
        self.assertEqual(result['status'],'completed')
        self.assertEqual(result['best_correct_kernel']['candidate_id'],'rollout')
        self.assertEqual((self.root/'best_correct_model_new.py').read_text(),'rollout')
        self.assertIsNone(result['costs']['outer']['cost_usd'])
        self.assertAlmostEqual(result['costs']['target']['cost_usd'],.6)
        self.assertEqual(result['iteration_curve'][-1]['measured_reward'],0)
        self.assertEqual(result['iteration_curve'][-1]['retained_skill_reward'],.4)
        self.assertTrue(result['candidate_budget']['complete'])
        self.assertEqual(result['candidate_budget']['used'],3)
        self.assertEqual(result['candidate_budget']['limit'],10)
        self.assertEqual(result['controller_export_manifest']['additional_gpu_evaluations'],0)

    def test_invalid_budget_evidence_cannot_export_or_complete(self):
        self.budget_check.side_effect=ValueError('Candidate budget manifest changed')
        result=self.collect()
        self.assertEqual(result['status'],'incomplete')
        self.assertFalse(result['candidate_budget']['complete'])
        self.assertIsNone(result['candidate_budget']['used'])
        self.assertTrue(any('Candidate budget validation failed' in message for message in result['completion_problems']))
        self.export.assert_not_called()
        self.assertAlmostEqual(result['costs']['target']['cost_usd'],.6)

    def test_export_failure_cannot_be_reported_as_completed(self):
        self.export.side_effect=RuntimeError('native patch provenance is missing')
        result=self.collect()
        self.assertEqual(result['status'],'incomplete')
        self.assertTrue(result['candidate_budget']['complete'])
        self.assertTrue(any('Controller export certification failed' in message for message in result['completion_problems']))
        self.assertNotIn('controller_export_manifest',result)
        self.assertAlmostEqual(result['costs']['target']['cost_usd'],.6)

    def test_missing_or_tampered_artifacts_are_not_completed(self):
        for path in ('workspace/reflection.json','workspace/best_SKILL.md','rollout/candidate.py','initial/metrics.json'):
            with self.subTest(path=path):
                p=self.root/path; original=p.read_bytes();p.write_text('tampered')
                self.assertEqual(self.collect()['status'],'incomplete')
                p.write_bytes(original)

    def test_partial_bridge_does_not_fabricate_round_or_cost(self):
        row={**self.rows[-1],'status':'needs_recovery','target_cost':{'cost_usd':None,'complete':False}}
        self.save(row)
        result=self.collect()
        self.assertEqual(result['status'],'incomplete')
        self.assertEqual(result['rounds'][1]['status'],'incomplete')
        self.assertFalse(result['costs']['target']['complete'])
        self.assertAlmostEqual(result['costs']['target']['cost_usd'],.4)

    def test_max_audit_failure_and_outer_nonterminal_cannot_complete(self):
        with patch.object(n,'audit_thinking',return_value={'passed':False}):
            self.assertEqual(self.collect()['status'],'incomplete')
        self.result['outer_native_status']='running'
        with patch.object(n,'audit_terminal',return_value={'status':'unknown'}):
            self.assertEqual(self.collect()['status'],'incomplete')

    def test_max_turn_stop_requires_all_actual_artifacts(self):
        self.result['outer_native_status']='failed'
        with patch.object(n,'audit_terminal',return_value={'status':'max_turns','session_id':'session-outer'}):
            self.assertEqual(self.collect()['status'],'completed')
            (self.root/'workspace/learning-history.json').unlink()
            self.assertEqual(self.collect()['status'],'incomplete')

    def test_missing_unknown_timeout_terminal_never_reuses_stale_success(self):
        terminals=[{}, {'status':'unknown'},
                   {'status':'unknown','reason':'non_max_turns_terminal_error','abort_code':'other'},
                   {'status':'timeout','session_id':'session-outer'}]
        for stale_status in ('completed','idle','max_turns'):
            self.result['outer_native_status']=stale_status
            for terminal in terminals:
                with self.subTest(stale=stale_status,terminal=terminal):
                    with patch.object(n,'audit_terminal',return_value=terminal):
                        result=self.collect()
                    self.assertEqual(result['status'],'incomplete')
                    self.assertEqual(result['outer_native_status'],'unknown')
                    self.assertFalse(result['outer_budget_exhausted'])

    def test_terminal_must_match_existing_outer_session(self):
        for status in ('completed','max_turns'):
            with self.subTest(status=status):
                with patch.object(n,'audit_terminal',return_value={'status':status,'session_id':'session-child'}):
                    result=self.collect()
                self.assertEqual(result['status'],'incomplete')
                self.assertEqual(result['outer_session_id'],'session-outer')
                self.assertTrue(any('different outer Session' in p for p in result['completion_problems']))

    def test_missing_terminal_session_cannot_certify_completion(self):
        with patch.object(n,'audit_terminal',return_value={'status':'completed'}):
            self.assertEqual(self.collect()['status'],'incomplete')

    def test_evidenced_session_can_recover_unparsed_cli_outcome(self):
        self.result.pop('outer_session_id')
        self.result['outer_native_status']='unparsed_cli_exit'
        result=self.collect()
        self.assertEqual(result['status'],'completed')
        self.assertEqual(result['outer_session_id'],'session-outer')


if __name__=='__main__':
    unittest.main()
