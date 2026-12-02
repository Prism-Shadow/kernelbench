import copy
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import candidate_budget
import native_runner
import records
import skill_patch
import target_bridge as bridge
from test_records import config


class FakeRunner:
    def __init__(self, values=None, fail=False, omit_metrics=False, retry=False):
        self.calls = []
        self.values = list(values or [(0.5, .8), (.7, 2), (.6, 1.5)])
        self.fail, self.omit_metrics, self.retry = fail, omit_metrics, retry
        self.thinking = 'max'
        self.export_candidate = True
        self.cost_complete = True
        self.interrupt_after_completion = False
        self.budget_writer = None

    def package_agent_state_tar(self, skill, agents, out):
        with tarfile.open(out, 'w:gz') as tf:
            for name, text in [('AGENTS.md', agents), ('skills/kernelbench-optimization/SKILL.md', skill)]:
                data = (text.rstrip()+'\n').encode()
                member = tarfile.TarInfo(name)
                member.size = len(data)
                tf.addfile(member, io.BytesIO(data))

    def run_harbor_trial(self, **kwargs):
        self.calls.append(kwargs)
        trial = kwargs['jobs_dir']/kwargs['job_name']/'trial__abc'
        (trial/'verifier').mkdir(parents=True)
        (trial/'agent/penguin/traces').mkdir(parents=True)
        result = {'finished_at':'2026-11-30T00:00:00Z',
                  'agent_result':{'cost_usd':.25,'n_input_tokens':123,'n_output_tokens':456,
                                  'metadata':{'cost_complete':self.cost_complete}}}
        (trial/'result.json').write_text(json.dumps(result))
        (trial/'agent/trajectory.json').write_text(json.dumps({'steps':[{'content':'real feedback','api_key':'private'}]}))
        if self.export_candidate:
            candidate=trial/'agent/candidate.py'
            candidate.write_text('class ModelNew: pass\n')
            (trial/'agent/candidate-capture.json').write_text(json.dumps({
                'schema':'kernelbench.candidate-capture/v1','status':'captured',
                'stage':'after_target_before_verifier','sha256':bridge.file_sha256(candidate)}))
        (trial/'agent/penguin/traces/session.jsonl').write_text(json.dumps({'type':'event_msg','payload':{'type':'request_begin','thinking_level':self.thinking}})+'\n')
        (trial/'agent/penguin-cost-by-session.json').write_text(json.dumps({
            'groupBy':'session','summary':{'total':{'cost':.25,'hasUncosted':False,'requests':1,'total':579}},
            'groups':[{'key':'session','cacheRead':0,'cacheWrite':123,'output':456,'total':579}]}))
        if self.budget_writer:
            self.budget_writer(trial)
        if self.fail:
            raise RuntimeError('simulated interrupted Harbor')
        reward, speed = self.values.pop(0)
        if not self.omit_metrics:
            (trial/'verifier/kernelbench_metrics.json').write_text(json.dumps({
                'compiled':True,'correctness':True,'speedup_eager':speed,
                'kernel_ms':2,'ref_eager_ms':2*speed,'error':None}))
        (trial/'verifier/reward.json').write_text(json.dumps({'reward':reward}))
        if self.interrupt_after_completion:
            raise RuntimeError('interrupted after Harbor finished')
        if self.retry:
            other=kwargs['jobs_dir']/(kwargs['job_name']+'_retry1')/'trial__retry'
            other.mkdir(parents=True)
            (other/'result.json').write_text(json.dumps({**result,'agent_result':{'cost_usd':.12,'metadata':{'cost_complete':True}}}))
        # Deliberately return false measurements; the bridge must use artifacts.
        return {'trial_dir':str(trial),'reward':999,'speedup_eager':999,
                'cost_usd':999,'wall_seconds':20,'llm_calls':8,
                'agent_ran':True,'infra_error':None}


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        for name in ['data/canonical_tasks/level1-001-test/environment','data/harbor_kit',
                     'legacy','adapter/penguin_agent','host_config','workspace',
                     'base/skills/kernelbench-optimization']:
            (self.root/name).mkdir(parents=True)
        (self.root/'base/AGENTS.md').write_text('# target\n')
        (self.root/'base/skills/kernelbench-optimization/SKILL.md').write_text('# initial\n')
        (self.root/'data/canonical_tasks/level1-001-test/task.toml').write_text('name="one"\n')
        (self.root/'data/canonical_tasks/level1-001-test/environment/model.py').write_text('# fixed reference task\n')
        (self.root/'data/harbor_kit/kb_eval_cli.py').write_text('# fixed evaluator CLI\n')
        (self.root/'legacy/run_rsi_kernelbench.py').write_text('# fake helper\n')
        for name in ['harbor','bundle']:
            (self.root/name).write_text('fixture')
        self.skill = self.root/'workspace/initial_SKILL.md'
        self.skill.write_text('# initial\n')
        self.candidate = self.root/'workspace/candidate_SKILL.md'
        self.candidate.write_text('# evolved\n')
        self.config = config()
        self.config['target']['budget']['candidate_submissions'] = {
            'total':10,'stage_limits':{'initial':3,'rollout':4,'selection':3}}
        self.config['adapter_tree_sha256'] = bridge.hash_tree(self.root/'adapter/penguin_agent')
        self.config['effective_target_adapter_sha256'] = bridge.hash_tree(self.root/'adapter/penguin_agent')
        self.config['initial_state']['target_sha256'] = bridge.hash_tree(self.root/'base')
        code = {p.name:bridge.file_sha256(p) for p in Path(bridge.__file__).parent.glob('*.py') if not p.name.startswith('test_')}
        code['target_runner'] = bridge.file_sha256(self.root/'legacy/run_rsi_kernelbench.py')
        self.config['code_sha256'] = records.canonical_sha256(code)
        self.request = dict(schema=bridge.REQUEST_SCHEMA,protocol_config=self.config,
                            task_slug='level1-001-test',task_source_sha256=bridge.hash_tree(self.root/'data/canonical_tasks/level1-001-test'),seed=0,
                            data_repo=str(self.root/'data'),legacy_runner_dir=str(self.root/'legacy'),harbor_bin=str(self.root/'harbor'),
                            install_bundle=str(self.root/'bundle'),adapter_dir=str(self.root/'adapter'),host_config_root=str(self.root/'host_config'),
                            project_id='default_project',workspace_dir=str(self.root/'workspace'),output_dir=str(self.root/'output'),
                            target_base_state=str(self.root/'base'),gpu_lock_file=str(self.root/'native-gpu0.lock'),gpu_id='0')
        self.request_path = self.root/'episode-request.json'
        self.save_request()
        self.runner = FakeRunner()
        # Legacy bridge tests isolate unrelated accounting/provenance behavior.
        # The integration class below removes both mocks and uses actual files,
        # the real budget validator, and the real bounded-patch transaction.
        self.budget_mock = patch.object(bridge,'candidate_budget_evidence',side_effect=lambda measured,d,kind: {
            'complete':True,'stage':kind,'limit':{'initial':3,'rollout':4,'selection':3}[kind],
            'used':1,'final_source_sha256':measured.get('candidate_source_sha256')})
        self.budget_mock.start();self.addCleanup(self.budget_mock.stop)
        self.receipt_mock = patch.object(skill_patch,'verify_receipt',side_effect=lambda *a,**k: {
            'candidate_sha256':bridge.file_sha256(self.receipt_skill)})
        self.receipt_mock.start();self.addCleanup(self.receipt_mock.stop)
        self.receipt_skill = self.skill

    def tearDown(self):
        self.temporary.cleanup()

    def save_request(self):
        self.request_path.write_text(json.dumps(self.request))

    def evaluate(self, kind='initial', index=0, skill=None):
        self.receipt_skill = skill or self.skill
        return bridge.evaluate(self.request_path,kind,index,skill or self.skill,runner_loader=lambda d:self.runner)

    def test_native_three_stage_flow_and_strict_selection(self):
        initial = self.evaluate()
        rollout = self.evaluate('rollout',1)
        selected = self.evaluate('selection',1,self.candidate)
        self.assertEqual(initial['reward'],.5)
        self.assertEqual(rollout['reward'],.7)
        self.assertTrue(selected['method_accepted'])
        # Selection is compared to the incumbent initial selection, not rollout.
        self.assertEqual(selected['incumbent_reward_before'],.5)
        self.assertEqual(selected['accepted_reward_after'],.6)
        self.assertEqual(len(self.runner.calls),3)
        for call in self.runner.calls:
            self.assertEqual(call['thinking'],'max')
            self.assertEqual(call['harness'],'penguin')
            self.assertEqual(call['max_turns'],8)
            with tarfile.open(call['agent_state_tar']) as tf:
                self.assertEqual(set(tf.getnames()),bridge.BASE_FILES)
        paths=[c['agent_state_tar'] for c in self.runner.calls]
        self.assertEqual(len(set(paths)),3)
        self.assertNotIn('raw_paths',selected)
        self.assertNotIn('verifier',json.dumps(selected))
        self.assertEqual(initial['cost']['cost_usd'],.25)
        trace=json.loads(Path(initial['trajectories'][0]).read_text())
        self.assertEqual(trace['steps'][0]['api_key'],'<redacted>')

    def test_tie_rejected_even_if_kernel_speed_is_faster(self):
        self.runner.values=[(.8,2),(.9,3),(.8,100)]
        self.evaluate()
        self.evaluate('rollout',1)
        feedback=self.evaluate('selection',1,self.candidate)
        self.assertFalse(feedback['method_accepted'])
        self.assertEqual(Path(feedback['accepted_skill_path']).read_text(),'# initial\n')
        measurement=json.loads((self.root/'output/measured/selection-r01.json').read_text())
        self.assertEqual(measurement['speedup_eager'],100)
        self.assertEqual(measurement['accepted_reward_after'],.8)

    def test_speedup_objective_accepts_improvement_above_old_ceiling(self):
        self.config['optimization_reward'] = bridge.SPEEDUP_REWARD
        self.save_request()
        self.runner.values = [(1., 4.), (1., 9.), (1., 8.)]
        initial = self.evaluate()
        self.evaluate('rollout', 1)
        selected = self.evaluate('selection', 1, self.candidate)
        self.assertEqual(initial['reward'], 4.)
        self.assertEqual(selected['reward'], 8.)
        self.assertEqual(selected['verifier_reward'], 1.)
        self.assertEqual(selected['reward_metric'], bridge.SPEEDUP_REWARD)
        self.assertNotIn('score_100', selected)
        self.assertTrue(selected['method_accepted'])
        self.assertEqual(selected['accepted_reward_after'], 8.)
        self.assertEqual(Path(selected['accepted_skill_path']).read_text(), '# evolved\n')
        repeated = self.evaluate('selection', 1, self.candidate)
        self.assertEqual(repeated, selected)
        self.assertEqual(len(self.runner.calls), 3)

    def test_speedup_objective_rejects_regression_above_old_ceiling(self):
        self.config['optimization_reward'] = bridge.SPEEDUP_REWARD
        self.save_request()
        self.runner.values = [(1., 8.), (1., 9.), (1., 4.)]
        self.evaluate()
        self.evaluate('rollout', 1)
        selected = self.evaluate('selection', 1, self.candidate)
        self.assertFalse(selected['method_accepted'])
        self.assertEqual(selected['accepted_reward_after'], 8.)

    def test_speedup_objective_tie_retains_parent(self):
        self.config['optimization_reward'] = bridge.SPEEDUP_REWARD
        self.save_request()
        self.runner.values = [(1., 4.), (1., 9.), (1., 4.)]
        self.evaluate()
        self.evaluate('rollout', 1)
        selected = self.evaluate('selection', 1, self.candidate)
        self.assertFalse(selected['method_accepted'])
        self.assertEqual(selected['accepted_reward_after'], 4.)

    def test_speedup_objective_noop_reuses_initial(self):
        self.config['optimization_reward'] = bridge.SPEEDUP_REWARD
        self.save_request()
        self.runner.values = [(1., 4.), (1., 9.)]
        initial = self.evaluate()
        self.evaluate('rollout', 1)
        selected = self.evaluate('selection', 1, self.skill)
        self.assertFalse(selected['method_accepted'])
        self.assertEqual(selected['reward'], initial['reward'])
        self.assertEqual(selected['verifier_reward'], 1.)
        self.assertEqual(len(self.runner.calls), 2)

    def test_speedup_objective_rejection_and_invalid_measurements(self):
        protocol = {'optimization_reward': bridge.SPEEDUP_REWARD}
        valid = {'compiled': True, 'correctness': True, 'speedup_eager': .5,
                 'kernel_ms': 2., 'ref_eager_ms': 1.}
        self.assertEqual(bridge.reward_fields(valid, .65, protocol)['reward'], .5)
        self.assertEqual(bridge.reward_fields(valid, 0., protocol)['reward'], 0.)
        rejected = {**valid, **bridge.reward_fields(valid, 0., protocol)}
        self.assertIsNone(records.select_best_correct([rejected]))
        failed = {'compiled': False, 'correctness': False}
        self.assertEqual(bridge.reward_fields(failed, 0., protocol)['reward'], 0.)
        for change in ({'speedup_eager': float('nan')}, {'speedup_eager': float('inf')},
                       {'kernel_ms': 0.}, {'speedup_eager': True},
                       {'stream_hack_detected': True}, {'correctness': False}):
            with self.subTest(change=change), self.assertRaises(bridge.BridgeError):
                bridge.reward_fields({**valid, **change}, 1., protocol)

    def test_repeated_completed_call_reuses_journal_without_new_charge(self):
        first=self.evaluate()
        second=self.evaluate()
        self.assertEqual(first,second)
        self.assertEqual(len(self.runner.calls),1)
        self.skill.write_text('# changed\n')
        with self.assertRaises(bridge.BridgeError):self.evaluate()
        self.assertEqual(len(self.runner.calls),1)

    def test_running_or_failed_journal_requires_recovery(self):
        self.runner.fail=True
        with self.assertRaises(RuntimeError):self.evaluate()
        self.runner.fail=False
        with self.assertRaises(bridge.RecoveryRequired):self.evaluate()
        self.assertEqual(len(self.runner.calls),1)
        failed=json.loads((self.root/'output/measured/initial-r00.json').read_text())
        self.assertEqual(failed['status'],'needs_recovery')
        self.assertEqual(failed['target_cost']['cost_usd'],.25)
        self.assertNotIn('reward',failed)

    def test_missing_verifier_is_not_scored_zero_or_completed(self):
        self.runner.omit_metrics=True
        with self.assertRaises(bridge.RecoveryRequired):self.evaluate()
        journal=json.loads((self.root/'output/journals/initial-r00.json').read_text())
        self.assertEqual(journal['status'],'needs_recovery')
        self.assertEqual(journal['target_cost']['cost_usd'],.25)

    def test_order_and_accepted_rollout_skill_enforced(self):
        with self.assertRaises(bridge.BridgeError):self.evaluate('selection',1,self.candidate)
        with self.assertRaises(bridge.BridgeError):self.evaluate('rollout',1)
        self.assertEqual(len(self.runner.calls),0)
        self.evaluate()
        with self.assertRaises(bridge.BridgeError):self.evaluate('rollout',1,self.candidate)
        self.assertEqual(len(self.runner.calls),1)

    def test_cross_episode_skill_and_changed_task_are_rejected(self):
        outside=self.root/'other_SKILL.md'
        outside.write_text('# initial\n')
        with self.assertRaises(bridge.BridgeError):self.evaluate(skill=outside)
        linked=self.root/'workspace/link.md'
        linked.symlink_to(outside)
        with self.assertRaises(bridge.BridgeError):self.evaluate(skill=linked)
        (self.root/'data/canonical_tasks/level1-001-test/task.toml').write_text('modified')
        with self.assertRaises(bridge.BridgeError):self.evaluate()
        self.assertEqual(len(self.runner.calls),0)

    def test_extra_memory_cannot_enter_target_state(self):
        (self.root/'base/memory.json').write_text('{"previous_task":true}')
        with self.assertRaises(bridge.BridgeError):self.evaluate()
        self.assertEqual(len(self.runner.calls),0)

    def test_multi_round_and_nonmax_fail_closed(self):
        for mutation in ('rounds','thinking'):
            with self.subTest(mutation=mutation):
                self.request['protocol_config']=copy.deepcopy(self.config)
                if mutation=='rounds':self.request['protocol_config']['rounds']=3
                else:self.request['protocol_config']['target']['thinking']='medium'
                self.save_request()
                with self.assertRaises(bridge.BridgeError):self.evaluate()
        self.assertEqual(len(self.runner.calls),0)

    def test_retry_costs_are_included(self):
        self.runner.retry=True
        feedback=self.evaluate()
        self.assertEqual(feedback['cost']['cost_usd'],.37)
        self.assertTrue(feedback['cost']['complete'])

    def test_corrupt_completed_measurement_not_reused(self):
        self.evaluate()
        measurement=self.root/'output/measured/initial-r00.json'
        value=json.loads(measurement.read_text())
        value['reward']=1
        measurement.write_text(json.dumps(value))
        with self.assertRaises(bridge.RecoveryRequired):self.evaluate()
        self.assertEqual(len(self.runner.calls),1)

    def test_changed_request_binding_cannot_share_output(self):
        self.evaluate()
        self.request['seed']=1
        self.save_request()
        with self.assertRaises(bridge.BridgeError):self.evaluate()
        self.assertEqual(len(self.runner.calls),1)

    def test_actual_nonmax_trace_blocks_completion(self):
        self.runner.thinking='medium'
        with self.assertRaises(bridge.RecoveryRequired):self.evaluate()
        measured=json.loads((self.root/'output/measured/initial-r00.json').read_text())
        self.assertEqual(measured['status'],'needs_recovery')
        self.assertFalse(measured['target_thinking_audit']['passed'])
        self.assertEqual(measured['reward'],.5)
        self.assertEqual(measured['target_cost']['cost_usd'],.25)

    def test_correct_candidate_must_be_exported(self):
        self.runner.export_candidate=False
        with self.assertRaises(bridge.RecoveryRequired):self.evaluate()
        measured=json.loads((self.root/'output/measured/initial-r00.json').read_text())
        self.assertEqual(measured['status'],'needs_recovery')
        self.assertFalse(measured['candidate_source_available'])

    def test_metadata_incomplete_cost_overrides_priced_ledger(self):
        self.runner.cost_complete=False
        result=self.evaluate()
        self.assertEqual(result['cost']['status'],'lower_bound')
        measured=json.loads((self.root/'output/measured/initial-r00.json').read_text())
        self.assertEqual(measured['target_cost']['tokens']['input'],123)
        self.assertEqual(measured['target_cost']['tokens']['output'],456)
        self.assertFalse(measured['target_cost']['complete'])

    def test_adapter_source_hash_and_native_import_environment(self):
        cache=self.root/'adapter/penguin_agent/__pycache__'
        cache.mkdir()
        (cache/'cached.pyc').write_bytes(b'ignored cache')
        request=bridge.load_request(self.request_path)
        with bridge._environment(request):
            self.assertEqual(os.environ['ADAPTER_DIR'],f'{bridge.HERE}:{(self.root/"adapter").resolve()}')
            self.assertIn(str(bridge.HERE),os.environ['PYTHONPATH'].split(':'))
        (self.root/'adapter/penguin_agent/agent.py').write_text('# changed adapter')
        with self.assertRaises(bridge.BridgeError):bridge.load_request(self.request_path)

    def test_shared_host_adapter_is_the_effective_adapter(self):
        self.assertEqual(self.config['adapter_tree_sha256'],
                         self.config['effective_target_adapter_sha256'])
        bridge.load_request(self.request_path)

    def test_candidate_seed_locks_actual_evaluator_and_task_reference(self):
        request=bridge.load_request(self.request_path)
        seed=bridge.candidate_config(request,'initial')
        self.assertEqual(seed['real_cli_sha256'],bridge.file_sha256(self.root/'data/harbor_kit/kb_eval_cli.py'))
        self.assertEqual(seed['reference_sha256'],bridge.file_sha256(
            self.root/'data/canonical_tasks/level1-001-test/environment/model.py'))
        self.assertEqual(seed['timeout_seconds'],180)
        self.assertEqual(seed['eval_args']['level'],1)

    def test_target_tar_is_deterministic_and_preserves_exact_bytes(self):
        skill=b'# skill\r\nUnicode: \xe4\xb8\xad\xe6\x96\x87\n  \t\n\n'
        agents=b'# AGENTS\r\ntrailing spaces  \t'
        first=bridge.package_target_state_tar(skill,agents,self.root/'first.tar.gz')
        second=bridge.package_target_state_tar(skill,agents,self.root/'different-name.tar.gz')
        self.assertEqual(first.read_bytes(),second.read_bytes())
        with tarfile.open(first) as archive:
            self.assertEqual(set(archive.getnames()),bridge.BASE_FILES)
            self.assertEqual(archive.extractfile('AGENTS.md').read(),agents)
            self.assertEqual(archive.extractfile('skills/kernelbench-optimization/SKILL.md').read(),skill)
            for member in archive.getmembers():
                self.assertEqual((member.uid,member.gid,member.mtime,member.uname,member.gname),(0,0,0,'',''))
                self.assertEqual(member.mode,0o644)

    def test_evaluate_never_uses_legacy_state_normalization(self):
        def forbidden(*args,**kwargs):
            raise AssertionError('Legacy state helper must never be used')
        self.runner.package_agent_state_tar=forbidden
        self.evaluate()
        self.evaluate('rollout',1)
        exact=b'# evolved\n\n  \t'
        self.candidate.write_bytes(exact)
        self.evaluate('selection',1,self.candidate)
        with tarfile.open(self.runner.calls[-1]['agent_state_tar']) as archive:
            self.assertEqual(archive.extractfile('skills/kernelbench-optimization/SKILL.md').read(),exact)

    def test_unchanged_selection_reuses_initial_without_target_request_or_cost(self):
        initial=self.evaluate()
        self.evaluate('rollout',1)
        selected=self.evaluate('selection',1,self.skill)
        self.assertEqual(len(self.runner.calls),2)
        self.assertEqual(selected['reward'],initial['reward'])
        self.assertFalse(selected['method_accepted'])
        self.assertEqual(selected['reused_from'],'initial-r00')
        self.assertEqual(selected['cost'],{'cost_usd':0.,'complete':True,'status':'known'})
        measured=json.loads((self.root/'output/measured/selection-r01.json').read_text())
        self.assertEqual(measured['target_cost']['attempts'],[])
        self.assertEqual(measured['candidate_budget']['used'],0)
        self.assertEqual(measured['candidate_budget']['stage'],'selection')
        self.assertEqual(measured['n_input_tokens'],0)
        self.assertEqual(measured['candidate_source_sha256'],initial['candidate_source_sha256'])
        self.assertTrue(measured['target_thinking_audit']['passed'])
        self.assertEqual(self.evaluate('selection',1,self.skill),selected)
        self.assertEqual(len(self.runner.calls),2)

    def test_recover_completed_artifacts_never_relaunches_target(self):
        self.runner.interrupt_after_completion=True
        with self.assertRaises(RuntimeError):self.evaluate()
        result=bridge.recover(self.request_path,'initial',0)
        self.assertEqual(result['status'],'completed')
        self.assertEqual(result['reward'],.5)
        self.assertEqual(result['cost']['cost_usd'],.25)
        self.assertEqual(len(self.runner.calls),1)
        journal=json.loads((self.root/'output/journals/initial-r00.json').read_text())
        self.assertIn('recovered_at_utc',journal)
        self.assertEqual(bridge.recover(self.request_path,'initial',0),result)
        self.assertEqual(len(self.runner.calls),1)

    def test_recover_rejects_incomplete_artifacts_and_tampered_state(self):
        self.runner.fail=True
        with self.assertRaises(RuntimeError):self.evaluate()
        with self.assertRaises(bridge.RecoveryRequired):bridge.recover(self.request_path,'initial',0)
        self.assertEqual(len(self.runner.calls),1)
        (self.root/'output/states/initial-r00.tar.gz').write_bytes(b'tampered state')
        with self.assertRaises(bridge.RecoveryRequired):bridge.recover(self.request_path,'initial',0)
        self.assertEqual(len(self.runner.calls),1)


class CandidateBudgetIntegrationTests(unittest.TestCase):
    """Real budget journals/validator and patch receipts; only GPU CLI is fake."""
    save_request = BridgeTests.save_request
    evaluate = BridgeTests.evaluate
    tearDown = BridgeTests.tearDown

    def setUp(self):
        BridgeTests.setUp(self)
        self.budget_mock.stop();self.receipt_mock.stop()
        parent='# initial\n<!-- SLOW_UPDATE_START -->\n<!-- SLOW_UPDATE_END -->\n'
        self.skill.write_text(parent)
        (self.root/'base/skills/kernelbench-optimization/SKILL.md').write_text(parent)
        self.config['initial_state']['target_sha256']=bridge.hash_tree(self.root/'base')
        self.request['output_dir']=str(self.root/'target')
        self.save_request()
        self.real_cli=self.root/'fake_developer_cli.py'
        self.real_cli.write_text('''import json,sys
from pathlib import Path
assert sys.argv[1] == 'bench'
assert Path(sys.argv[2]).read_bytes()
print(json.dumps({'compiled':True,'correctness':True,'static_check_valid':True,
 'performance':{'kernel_ms':1.,'ref_eager_ms':2.,'speedup_over_eager':2.}}))
''')
        self.reference=self.root/'fixed_model.py';self.reference.write_text('# fake fixed task\n')
        original_config=bridge.candidate_config
        def local_config(d,kind):
            c=original_config(d,kind)
            c.update(real_cli=str(self.real_cli))
            c['eval_args']={**c['eval_args'],'ref':str(self.reference),'build_dir':str(self.root/'fake-build')}
            c['real_cli_sha256']=bridge.file_sha256(self.real_cli)
            c['reference_sha256']=bridge.file_sha256(self.reference)
            return c
        mock=patch.object(bridge,'candidate_config',side_effect=local_config)
        mock.start();self.addCleanup(mock.stop)
        self.stage_attempts={'initial':3,'rollout':4,'selection':3}
        self.budget_directories={}
        self.after_budget=None
        def write_budget(trial):
            stage=os.environ['KB_CANDIDATE_STAGE']
            seed=Path(os.environ['KB_CANDIDATE_BUDGET_SEED'])
            target=trial/'agent/candidate-budget';source=trial/'agent/candidate.py'
            for _ in range(self.stage_attempts[stage]):
                candidate_budget.submit(seed,target,source)
            candidate_budget.finalize(seed,target,source)
            self.budget_directories[stage]=target
            if self.after_budget:self.after_budget(stage,target)
        self.runner.budget_writer=write_budget

    def measured(self,kind):
        return json.loads((self.root/'target/measured'/f'{kind}-r{0 if kind=="initial" else 1:02d}.json').read_text())

    def apply_skill(self, *, unchanged=False):
        self.candidate.unlink(missing_ok=True)
        ops=self.root/'workspace/ops.json'
        ops.write_text(json.dumps([] if unchanged else [{'op':'replace','old_text':'# initial','new_text':'# evolved'}]))
        reflection=self.root/'workspace/reflection.json'
        reflection.write_text(json.dumps({'evidence':'native Agent test reflection','changes':'a bounded replacement'}))
        return skill_patch.apply_patch(self.request_path,ops,reflection,self.candidate)

    def test_all_stages_use_real_evidence_and_total_is_ten(self):
        self.evaluate();self.evaluate('rollout',1);receipt=self.apply_skill()
        self.evaluate('selection',1,self.candidate)
        rows=[self.measured(kind) for kind in ('initial','rollout','selection')]
        self.assertEqual([row['candidate_budget']['used'] for row in rows],[3,4,3])
        self.assertEqual(sum(row['candidate_budget']['used'] for row in rows),10)
        for row in rows:
            proof=row['candidate_budget']
            self.assertTrue(proof['complete']);self.assertEqual(len(proof['manifest_sha256']),64)
            self.assertEqual(proof['final_source_sha256'],row['candidate_source_sha256'])
            self.assertTrue(all(a['status']=='completed' for a in proof['attempts']))
        self.assertEqual(receipt['candidate_sha256'],rows[-1]['skill_sha256'])
        self.assertEqual(len(self.runner.calls),3)
        identity=bridge.load_request(self.request_path)
        result={'protocol_fingerprint':identity['_protocol_fingerprint'],'task_fingerprint':identity['_task_fingerprint']}
        summary=native_runner.revalidate_candidate_budgets(self.root,{row['kind']:row for row in rows},result)
        self.assertTrue(summary['complete']);self.assertEqual(summary['used'],10)
        self.assertEqual(summary['stage_limits'],{'initial':3,'rollout':4,'selection':3})
        with self.assertRaisesRegex(ValueError,'identity'):
            native_runner.revalidate_candidate_budgets(self.root,{row['kind']:row for row in rows},
                {**result,'protocol_fingerprint':'0'*64})

    def test_changed_selection_without_receipt_never_launches_target(self):
        self.evaluate();self.evaluate('rollout',1)
        with self.assertRaises(skill_patch.PatchRefused):self.evaluate('selection',1,self.candidate)
        self.assertEqual(len(self.runner.calls),2)
        self.assertFalse((self.root/'target/journals/selection-r01.json').exists())

    def test_changed_selection_must_match_exact_receipt_candidate(self):
        self.evaluate();self.evaluate('rollout',1);self.apply_skill()
        self.candidate.write_text('# unrecorded edit\n')
        with self.assertRaises((skill_patch.PatchRefused,bridge.BridgeError)):
            self.evaluate('selection',1,self.candidate)
        self.assertEqual(len(self.runner.calls),2)

    def test_noop_receipt_reuses_initial_with_zero_selection_attempts(self):
        first=self.evaluate();self.evaluate('rollout',1);receipt=self.apply_skill(unchanged=True)
        selected=self.evaluate('selection',1,self.candidate)
        self.assertTrue(receipt['unchanged']);self.assertEqual(selected['reward'],first['reward'])
        self.assertEqual(self.measured('selection')['candidate_budget']['used'],0)
        self.assertEqual(self.measured('selection')['target_cost']['cost_usd'],0.)
        self.assertEqual(sum(self.measured(k)['candidate_budget']['used'] for k in ('initial','rollout','selection')),7)
        self.assertEqual(len(self.runner.calls),2)
        self.assertNotIn('selection',self.budget_directories)
        identity=bridge.load_request(self.request_path)
        summary=native_runner.revalidate_candidate_budgets(self.root,
            {kind:self.measured(kind) for kind in ('initial','rollout','selection')},
            {'protocol_fingerprint':identity['_protocol_fingerprint'],'task_fingerprint':identity['_task_fingerprint']})
        self.assertTrue(summary['complete']);self.assertEqual(summary['used'],7)

    def test_tampered_budget_source_cannot_publish_completed_measurement(self):
        def tamper(stage,path):(path/'attempts/attempt-0001/source.py').write_text('tampered')
        self.after_budget=tamper
        with self.assertRaises((candidate_budget.BudgetError,bridge.RecoveryRequired)):self.evaluate()
        self.assertEqual(self.measured('initial')['status'],'needs_recovery')
        journal=json.loads((self.root/'target/journals/initial-r00.json').read_text())
        self.assertEqual(journal['status'],'needs_recovery')
        self.assertEqual(journal['target_cost']['cost_usd'],.25)
        with self.assertRaises(bridge.RecoveryRequired):self.evaluate()
        self.assertEqual(len(self.runner.calls),1)

    def test_running_budget_evidence_cannot_be_completed(self):
        def incomplete(stage,path):
            ledger=candidate_budget.read_json(path/'ledger.json')
            last=ledger['attempts'][-1];last['status']='running';last.pop('result_sha256')
            (path/'attempts'/last['attempt_id']/'result.json').unlink()
            candidate_budget.atomic_json(path/'ledger.json',ledger)
        self.after_budget=incomplete
        with self.assertRaises((candidate_budget.BudgetError,bridge.RecoveryRequired)):self.evaluate()
        self.assertEqual(self.measured('initial')['status'],'needs_recovery')
        self.assertEqual(len(self.runner.calls),1)

    def test_same_slot_is_idempotent_with_real_budget_ledger(self):
        first=self.evaluate()
        ledger=self.budget_directories['initial']/'ledger.json';before=ledger.read_bytes()
        self.assertEqual(self.evaluate(),first)
        self.assertEqual(len(self.runner.calls),1);self.assertEqual(before,ledger.read_bytes())

    def test_cached_completion_rechecks_budget_integrity(self):
        self.evaluate()
        source=self.budget_directories['initial']/'attempts/attempt-0001/source.py'
        source.write_text('post-completion tamper')
        with self.assertRaises((candidate_budget.BudgetError,bridge.RecoveryRequired)):
            self.evaluate()
        self.assertEqual(len(self.runner.calls),1)

    def test_prior_budget_tamper_blocks_next_stage_before_new_charge(self):
        self.evaluate()
        source=self.budget_directories['initial']/'attempts/attempt-0001/source.py'
        source.write_text('post-completion tamper')
        with self.assertRaises((candidate_budget.BudgetError,bridge.RecoveryRequired)):
            self.evaluate('rollout',1)
        self.assertEqual(len(self.runner.calls),1)

    def test_changed_stage_allocation_is_not_the_same_protocol(self):
        original=records.protocol_fingerprint(self.config)
        self.config['target']['budget']['candidate_submissions']['stage_limits']['initial']=4
        self.assertNotEqual(records.protocol_fingerprint(self.config),original)
        self.save_request()
        with self.assertRaisesRegex(bridge.BridgeError,'3/4/3'):self.evaluate()
        self.assertEqual(len(self.runner.calls),0)


if __name__=='__main__':
    unittest.main()
