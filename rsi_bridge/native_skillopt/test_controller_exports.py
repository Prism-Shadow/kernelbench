import copy
import json
import math
from pathlib import Path
import shlex
import sys
import unittest
from unittest.mock import patch as mock_patch

import candidate_budget as budget
import controller_exports as exports
import native_evidence
from records import RESULT_SCHEMA
from runtime_audit import audit_terminal, audit_thinking, normalize_usage
import skill_patch
from test_candidate_budget import FAKE_CLI
import test_skill_patch as skill_fixture


class ControllerExportTests(unittest.TestCase):
    def setUp(self):
        self.build()

    def build(self, *, noop=False, accepted=True, speedup=False):
        self.fx = skill_fixture.SkillPatchTests(methodName='runTest')
        self.fx.setUp()
        self.addCleanup(self.fx.doCleanups)
        self.episode, self.workspace = self.fx.episode, self.fx.workspace
        self.speedup = speedup
        self.initial_reward = 4. if speedup else .6
        if speedup:
            request = json.loads(self.fx.request.read_text())
            request['protocol_config']['optimization_reward'] = exports.SPEEDUP_REWARD
            self.fx.write(self.fx.request, request)
            protocol = skill_patch.protocol_fingerprint(request['protocol_config'])
            self.fx.binding = {'protocol_fingerprint': protocol,
                               'task_fingerprint': skill_patch.task_fingerprint(protocol, 'test-task', '6'*64, 0),
                               'request_sha256': exports.sha(self.fx.request)}
            self.fx.write(self.episode/'target/episode-binding.json', self.fx.binding)
        self.configs = {}
        self.real = self.fx.root/'fake_evaluator.py'
        self.real.write_text(FAKE_CLI)
        self.reference = self.fx.root/'fake_reference.py'
        self.reference.write_text('# test reference, no GPU\n')
        self.stage('initial', 0, self.initial_reward)
        self.stage('rollout', 1, 9. if speedup else .55)
        if noop:
            self.fx.write(self.fx.ops, [])
        self.receipt = self.fx.apply()
        if noop:
            self.stage_reuse()
        else:
            self.stage('selection', 1, (8. if accepted else 3.) if speedup else (.65 if accepted else .5))
        self.outer_trace = self.episode/'private-runtime/traces/session-outer_001.jsonl'
        self.write_outer_trace()
        usage = {'summary': {'total': {'total': 30, 'requests': 1, 'cost': .1, 'hasUncosted': False}},
                 'groupBy': 'session', 'groups': [{'key': 'session-outer', 'cacheRead': 0,
                                                  'cacheWrite': 20, 'output': 10, 'total': 30}]}
        self.fx.write(self.episode/'outer-usage.json', usage)
        self.result = {'schema': RESULT_SCHEMA, 'status': 'incomplete', 'planned_rounds': 1,
                       'task_slug': 'test-task', 'protocol_fingerprint': self.fx.binding['protocol_fingerprint'],
                       'task_fingerprint': self.fx.binding['task_fingerprint'],
                       'outer_session_id': 'session-outer', 'outer_native_status': 'max_turns',
                       'outer_terminal_audit': audit_terminal(self.episode/'private-runtime'),
                       'outer_thinking_audit': audit_thinking(self.episode/'private-runtime'),
                       'official_toolkit_read_audit': native_evidence.audit_toolkit_reads(self.episode/'private-runtime'),
                       'measurements': [self.fx.stages[kind] for kind, _, _ in exports.STAGES],
                       'costs': {'outer': normalize_usage(usage), 'target': {'complete': True,
                                'cost_usd': math.fsum(row['target_cost']['cost_usd'] for row in self.fx.stages.values())}},
                       'candidate_budget': {'complete': True, 'limit': 10,
                                            'used': 2 if noop else 3}}
        self.fx.write(self.episode/'result.json', self.result)

    def trace(self, path, session):
        rows = [{'type': 'session_meta', 'payload': {'session_id': session}},
                {'timestamp': '2026-12-01T10:00:01Z', 'type': 'event_msg', 'payload': {'type': 'task_begin'}},
                {'timestamp': '2026-12-01T10:00:02Z', 'type': 'event_msg', 'payload': {'type': 'request_begin', 'thinking_level': 'max'}},
                {'timestamp': '2026-12-01T10:00:03Z', 'type': 'event_msg', 'payload': {'type': 'request_end'}},
                {'timestamp': '2026-12-01T10:00:04Z', 'type': 'event_msg', 'payload': {'type': 'task_end'}}]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('\n'.join(json.dumps(row) for row in rows)+'\n')

    def save(self, kind):
        self.fx.save_stage(kind)
        path = self.episode/'target/journals'/(self.fx.stages[kind]['candidate_id']+'.json')
        journal = json.loads(path.read_text())
        journal['target_state_tar_sha256'] = self.fx.stages[kind]['target_state_tar_sha256']
        self.fx.write(path, journal)

    def stage(self, kind, index, reward):
        slot = f'{kind}-r{index:02d}'
        trial = self.episode/'target/harbor_jobs'/slot/'trial'
        agent = trial/'agent'; agent.mkdir(parents=True)
        candidate = agent/'candidate.py'; candidate.write_text('# speed=2 '+kind+'\n')
        config = {'schema': budget.SCHEMA, 'stage': kind,
                  'limit': dict((k, cap) for k, _, cap in exports.STAGES)[kind],
                  'task_budget_total': 10, 'task_slug': 'test-task',
                  'episode_id': self.fx.binding['task_fingerprint'], 'real_cli': str(self.real),
                  'eval_args': {'ref': str(self.reference), 'backend': 'auto', 'precision': 'fp32',
                                'level': 1, 'build_dir': str(self.fx.root/'build')}, 'timeout_seconds': 2}
        self.configs[kind] = config
        config_path = agent/'fake-config.json'; self.fx.write(config_path, config)
        directory = agent/'candidate-budget'
        budget.submit(config_path, directory, candidate)
        budget.finalize(config_path, directory, candidate, allow_submit=False)
        report = budget.validate_budget_artifacts(directory, config)
        report['artifact_directory'] = str(directory)
        capture = agent/'candidate-capture.json'
        self.fx.write(capture, {'status': 'captured', 'sha256': exports.sha(candidate),
                               'stage': 'after_target_before_verifier'})
        self.trace(agent/'penguin/traces'/('session-'+kind+'_001.jsonl'), 'session-'+kind)
        metrics = {'compiled': True, 'correctness': True, 'speedup_eager': 2.,
                   'kernel_ms': 5., 'ref_eager_ms': 10.}
        if self.speedup:
            metrics.update(speedup_eager=reward, ref_eager_ms=5. * reward)
        verifier = trial/'verifier'; verifier.mkdir()
        raw = {'result': trial/'result.json', 'metrics': verifier/'kernelbench_metrics.json',
               'reward': verifier/'reward.json'}
        self.fx.write(raw['result'], {'finished_at': '2026-12-01T10:00:05Z'})
        self.fx.write(raw['metrics'], metrics)
        self.fx.write(raw['reward'], {'reward': 1. if self.speedup else reward})
        skill = self.episode/'target/states'/(slot+'.SKILL.md')
        skill.write_bytes(self.fx.candidate.read_bytes() if kind == 'selection' else self.fx.parent)
        archive = self.episode/'target/states'/(slot+'.tar.gz'); archive.write_bytes(b'fixed test tar '+kind.encode())
        accepted = kind == 'initial' or kind == 'selection' and reward > self.initial_reward
        retained = skill if accepted else self.episode/'target/states/initial-r00.SKILL.md'
        row = {'schema': 'kernelbench.native-target-measurement/v1',
               'status': 'completed', 'kind': kind, 'round': index, 'candidate_id': slot,
               'task_slug': 'test-task', 'protocol_fingerprint': self.fx.binding['protocol_fingerprint'],
               'task_fingerprint': self.fx.binding['task_fingerprint'],
               'skill_path': str(skill), 'skill_sha256': exports.sha(skill),
               'method_accepted': accepted, 'incumbent_reward_before': None if kind == 'initial' else self.initial_reward,
               'accepted_skill_path': str(retained), 'accepted_skill_sha256': exports.sha(retained),
               'reward': reward, 'accepted_reward_after': reward if accepted else self.initial_reward,
               'target_state_tar': str(archive), 'target_state_tar_sha256': exports.sha(archive),
               'raw_paths': {**{key: str(path) for key, path in raw.items()}, 'trial_dir': str(trial)},
               'raw_sha256': {key: exports.sha(path) for key, path in raw.items()},
               'candidate_source_path': str(candidate), 'candidate_source_sha256': exports.sha(candidate),
               'candidate_capture_record_path': str(capture), 'target_thinking_audit': {'passed': True},
               'target_cost': {'complete': True, 'cost_usd': .01, 'attempts': []},
               'candidate_budget': report, **metrics}
        self.fx.stages[kind] = row
        if self.speedup:
            row.update(reward_metric=exports.SPEEDUP_REWARD, evaluation_passed=True, verifier_reward=1., verifier_score_100=100.)
        self.save(kind)

    def stage_reuse(self):
        row = copy.deepcopy(self.fx.stages['initial'])
        skill = self.episode/'target/states/selection-r01.SKILL.md'; skill.write_bytes(self.fx.parent)
        archive = self.episode/'target/states/selection-r01.tar.gz'; archive.write_bytes(b'no-op state archive')
        row.update(kind='selection', round=1, candidate_id='selection-r01', method_accepted=False,
                   incumbent_reward_before=self.initial_reward, skill_path=str(skill), skill_sha256=exports.sha(skill),
                   target_state_tar=str(archive), target_state_tar_sha256=exports.sha(archive),
                   reused_from='initial-r00', target_cost={'complete': True, 'cost_usd': 0., 'attempts': []},
                   candidate_budget={'complete': True, 'stage': 'selection', 'limit': 3,
                                     'used': 0, 'remaining': 3, 'reused_from': 'initial-r00'})
        self.fx.stages['selection'] = row
        self.save('selection')

    def write_outer_trace(self, *, include_call=True, output_status='completed', abort='max_turns',
                          patch_arg_separator=' '):
        self.trace(self.outer_trace, 'session-outer')
        rows = [json.loads(line) for line in self.outer_trace.read_text().splitlines()]
        end = rows.pop()
        for name, suffix in (('skill', 'SKILL.md'), ('training', 'references/training.md')):
            rows.extend([
                {'type': 'model_msg', 'payload': {'type': 'tool_call', 'name': 'read_file', 'tool_call_id': name,
                     'arguments': json.dumps({'file_path': '/plugins/skillopt-rsi-toolkit/'+suffix})}},
                {'type': 'model_msg', 'payload': {'type': 'tool_call_output', 'tool_call_id': name,
                     'status': 'completed', 'output': '\n'.join(native_evidence.ANCHORS[name])}},
            ])
        if include_call:
            command = shlex.join([sys.executable, '-B', str(Path(skill_patch.__file__).resolve()), 'apply',
                                 '--episode', str(self.fx.request), '--operations', str(self.fx.ops),
                                 '--reflection', str(self.fx.reflection), '--candidate', str(self.fx.candidate)])
            command = command.replace(' --', patch_arg_separator + '--')
            output = {'status': 'applied', 'receipt_path': self.receipt['receipt_path'],
                      'receipt_sha256': exports.sha(self.receipt['receipt_path']),
                      'candidate_sha256': self.receipt['candidate_sha256'],
                      'operation_count': self.receipt['operation_count']}
            rows.extend([
                {'type': 'model_msg', 'payload': {'type': 'tool_call', 'tool_call_id': 'patch-call',
                    'name': 'exec_command', 'arguments': json.dumps({'cmd': command})}},
                {'type': 'model_msg', 'payload': {'type': 'tool_call_output', 'tool_call_id': 'patch-call',
                    'status': output_status, 'output': json.dumps(output)}},
            ])
        if abort:
            rows.append({'timestamp': '2026-12-01T10:00:03.500Z', 'type': 'event_msg',
                         'payload': {'type': 'abort', 'error_code': abort}})
        rows.append(end)
        self.outer_trace.write_text('\n'.join(json.dumps(row) for row in rows)+'\n')

    def export(self):
        with mock_patch.object(exports, 'candidate_config', side_effect=lambda request, kind: self.configs[kind]):
            return exports.export_episode(self.episode, self.result)

    def assert_no_exports(self):
        self.assertFalse((self.workspace/'learning-history.json').exists())
        self.assertFalse((self.workspace/'best_SKILL.md').exists())
        self.assertFalse((self.episode/'controller-exports/manifest.json').exists())

    def set_bounded_budget_abort(self, kind='selection', **metadata_overrides):
        row = self.fx.stages[kind]
        row['target_thinking_audit'] = {
            'passed': True, 'expected': 'max', 'request_count': 1,
        }
        path = Path(row['raw_paths']['result'])
        metadata = {
            'run_status': 'aborted', 'status': 'aborted', 'exit_code': 1,
            'timed_out': False, 'server_ready': True, 'n_sessions': 1,
            'session_id': 'session-'+kind, 'max_turns': 1, 'requests': 2,
        }
        metadata.update(metadata_overrides)
        raw = {
            'agent_result': {'metadata': metadata},
            'verifier_result': {'rewards': {'reward': row['reward']}},
            'exception_info': {
                'exception_type': 'NonZeroAgentExitCodeError',
                'exception_message': 'penguin run exited with status 1 (aborted)',
            },
            'agent_execution': {'finished_at': '2026-12-01T10:00:03Z'},
            'verifier': {'started_at': '2026-12-01T10:00:04Z',
                         'finished_at': '2026-12-01T10:00:05Z'},
            'finished_at': '2026-12-01T10:00:06Z',
        }
        self.fx.write(path, raw)
        row['raw_sha256']['result'] = exports.sha(path)
        self.save(kind)

    def test_bounded_request_abort_with_completed_verifier_exports(self):
        self.set_bounded_budget_abort()
        manifest = self.export()
        completion = manifest['audit_summary']['target_trial_completion']['selection']
        self.assertEqual(completion['kind'], 'bounded_request_budget_abort')
        self.assertEqual(completion['request_count'], completion['max_turns'])
        self.assertEqual(manifest['additional_api_calls'], 0)
        self.assertEqual(manifest['additional_gpu_evaluations'], 0)

    def test_other_agent_failures_and_timeouts_remain_refused(self):
        variants = (
            {'timed_out': True},
            {'max_turns': 2},
            {'exit_code': 2},
            {'server_ready': False},
        )
        for overrides in variants:
            with self.subTest(overrides=overrides):
                self.build()
                self.set_bounded_budget_abort(**overrides)
                with self.assertRaisesRegex(exports.ExportRefused, 'Harbor trial'):
                    self.export()
                self.assert_no_exports()

    def test_exports_recorded_acceptance_and_full_cost_without_mutating_result(self):
        original = copy.deepcopy(self.result)
        manifest = self.export()
        self.assertEqual(self.result, original)
        self.assertEqual(manifest['generated_by'], 'controller')
        self.assertFalse(manifest['native_export_completed'])
        self.assertEqual(manifest['native_terminal']['status'], 'max_turns')
        self.assertEqual(manifest['additional_api_calls'], 0)
        self.assertEqual(manifest['additional_gpu_evaluations'], 0)
        self.assertNotIn(str(self.episode/'result.json'), manifest['source_sha256'])
        self.assertEqual((self.workspace/'best_SKILL.md').read_bytes(), self.fx.candidate.read_bytes())
        history = json.loads((self.workspace/'learning-history.json').read_text())
        self.assertEqual(history['generated_by'], 'controller')
        self.assertEqual(history['costs'], self.result['costs'])
        self.assertEqual(history['stages'][2]['candidate']['reward'], .65)
        self.assertTrue(history['stages'][2]['retained_checkpoint']['method_accepted'])
        self.assertEqual(history['operations']['count'], 4)
        self.fx.write(self.episode/'result.json', {'collector_updated': True})
        self.assertEqual(self.export(), manifest)

    def test_rejected_candidate_exports_exact_initial_parent(self):
        self.build(accepted=False)
        self.export()
        self.assertEqual((self.workspace/'best_SKILL.md').read_bytes(), self.fx.parent)
        history = json.loads((self.workspace/'learning-history.json').read_text())
        self.assertEqual(history['stages'][2]['candidate']['reward'], .5)
        self.assertEqual(history['stages'][2]['retained_checkpoint']['accepted_reward_after'], .6)
        self.assertFalse(history['stages'][2]['retained_checkpoint']['method_accepted'])

    def test_original_native_exports_are_preserved_byte_for_byte(self):
        original_history = b'{"native":"partial history"}\n'
        original_best = b'Agent selected the wrong export\n'
        (self.workspace/'learning-history.json').write_bytes(original_history)
        (self.workspace/'best_SKILL.md').write_bytes(original_best)
        manifest = self.export()
        self.assertEqual((self.episode/'native-exports/learning-history.json').read_bytes(), original_history)
        self.assertEqual((self.episode/'native-exports/best_SKILL.md').read_bytes(), original_best)
        self.assertEqual(len(manifest['native_archive_sha256']), 2)
        self.assertEqual(self.export(), manifest)

    def test_patch_must_have_actual_successful_native_tool_evidence(self):
        for options in ({'include_call': False}, {'output_status': 'failed'}):
            with self.subTest(options=options):
                self.write_outer_trace(**options)
                with self.assertRaisesRegex(exports.ExportRefused, 'tool execution is unproven'):
                    self.export()
                self.assert_no_exports()

    def relocate_patch_helper_in_trace(self, *, same_bytes=True):
        relocated = self.fx.root/'relocated-skill-patch.py'
        blob = Path(skill_patch.__file__).read_bytes()
        relocated.write_bytes(blob if same_bytes else blob+b'\n# changed\n')
        rows = [json.loads(line) for line in self.outer_trace.read_text().splitlines()]
        for row in rows:
            event = row.get('payload', {})
            if event.get('type') == 'tool_call' and event.get('tool_call_id') == 'patch-call':
                arguments = json.loads(event['arguments'])
                arguments['cmd'] = arguments['cmd'].replace(
                    str(Path(skill_patch.__file__).resolve()), str(relocated.resolve()))
                event['arguments'] = json.dumps(arguments)
        self.outer_trace.write_text('\n'.join(json.dumps(row) for row in rows)+'\n')
        return relocated

    def test_relocated_identical_patch_helper_is_audited_by_hash(self):
        relocated = self.relocate_patch_helper_in_trace()
        manifest = self.export()
        evidence = manifest['native_patch_call']['evidence'][0]
        self.assertEqual(evidence['executed_helper_path'], str(relocated.resolve()))
        self.assertEqual(evidence['executed_helper_sha256'], exports.sha(skill_patch.__file__))

    def test_relocated_changed_patch_helper_is_refused(self):
        self.relocate_patch_helper_in_trace(same_bytes=False)
        with self.assertRaisesRegex(exports.ExportRefused, 'tool execution is unproven'):
            self.export()
        self.assert_no_exports()

    def test_timeout_or_wrong_outer_session_never_exports(self):
        self.result['outer_session_id'] = 'session-other'
        with self.assertRaisesRegex(exports.ExportRefused, 'terminal'):
            self.export()
        self.result['outer_session_id'] = 'session-outer'
        self.write_outer_trace(abort='timeout')
        with self.assertRaisesRegex(exports.ExportRefused, 'terminal'):
            self.export()
        self.assert_no_exports()

    def test_raw_verifier_tamper_prevents_export(self):
        path = Path(self.fx.stages['selection']['raw_paths']['reward'])
        self.fx.write(path, {'reward': .99})
        with self.assertRaisesRegex(exports.ExportRefused, 'digest mismatch'):
            self.export()
        self.assert_no_exports()

    def test_recorded_false_acceptance_is_not_corrected_or_promoted(self):
        self.fx.stages['selection']['method_accepted'] = False
        self.save('selection')
        with self.assertRaisesRegex(exports.ExportRefused, 'acceptance decision'):
            self.export()
        self.assert_no_exports()

    def test_selection_must_evaluate_the_receipted_skill(self):
        row = self.fx.stages['selection']
        Path(row['skill_path']).write_bytes(self.fx.parent)
        row['skill_sha256'] = row['accepted_skill_sha256'] = exports.sha(row['skill_path'])
        self.save('selection')
        with self.assertRaisesRegex(exports.ExportRefused, 'three measured Skills'):
            self.export()
        self.assert_no_exports()

    def test_ledger_counts_and_stage_caps_cannot_be_claimed_from_result(self):
        self.fx.stages['selection']['candidate_budget']['used'] = 4
        self.save('selection')
        with self.assertRaisesRegex(exports.ExportRefused, 'candidate budget is invalid'):
            self.export()
        self.assert_no_exports()

    def test_total_candidate_count_must_match_real_stage_ledgers(self):
        self.result['candidate_budget']['used'] = 10
        with self.assertRaisesRegex(exports.ExportRefused, 'candidate accounting'):
            self.export()
        self.assert_no_exports()

    def test_noop_selection_uses_zero_new_candidates_and_cost(self):
        self.build(noop=True)
        manifest = self.export()
        self.assertEqual(manifest['candidate_budget']['used'], 2)
        history = json.loads((self.workspace/'learning-history.json').read_text())
        self.assertEqual(history['operations']['count'], 0)
        self.assertEqual(history['stages'][2]['candidate_budget']['used'], 0)
        self.assertEqual(history['stages'][2]['target_cost']['cost_usd'], 0)
        self.assertEqual(history['stages'][2]['reused_from'], 'initial-r00')

    def test_repeated_export_refuses_to_repair_changed_generated_file(self):
        self.export()
        path = self.workspace/'best_SKILL.md'; path.write_bytes(b'tamper')
        with self.assertRaisesRegex(exports.ExportRefused, 'exported evidence changed'):
            self.export()
        self.assertEqual(path.read_bytes(), b'tamper')

    def test_repeated_export_refuses_later_trace_changes(self):
        self.export()
        with self.outer_trace.open('a') as stream:
            stream.write(json.dumps({'type': 'metadata', 'new': 'data'})+'\n')
        with self.assertRaisesRegex(exports.ExportRefused, 'source set changed'):
            self.export()

    def test_receipt_snapshot_tampering_cannot_be_archived(self):
        Path(self.receipt['reflection_snapshot_path']).write_text('{}\n')
        with self.assertRaisesRegex(skill_patch.PatchRefused, 'snapshot digest'):
            self.export()
        self.assert_no_exports()

    def test_interrupted_export_uses_same_sources_and_never_loses_native_files(self):
        original_native = b'{"native":"history"}\n'
        (self.workspace/'learning-history.json').write_bytes(original_native)
        original_put = skill_patch.put_new
        def interrupt(path, blob):
            if path.name == 'manifest.json':
                raise OSError('simulated interruption')
            return original_put(path, blob)
        with mock_patch.object(skill_patch, 'put_new', side_effect=interrupt):
            with self.assertRaises(OSError):
                self.export()
        self.assertEqual((self.episode/'native-exports/learning-history.json').read_bytes(), original_native)
        manifest = self.export()
        self.assertEqual(manifest['generated_by'], 'controller')
        self.assertEqual(self.export(), manifest)

    def test_forged_shell_echo_is_not_a_patch_tool_call(self):
        rows = [json.loads(line) for line in self.outer_trace.read_text().splitlines()]
        for row in rows:
            event = row.get('payload', {})
            if event.get('type') == 'tool_call' and event.get('tool_call_id') == 'patch-call':
                event['arguments'] = json.dumps({'cmd': 'echo fake_receipt'})
        self.outer_trace.write_text('\n'.join(json.dumps(row) for row in rows)+'\n')
        with self.assertRaisesRegex(exports.ExportRefused, 'tool execution is unproven'):
            self.export()
        self.assert_no_exports()

    def test_patch_call_with_posix_word_continuations_is_certified(self):
        self.write_outer_trace(patch_arg_separator=' \\\n  ')
        manifest = self.export()
        self.assertTrue(manifest['native_patch_call']['passed'])

    def test_speedup_reward_certifies_improvement_and_exports_candidate(self):
        self.build(speedup=True)
        self.export()
        history = json.loads((self.workspace/'learning-history.json').read_text())
        candidate = history['stages'][2]['candidate']
        self.assertEqual(candidate['reward'], 8.)
        self.assertEqual(candidate['verifier_reward'], 1.)
        self.assertEqual(candidate['reward_metric'], exports.SPEEDUP_REWARD)
        self.assertEqual((self.workspace/'best_SKILL.md').read_bytes(), self.fx.candidate.read_bytes())

    def test_speedup_reward_certifies_regression_and_noop(self):
        for noop in (False, True):
            with self.subTest(noop=noop):
                self.build(speedup=True, accepted=False, noop=noop)
                self.export()
                self.assertEqual((self.workspace/'best_SKILL.md').read_bytes(), self.fx.parent)

    def test_speedup_reward_tampering_is_rejected(self):
        self.build(speedup=True)
        self.fx.stages['selection']['reward'] = 80.
        self.save('selection')
        with self.assertRaisesRegex(exports.ExportRefused, 'actual verifier output'):
            self.export()
        self.assert_no_exports()

    def test_speedup_reward_provenance_tampering_is_rejected(self):
        self.build(speedup=True)
        self.fx.stages['selection']['verifier_reward'] = .5
        self.save('selection')
        with self.assertRaisesRegex(exports.ExportRefused, 'provenance'):
            self.export()
        self.assert_no_exports()

    def test_other_multiline_patch_commands_are_refused(self):
        for separator in ('\n  ', ' \\\\\n  ', ' && \\\n  '):
            with self.subTest(separator=repr(separator)):
                self.write_outer_trace(patch_arg_separator=separator)
                with self.assertRaisesRegex(exports.ExportRefused, 'tool execution is unproven'):
                    self.export()
                self.assert_no_exports()

    def failure_metrics(self, *, correct=False, null=False):
        row = self.fx.stages['selection']
        raw = {'compiled': correct, 'correctness': correct}
        if null:
            raw.update(kernel_ms=None, ref_eager_ms=None, speedup_eager=None)
        self.fx.write(Path(row['raw_paths']['metrics']), raw)
        self.fx.write(Path(row['raw_paths']['reward']), {'reward': 0.})
        parent = self.fx.stages['initial']
        row.update(compiled=correct, correctness=correct, kernel_ms=0., ref_eager_ms=0., speedup_eager=0.,
                   reward=0., method_accepted=False, accepted_reward_after=parent['reward'],
                   accepted_skill_path=parent['skill_path'], accepted_skill_sha256=parent['skill_sha256'])
        row['raw_sha256'] = {key: exports.sha(row['raw_paths'][key]) for key in ('result', 'metrics', 'reward')}
        self.save('selection')

    def test_failed_verifier_may_omit_timings_normalized_by_bridge(self):
        self.failure_metrics()
        self.export()
        history = json.loads((self.workspace/'learning-history.json').read_text())
        self.assertFalse(history['stages'][2]['candidate']['correctness'])
        self.assertEqual(history['stages'][2]['candidate']['kernel_ms'], 0.)
        self.assertEqual((self.workspace/'best_SKILL.md').read_bytes(), self.fx.parent)

    def test_correct_sample_missing_timings_and_explicit_null_still_refused(self):
        self.failure_metrics(correct=True)
        with self.assertRaisesRegex(exports.ExportRefused, 'actual verifier output'):
            self.export()
        self.assert_no_exports()
        self.failure_metrics(null=True)
        with self.assertRaisesRegex(exports.ExportRefused, 'actual verifier output'):
            self.export()
        self.assert_no_exports()

    def test_manifest_cannot_lose_output_seals_and_hide_export_tampering(self):
        manifest = self.export()
        path = Path(manifest['manifest_path'])
        data = json.loads(path.read_text()); data['generated_files'] = {}
        self.fx.write(path, data)
        with self.assertRaisesRegex(exports.ExportRefused, 'committed output/archive seals'):
            self.export()


if __name__ == '__main__':
    unittest.main()
