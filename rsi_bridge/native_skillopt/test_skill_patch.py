import copy
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import skill_patch as sp


class SkillPatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.episode = self.root/'episode'
        self.workspace = self.episode/'workspace'
        self.workspace.mkdir(parents=True)
        for directory in ('states', 'measured', 'journals'):
            (self.episode/'target'/directory).mkdir(parents=True)
        (self.episode/'target/episode.lock').touch()
        self.parent = (b'---\nname: test\nversion: baseline-1\n---\n'
                       b'First rule.\nDelete this rule.\nLast rule.\n'
                       +sp.SLOW_START.encode()+b'\n'+sp.SLOW_END.encode()+b'\n')
        config = {'method': 'skillopt', 'rounds': 1,
                  'outer': {'model': 'test/outer', 'thinking': 'max', 'budget': {'max_turns': 40}},
                  'target': {'model': 'test/target', 'thinking': 'max', 'budget': {'max_turns': 8}},
                  'toolkit': {'package': 'test', 'version': 'test', 'sha256': '1'*64},
                  'penguin_cli_version': 'test', 'code_sha256': '2'*64,
                  'gpu': {'model': 'test A100'},
                  'verifier': {'sha256': '3'*64, 'settings': {}},
                  'initial_state': {'outer_sha256': '4'*64, 'target_sha256': '5'*64}}
        self.request = self.episode/'episode-request.json'
        self.write(self.request, {'schema': 'kernelbench.native-episode-request/v1',
                    'protocol_config': config, 'task_slug': 'test-task',
                    'task_source_sha256': '6'*64, 'seed': 0,
                    'workspace_dir': str(self.workspace), 'output_dir': str(self.episode/'target')})
        protocol = sp.protocol_fingerprint(config)
        task = sp.task_fingerprint(protocol, 'test-task', '6'*64, 0)
        self.binding = {'protocol_fingerprint': protocol, 'task_fingerprint': task,
                        'request_sha256': sp.digest(self.request.read_bytes())}
        self.write(self.episode/'target/episode-binding.json', self.binding)
        self.stages = {}
        for kind, index in (('initial', 0), ('rollout', 1)):
            path = self.episode/'target/states'/f'{kind}-r{index:02d}.SKILL.md'
            path.write_bytes(self.parent)
            row = {'schema': 'kernelbench.native-target-measurement/v1',
                   'status': 'completed', 'kind': kind, 'round': index,
                   'candidate_id': f'{kind}-r{index:02d}', 'task_slug': 'test-task',
                   'protocol_fingerprint': protocol, 'task_fingerprint': task,
                   'skill_path': str(path), 'skill_sha256': sp.digest(self.parent),
                   'method_accepted': kind == 'initial',
                   'accepted_skill_path': str(self.episode/'target/states/initial-r00.SKILL.md'),
                   'accepted_skill_sha256': sp.digest(self.parent)}
            self.stages[kind] = row
            self.save_stage(kind)
        self.ops = self.workspace/'operations.json'
        self.reflection = self.workspace/'reflection.json'
        self.candidate = self.workspace/'candidate_SKILL.md'
        self.operations = [
            {'op': 'replace', 'old_text': 'version: baseline-1', 'new_text': 'version: candidate-1'},
            {'op': 'replace', 'old_text': 'First rule.', 'new_text': 'Improved first rule.'},
            {'op': 'delete', 'old_text': 'Delete this rule.\n'},
            {'op': 'add', 'anchor': sp.SLOW_START, 'position': 'before', 'text': 'New rule.\n'},
        ]
        self.write(self.ops, self.operations)
        self.write(self.reflection, {'generated_by': 'native_optimizer',
                                    'analysis': {'success': ['initial'], 'failure': ['rollout']},
                                    'ranked_operations': [1, 2, 3, 4]})

    def write(self, path, value):
        path.write_bytes(sp.json_bytes(value))

    def save_stage(self, kind):
        row = self.stages[kind]
        name = row['candidate_id']+'.json'
        path = self.episode/'target/measured'/name
        self.write(path, row)
        self.write(self.episode/'target/journals'/name,
                   {**self.binding, 'status': 'completed', 'kind': kind, 'round': row['round'],
                    'skill_sha256': row['skill_sha256'], 'measured_sha256': sp.digest(path.read_bytes())})

    def apply(self, **changes):
        args = {'episode_request': self.request, 'operations_path': self.ops,
                'reflection_path': self.reflection, 'candidate_path': self.candidate}
        args.update(changes)
        return sp.apply_patch(**args)

    def assert_unpublished(self):
        self.assertFalse(self.candidate.exists())
        self.assertFalse((self.episode/'patch/receipt.json').exists())

    def test_four_explicit_operations_include_version_and_preserve_exact_bytes(self):
        original = {str(p): p.read_bytes() for p in (self.request, self.ops, self.reflection,
                    self.episode/'target/states/initial-r00.SKILL.md')}
        receipt = self.apply()
        expected = self.parent.replace(b'baseline-1', b'candidate-1').replace(
            b'First rule.', b'Improved first rule.').replace(b'Delete this rule.\n', b'').replace(
            sp.SLOW_START.encode(), b'New rule.\n'+sp.SLOW_START.encode())
        self.assertEqual(self.candidate.read_bytes(), expected)
        self.assertEqual(receipt['operation_count'], 4)
        self.assertEqual(receipt['candidate_sha256'], sp.digest(expected))
        self.assertEqual(receipt['parent_sha256'], sp.digest(self.parent))
        self.assertEqual(receipt['reflection_sha256'], sp.digest(self.reflection.read_bytes()))
        self.assertEqual(receipt['operations_sha256'], sp.canonical_sha256(self.operations))
        self.assertEqual(receipt, sp.verify_receipt(self.request))
        self.assertEqual(receipt['additional_model_calls'], 0)
        self.assertFalse(receipt['acceptance_decided'])
        for path, blob in original.items():
            self.assertEqual(Path(path).read_bytes(), blob)

    def test_zero_operations_preserves_exact_parent_and_repeats_after_selection(self):
        self.write(self.ops, [])
        receipt = self.apply()
        self.assertEqual(receipt['operation_count'], 0)
        self.assertTrue(receipt['unchanged'])
        self.assertEqual(self.candidate.read_bytes(), self.parent)
        self.write(self.episode/'target/journals/selection-r01.json', {'status': 'completed'})
        self.assertEqual(self.apply(), receipt)
        self.assertEqual(sp.verify_receipt(self.request), receipt)

    def test_five_operations_refused_including_a_version_change(self):
        self.write(self.ops, self.operations+[{'op': 'delete', 'old_text': 'Last rule.\n'}])
        with self.assertRaisesRegex(sp.PatchRefused, 'at most four'):
            self.apply()
        self.assert_unpublished()

    def test_operations_wrapper_and_ordered_anchors(self):
        operations = [{'op': 'replace', 'old_text': 'First rule.', 'new_text': 'Unique new anchor.'},
                      {'op': 'add', 'anchor': 'Unique new anchor.', 'position': 'after', 'text': '\nThen do this.'}]
        self.write(self.ops, {'schema': sp.OPERATIONS_SCHEMA, 'operations': operations})
        receipt = self.apply()
        self.assertEqual(receipt['operation_count'], 2)
        self.assertIn(b'Unique new anchor.\nThen do this.', self.candidate.read_bytes())
        self.assertIn(b'version: baseline-1', self.candidate.read_bytes())

    def test_ambiguous_missing_and_overlapping_anchors_refused(self):
        for old in ('rule.', 'absent text'):
            with self.subTest(old=old):
                self.write(self.ops, [{'op': 'delete', 'old_text': old}])
                with self.assertRaisesRegex(sp.PatchRefused, 'absent or ambiguous'):
                    self.apply()
                self.assert_unpublished()
        parent = b'aaa\n'+sp.SLOW_START.encode()+b'\n'+sp.SLOW_END.encode()
        with self.assertRaisesRegex(sp.PatchRefused, 'ambiguous'):
            sp.replay(parent, [{'op': 'replace', 'old_text': 'aa', 'new_text': 'b'}])

    def test_slow_block_changes_or_duplicate_markers_refused(self):
        unsafe = [
            {'op': 'delete', 'old_text': sp.SLOW_START},
            {'op': 'replace', 'old_text': sp.SLOW_END, 'new_text': 'changed'},
            {'op': 'add', 'anchor': sp.SLOW_START, 'position': 'after', 'text': '\nnew slow guidance'},
            {'op': 'add', 'anchor': 'First rule.', 'position': 'before', 'text': sp.SLOW_START},
        ]
        for operation in unsafe:
            with self.subTest(operation=operation['op']):
                self.write(self.ops, [operation])
                with self.assertRaises(sp.PatchRefused):
                    self.apply()
                self.assert_unpublished()

    def test_patch_is_idempotent_and_different_inputs_cannot_make_second_update(self):
        receipt = self.apply()
        before = (self.episode/'patch/receipt.json').read_bytes()
        self.assertEqual(self.apply(), receipt)
        self.assertEqual((self.episode/'patch/receipt.json').read_bytes(), before)
        self.write(self.ops, [])
        with self.assertRaisesRegex(sp.PatchRefused, 'already used different inputs'):
            self.apply()
        self.assertEqual((self.episode/'patch/receipt.json').read_bytes(), before)
        self.assertEqual(sp.verify_receipt(self.request), receipt)

    def test_changed_input_path_refused_even_with_identical_bytes(self):
        receipt = self.apply()
        duplicate = self.workspace/'different-reflection.json'
        duplicate.write_bytes(self.reflection.read_bytes())
        with self.assertRaisesRegex(sp.PatchRefused, 'different inputs'):
            self.apply(reflection_path=duplicate)
        self.assertEqual(sp.verify_receipt(self.request), receipt)

    def test_snapshot_allows_collector_to_read_original_reflection_after_note_update(self):
        receipt = self.apply()
        reflection_original = self.reflection.read_bytes()
        self.write(self.reflection, {'later_native_note': 'selection finished'})
        self.assertEqual(sp.verify_receipt(self.request), receipt)
        self.assertEqual(Path(receipt['reflection_snapshot_path']).read_bytes(), reflection_original)
        with self.assertRaises(sp.PatchRefused):
            self.apply()

    def test_requires_sealed_initial_and_rollout_before_any_edit(self):
        self.stages['rollout']['status'] = 'running'
        self.save_stage('rollout')
        with self.assertRaisesRegex(sp.PatchRefused, 'sealed/completed'):
            self.apply()
        self.assert_unpublished()

    def test_stage_tampering_is_refused_without_resealed_journal(self):
        path = self.episode/'target/measured/initial-r00.json'
        value = json.loads(path.read_text()); value['extra'] = 'tamper'
        self.write(path, value)
        with self.assertRaisesRegex(sp.PatchRefused, 'sealed/completed'):
            self.apply()
        self.assert_unpublished()

    def test_sealed_stage_cannot_point_to_another_episode(self):
        self.stages['initial']['skill_path'] = str(self.root/'foreign-SKILL.md')
        self.save_stage('initial')
        with self.assertRaisesRegex(sp.PatchRefused, 'path is unexpected'):
            self.apply()
        self.assert_unpublished()

    def test_workspace_escape_and_symlink_refused(self):
        outside = self.root/'ops.json'; outside.write_bytes(self.ops.read_bytes())
        with self.assertRaisesRegex(sp.PatchRefused, 'escapes'):
            self.apply(operations_path=outside)
        link = self.workspace/'ops-link.json'; link.symlink_to(self.ops)
        with self.assertRaisesRegex(sp.PatchRefused, 'Linked'):
            self.apply(operations_path=link)
        with self.assertRaisesRegex(sp.PatchRefused, 'escapes'):
            self.apply(candidate_path=self.root/'candidate.md')
        self.assert_unpublished()

    def test_existing_candidate_is_never_overwritten_or_adopted(self):
        self.candidate.write_bytes(b'existing native file')
        with self.assertRaisesRegex(sp.PatchRefused, 'already exists'):
            self.apply()
        self.assertEqual(self.candidate.read_bytes(), b'existing native file')
        self.assertFalse((self.episode/'patch/receipt.json').exists())

    def test_interrupted_transaction_finishes_only_the_same_inputs(self):
        original_put = sp.put_new
        def interrupted(path, blob):
            if path.name == 'receipt.json':
                raise OSError('simulated interruption before commit')
            return original_put(path, blob)
        with patch.object(sp, 'put_new', side_effect=interrupted):
            with self.assertRaises(OSError):
                self.apply()
        self.assertTrue(self.candidate.exists())
        self.assertFalse((self.episode/'patch/receipt.json').exists())
        original_candidate = self.candidate.read_bytes()
        original_operations = self.ops.read_bytes()
        self.write(self.ops, [])
        with self.assertRaisesRegex(sp.PatchRefused, 'interrupted patch used different inputs'):
            self.apply()
        self.ops.write_bytes(original_operations)
        receipt = self.apply()
        self.assertEqual(self.candidate.read_bytes(), original_candidate)
        self.assertEqual(sp.verify_receipt(self.request), receipt)

    def test_unreceipted_selection_cannot_be_followed_by_another_patch(self):
        self.write(self.episode/'target/journals/selection-r01.json', {'status': 'running'})
        with self.assertRaisesRegex(sp.PatchRefused, 'Selection has started'):
            self.apply()
        self.assert_unpublished()

    def test_target_lock_blocks_patch_and_verifier_can_reuse_callers_lock(self):
        with (self.episode/'target/episode.lock').open('r+b') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(sp.PatchRefused, 'active'):
                self.apply()
        receipt = self.apply()
        with (self.episode/'target/episode.lock').open('r+b') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(sp.PatchRefused):
                sp.verify_receipt(self.request)
            self.assertEqual(sp.verify_receipt(self.request, already_locked=True), receipt)

    def test_receipt_alias_and_candidate_tampering_fail_verification(self):
        self.apply()
        path = self.episode/'patch/receipt.json'
        original = path.read_bytes()
        value = json.loads(original); value['operation_count'] = 0
        self.write(path, value)
        with self.assertRaisesRegex(sp.PatchRefused, 'convenience fields'):
            sp.verify_receipt(self.request)
        path.write_bytes(original)
        self.candidate.write_bytes(self.candidate.read_bytes()+b'Undeclared change.\n')
        with self.assertRaisesRegex(sp.PatchRefused, 'exact patch replay'):
            sp.verify_receipt(self.request)

    def test_duplicate_json_keys_and_undeclared_fields_are_refused(self):
        bad = [b'[{"op":"delete","op":"replace","old_text":"First rule."}]',
               sp.json_bytes([{'op': 'delete', 'old_text': 'First rule.', 'implicit_version': 'v2'}]),
               sp.json_bytes({'schema': 'unknown', 'operations': []})]
        for blob in bad:
            with self.subTest(blob=blob):
                self.ops.write_bytes(blob)
                with self.assertRaises(sp.PatchRefused):
                    self.apply()
                self.assert_unpublished()

    def test_cli_outputs_only_receipt_metadata_not_skill_or_reflection(self):
        result = subprocess.run([sys.executable, '-B', str(Path(sp.__file__)), 'apply',
                                 '--episode', str(self.request), '--operations', str(self.ops),
                                 '--reflection', str(self.reflection), '--candidate', str(self.candidate)],
                                text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr+result.stdout)
        output = json.loads(result.stdout)
        self.assertEqual(output['status'], 'applied')
        self.assertEqual(output['operation_count'], 4)
        self.assertEqual(output['receipt_sha256'], sp.digest(Path(output['receipt_path']).read_bytes()))
        self.assertNotIn('Improved first rule.', result.stdout)
        self.assertNotIn('native_optimizer', result.stdout)


if __name__ == '__main__':
    unittest.main()
