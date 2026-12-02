import json
from pathlib import Path
import tempfile
import unittest

from native_evidence import ANCHORS, audit_toolkit_reads


BASE = '/runtime/plugins/skillopt-rsi-toolkit/skills/skillopt-rsi-toolkit'


def call(ident, name, args):
    return {'type': 'model_msg', 'payload': {'type': 'tool_call', 'role': 'assistant',
            'name': name, 'arguments': json.dumps(args), 'tool_call_id': ident}}


def output(ident, text, status='completed'):
    return {'type': 'model_msg', 'payload': {'type': 'tool_call_output', 'role': 'tool',
            'output': text, 'status': status, 'tool_call_id': ident}}


def doc_text(doc):
    return '\n'.join(ANCHORS[doc])


def read_doc(doc, ident=None):
    ident = ident or doc
    path = BASE + ('/SKILL.md' if doc == 'skill' else '/references/training.md')
    return [call(ident, 'read_file', {'file_path': path}), output(ident, doc_text(doc))]


class NativeEvidenceTests(unittest.TestCase):
    def audit(self, rows):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'session-a_001.jsonl'
            path.write_text('\n'.join(map(json.dumps, rows)))
            return audit_toolkit_reads(path)

    def test_real_trace_envelope_passes_only_paired_successes(self):
        audit = self.audit(read_doc('skill') + read_doc('training'))
        self.assertTrue(audit['passed'])
        self.assertEqual(audit['attempted_read_calls'], 2)

    def test_prompt_mentions_and_unexecuted_calls_do_not_count(self):
        rows = [{'type': 'model_msg', 'payload': {'type': 'text', 'role': 'user',
                 'text': BASE + '/SKILL.md ' + doc_text('skill') + doc_text('training')}}]
        rows += read_doc('skill')[:1] + read_doc('training')[:1]
        self.assertFalse(self.audit(rows)['passed'])

    def test_failed_or_aborted_output_cannot_pass(self):
        rows = read_doc('skill') + read_doc('training')
        rows[-1]['payload']['status'] = 'aborted'
        audit = self.audit(rows)
        self.assertFalse(audit['passed'])
        self.assertEqual(audit['unconfirmed_read_calls'], 1)

    def test_wrong_path_or_wrong_output_does_not_pass(self):
        rows = read_doc('skill') + read_doc('training')
        rows[2]['payload']['arguments'] = json.dumps({'file_path': '/workspace/references/training.md'})
        self.assertFalse(self.audit(rows)['passed'])
        rows = read_doc('skill') + read_doc('training')
        rows[-1]['payload']['output'] = 'File not found'
        self.assertFalse(self.audit(rows)['passed'])

    def test_headers_only_insufficient(self):
        rows = read_doc('skill') + read_doc('training')
        rows[-1]['payload']['output'] = '# Train with SkillOpt'
        self.assertFalse(self.audit(rows)['passed'])

    def test_successful_cat_sed_and_rg(self):
        for command in (f'cat {BASE}/SKILL.md {BASE}/references/training.md',
                        f"sed -n '1,150p' {BASE}/SKILL.md {BASE}/references/training.md",
                        f"rg -n 'SkillOpt|candidate' {BASE}/SKILL.md {BASE}/references/training.md",
                        f'cd {BASE} && cat SKILL.md\ncat references/training.md'):
            rows = [call('read', 'exec_command', {'cmd': command}),
                    output('read', doc_text('skill') + '\n' + doc_text('training'))]
            self.assertTrue(self.audit(rows)['passed'], command)

    def test_echo_commands_and_complex_shell_are_not_read_proof(self):
        for command in (f'echo cat {BASE}/SKILL.md {BASE}/references/training.md',
                        f'cat {BASE}/SKILL.md; printf fake; cat {BASE}/references/training.md',
                        f'python -c "print()" {BASE}/SKILL.md {BASE}/references/training.md',
                        f"sed -n '1iFAKE' {BASE}/SKILL.md {BASE}/references/training.md"):
            rows = [call('read', 'exec_command', {'cmd': command}),
                    output('read', doc_text('skill') + doc_text('training'))]
            self.assertFalse(self.audit(rows)['passed'], command)

    def test_rg_pattern_is_not_a_file_read(self):
        rows = read_doc('skill')
        rows += [call('t', 'exec_command', {'cmd': f'rg {BASE}/references/training.md /tmp/fake'}),
                 output('t', doc_text('training'))]
        self.assertFalse(self.audit(rows)['passed'])

    def test_chunked_read_anchors_can_accumulate(self):
        rows = read_doc('skill')
        for i, anchor in enumerate(ANCHORS['training']):
            rows += [call(str(i), 'read_file', {'file_path': BASE+'/references/training.md', 'offset': i*40}),
                     output(str(i), anchor)]
        self.assertTrue(self.audit(rows)['passed'])

    def test_no_prompt_command_or_secret_in_return(self):
        rows = read_doc('skill') + read_doc('training')
        rows[-1]['payload']['output'] += '\nSECRET-123 PRIVATE-PROMPT'
        result = json.dumps(self.audit(rows))
        self.assertNotIn('SECRET-123', result)
        self.assertNotIn('PRIVATE-PROMPT', result)
        self.assertNotIn(BASE, result)

    def test_missing_and_malformed_traces_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            self.assertFalse(audit_toolkit_reads(temp)['passed'])
            path = Path(temp)/'session-a.jsonl'
            path.write_text('\n'.join(map(json.dumps, read_doc('skill') + read_doc('training'))) + '\n{')
            self.assertFalse(audit_toolkit_reads(temp)['passed'])

    def test_duplicate_files_and_rotation(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            rows = read_doc('skill') + read_doc('training')
            meta = {'type': 'session_meta', 'payload': {'session_id': 'session-a'}}
            (p/'session-a_001.jsonl').write_text('\n'.join(map(json.dumps, [meta]+rows[:3])))
            (p/'session-a_002.jsonl').write_text('\n'.join(map(json.dumps, [meta,rows[3]])))
            (p/'copy.jsonl').write_bytes((p/'session-a_001.jsonl').read_bytes())
            audit = audit_toolkit_reads(p)
            self.assertEqual(audit['duplicate_copies_skipped'], 1)
            self.assertTrue(audit['passed'])

    def test_distinct_sessions_do_not_pair(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            rows = read_doc('skill') + read_doc('training')
            (p/'session-a.jsonl').write_text('\n'.join(map(json.dumps, [rows[0], rows[2]])))
            (p/'session-b.jsonl').write_text('\n'.join(map(json.dumps, [rows[1], rows[3]])))
            self.assertFalse(audit_toolkit_reads(p)['passed'])


if __name__ == '__main__':
    unittest.main()
