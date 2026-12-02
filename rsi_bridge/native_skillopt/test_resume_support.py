"""Ensure continuation never renews a spent budget or duplicates target work."""
import json
from pathlib import Path
import tempfile
import unittest

from resume_support import ResumeBlocked, recovery_budget


class RecoveryBudgetTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.episode = Path(self.directory.name)
        self.result = {'status': 'incomplete', 'outer_session_id': 'session-1',
                       'outer_active_seconds': 120.25}
        self.write_result()
        self.trace = self.episode / 'private-runtime/projects/default_project/agents/rsi_optimizer/traces/session-1.jsonl'
        self.trace.parent.mkdir(parents=True)
        self.write_trace(7)

    def write_result(self):
        (self.episode / 'result.json').write_text(json.dumps(self.result))

    def write_trace(self, requests):
        self.trace.write_text('\n'.join(json.dumps({
            'timestamp': f'2026-11-30T12:00:{i:02}.000Z',
            'type': 'event_msg', 'payload': {'type': 'request_begin', 'thinking_level': 'max'},
        }) for i in range(requests)))

    def budget(self):
        return recovery_budget(self.episode, 40, 2700)

    def test_subtracts_native_requests_and_cumulative_elapsed(self):
        self.assertEqual(self.budget(), {'session_id': 'session-1',
                                        'remaining_turns': 33, 'remaining_seconds': 2579})
        self.write_trace(10)
        self.result['outer_active_seconds'] = 200.8
        self.write_result()
        self.assertEqual(self.budget()['remaining_turns'], 30)
        self.assertEqual(self.budget()['remaining_seconds'], 2499)

    def test_session_fallback_and_conflict(self):
        self.result.pop('outer_session_id')
        self.write_result()
        outcome = self.episode / 'outer-outcome.json'
        outcome.write_text(json.dumps({'sessionId': 'session-1'}))
        self.assertEqual(self.budget()['session_id'], 'session-1')
        self.result['outer_session_id'] = 'different-session'
        self.write_result()
        with self.assertRaisesRegex(ResumeBlocked, 'IDs disagree'):
            self.budget()

    def test_unknown_session_never_creates_replacement(self):
        self.result.pop('outer_session_id')
        self.write_result()
        with self.assertRaisesRegex(ResumeBlocked, 'unknown'):
            self.budget()

    def test_missing_or_invalid_elapsed_blocks_paid_recovery(self):
        for value in (None, True, -1, float('nan'), float('inf'), '120', 0):
            with self.subTest(value=value):
                self.result['outer_active_seconds'] = value
                self.write_result()
                with self.assertRaises(ResumeBlocked):
                    self.budget()

    def test_unfinished_target_journal_requires_artifact_recovery(self):
        journals = self.episode / 'target/journals'
        journals.mkdir(parents=True)
        path = journals / 'initial-r00.json'
        for status in ('running', 'needs_recovery', None, 'unknown'):
            with self.subTest(status=status):
                path.write_text(json.dumps({'status': status}))
                with self.assertRaisesRegex(ResumeBlocked, 'recover artifacts'):
                    self.budget()
        path.write_text(json.dumps({'status': 'completed'}))
        self.assertEqual(self.budget()['remaining_turns'], 33)

    def test_corrupt_or_missing_trace_cannot_refund_requests(self):
        self.trace.write_text(self.trace.read_text() + '\n{partial')
        with self.assertRaisesRegex(ResumeBlocked, 'trace request count is incomplete'):
            self.budget()
        self.trace.unlink()
        with self.assertRaisesRegex(ResumeBlocked, 'trace request count is incomplete'):
            self.budget()

    def test_lower_live_count_than_saved_audit_blocks_recovery(self):
        self.result['outer_thinking_audit'] = {'request_count': 9}
        self.write_result()
        with self.assertRaisesRegex(ResumeBlocked, 'cannot refund'):
            self.budget()

    def test_unclean_running_checkpoint_cannot_omit_last_attempt_time(self):
        self.result['status'] = 'running'
        self.write_result()
        with self.assertRaisesRegex(ResumeBlocked, 'recover elapsed time'):
            self.budget()

    def test_exhausted_turns_or_subsecond_time_are_not_renewed(self):
        self.write_trace(40)
        with self.assertRaisesRegex(ResumeBlocked, 'exhausted'):
            self.budget()
        self.write_trace(7)
        for elapsed in (2699.1, 2700, 2701):
            with self.subTest(elapsed=elapsed):
                self.result['outer_active_seconds'] = elapsed
                self.write_result()
                with self.assertRaisesRegex(ResumeBlocked, 'exhausted'):
                    self.budget()

    def test_completed_episode_and_unbounded_limits_are_rejected(self):
        self.result['status'] = 'completed'
        self.write_result()
        with self.assertRaisesRegex(ResumeBlocked, 'already completed'):
            self.budget()
        for turns, seconds in ((-1, 2700), (True, 2700), (40, -1), (40, float('inf'))):
            with self.subTest(turns=turns, seconds=seconds):
                with self.assertRaisesRegex(ResumeBlocked, 'finite positive'):
                    recovery_budget(self.episode, turns, seconds)


if __name__ == '__main__':
    unittest.main()
