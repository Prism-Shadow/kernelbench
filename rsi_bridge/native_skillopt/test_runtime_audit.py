import json
from pathlib import Path
import tempfile
import unittest

from runtime_audit import audit_terminal, audit_thinking, normalize_usage


def event(level="max"):
    return {"timestamp": "2026-11-30T13:33:40.271Z", "type": "event_msg",
            "payload": {"type": "request_begin", "thinking_level": level}}


def cost_fixture():
    return {"summary": {"total": {"total": 157647, "requests": 8,
            "cost": 0.02381332571433457, "hasUncosted": False,
            "toolRequests": 0, "toolCost": None}}, "groupBy": "session",
            "groups": [{"key": "session-a", "cacheRead": 130432,
                        "cacheWrite": 9374, "output": 17841, "total": 157647,
                        "requests": 8, "cost": 0.02381332571433457,
                        "hasUncosted": False}],
            "series": [{"cost": 0.02381332571433457}],
            "tools": []}


class TraceAuditTests(unittest.TestCase):
    def test_real_envelope_max_and_medium(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"session-a.jsonl"
            path.write_text("\n".join(map(json.dumps,[event(),event("medium"),event(None)])))
            result = audit_thinking(path)
            self.assertEqual((result["count"],result["matches"],result["mismatches"],result["unknown"]),(3,1,1,1))
            self.assertFalse(result["passed"])

    def test_no_payload_or_secrets_returned(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"session-a.jsonl"
            path.write_text(json.dumps(event("SECRET-TOKEN"))+"\n"+json.dumps({"type":"model_msg","payload":{"text":"PRIVATE PROMPT"}}))
            result=audit_thinking(path)
            self.assertNotIn("SECRET-TOKEN",json.dumps(result))
            self.assertNotIn("PRIVATE PROMPT",json.dumps(result))
            self.assertEqual(result["unknown"],1)

    def test_multiple_roots_and_duplicate_copy(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"session-a.jsonl"
            path.write_text(json.dumps(event()))
            copy=Path(temp)/"copy.jsonl"
            copy.write_bytes(path.read_bytes())
            result=audit_thinking([temp,path])
            self.assertEqual(result["count"],1)
            self.assertEqual(result["duplicate_copies_skipped"],1)
            self.assertTrue(result["passed"])

    def test_missing_or_broken_trace_never_passes(self):
        with tempfile.TemporaryDirectory() as temp:
            self.assertFalse(audit_thinking(temp)["passed"])
            path=Path(temp)/"session-a.jsonl"
            path.write_text(json.dumps(event())+"\n{partial")
            result=audit_thinking(temp)
            self.assertEqual(result["parse_errors"],1)
            self.assertFalse(result["passed"])


class TerminalAuditTests(unittest.TestCase):
    def row(self, event_type, second, **fields):
        return {'timestamp': f'2026-11-30T13:33:{second:02d}.271Z',
                'type': 'event_msg', 'payload': {'type': event_type, **fields}}

    def audit(self, rows):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'session-a_001.jsonl'
            path.write_text('\n'.join(map(json.dumps, rows)))
            return audit_terminal(path)

    def test_completed_and_max_turns_are_distinct(self):
        rows = [self.row('task_begin', 1), self.row('request_begin', 2),
                self.row('request_end', 3, status='success'), self.row('task_end', 5)]
        self.assertEqual(self.audit(rows)['status'], 'completed')
        rows.insert(-1, self.row('abort', 4, error_code='max_turns', error_message='reached max turns (40)'))
        result = self.audit(rows)
        self.assertEqual(result['status'], 'max_turns')
        self.assertEqual(result['session_id'], 'session-a')
        self.assertNotIn('reached max turns', json.dumps(result))

    def test_timeout_unknown_and_missing_error_codes_not_completed(self):
        for code in ('timeout', 'max_time', 'user_abort', 'provider_error', None):
            rows = [self.row('task_begin', 1), self.row('abort', 2, error_code=code), self.row('task_end', 3)]
            self.assertEqual(self.audit(rows)['status'], 'unknown')

    def test_abort_without_task_end_and_stale_task_completion_fail(self):
        rows = [self.row('task_begin', 1), self.row('abort', 2, error_code='max_turns')]
        self.assertEqual(self.audit(rows)['status'], 'unknown')
        rows = [self.row('task_begin', 1), self.row('task_end', 2), self.row('task_begin', 3)]
        self.assertEqual(self.audit(rows)['status'], 'unknown')

    def test_latest_task_supersedes_old_abort(self):
        rows = [self.row('task_begin', 1), self.row('abort', 2, error_code='timeout'),
                self.row('task_end', 3), self.row('task_begin', 4), self.row('task_end', 5)]
        self.assertEqual(self.audit(rows)['status'], 'completed')

    def test_rotation_timestamp_sorting_and_compaction(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            meta = {'type': 'session_meta', 'payload': {'session_id': 'session-real-id'}}
            # Filenames deliberately reverse chronological order.
            (p/'session-a_002.jsonl').write_text('\n'.join(map(json.dumps, [meta,
                self.row('task_begin', 1), self.row('request_begin', 2), self.row('request_end', 3, status='success') ])))
            (p/'session-a_001.jsonl').write_text('\n'.join(map(json.dumps, [meta,
                self.row('compaction_begin', 4), self.row('request_begin', 5),
                self.row('request_end', 6, status='success'), self.row('compaction_end', 7),
                self.row('abort', 8, error_code='max_turns'), self.row('task_end', 9)])))
            result = audit_terminal(p)
            self.assertEqual(result['status'], 'max_turns')
            self.assertEqual(result['session_id'], 'session-real-id')

    def test_missing_begin_invalid_json_and_timestamps_are_unknown(self):
        self.assertEqual(self.audit([self.row('task_end', 2)])['status'], 'unknown')
        rows = [self.row('task_begin', 1), self.row('task_end', 2)]
        rows[-1]['timestamp'] = 'unknown'
        self.assertEqual(self.audit(rows)['status'], 'unknown')
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)/'session-a.jsonl'
            p.write_text(json.dumps(self.row('task_begin', 1))+'\n'+json.dumps(self.row('task_end', 2))+'\n{')
            self.assertEqual(audit_terminal(p)['status'], 'unknown')

    def test_unfinished_or_error_request_is_not_completed(self):
        rows = [self.row('task_begin', 1), self.row('request_begin', 2), self.row('task_end', 4)]
        self.assertEqual(self.audit(rows)['status'], 'unknown')
        rows.insert(-1, self.row('request_end', 3, status='failed'))
        self.assertEqual(self.audit(rows)['status'], 'unknown')

    def test_unknown_task_error_cannot_be_hidden_by_max_turns(self):
        rows = [self.row('task_begin', 1), self.row('error', 2),
                self.row('abort', 3, error_code='max_turns'), self.row('task_end', 4)]
        self.assertEqual(self.audit(rows)['status'], 'unknown')


class UsageTests(unittest.TestCase):
    def test_real_cost_shape_without_double_counting(self):
        result=normalize_usage(cost_fixture())
        self.assertEqual(result["cost_usd"],0.02381332571433457)
        self.assertTrue(result["complete"])
        self.assertEqual(result["input_tokens"],139806)
        self.assertEqual(result["output_tokens"],17841)
        self.assertEqual(result["total_tokens"],157647)
        self.assertEqual(result["session_ids"],["session-a"])

    def test_tools_already_included_in_summary(self):
        usage=cost_fixture()
        usage["summary"]["total"].update(cost=1.2,toolCost=1.0,toolRequests=1)
        usage["tools"]=[{"cost":1.0}]
        self.assertEqual(normalize_usage(usage)["cost_usd"],1.2)

    def test_unknown_cost_is_not_zero(self):
        for usage in (None,{}, {"summary":{"total":{"requests":8,"cost":None,"hasUncosted":True}}}):
            result=normalize_usage(usage)
            self.assertIsNone(result["cost_usd"])
            self.assertFalse(result["complete"])

    def test_partially_priced_requests_are_lower_bound(self):
        usage=cost_fixture()
        usage["summary"]["total"]["hasUncosted"]=True
        result=normalize_usage(usage)
        self.assertEqual(result["cost_status"],"lower_bound")
        self.assertFalse(result["complete"])
        self.assertGreater(result["known_cost_usd"],0)

    def test_unknown_completeness_and_invalid_numbers(self):
        usage=cost_fixture()
        del usage["summary"]["total"]["hasUncosted"]
        self.assertFalse(normalize_usage(usage)["complete"])
        for value in (True,float("nan"),float("inf"),-1,"1.0"):
            usage["summary"]["total"]["cost"]=value
            self.assertIsNone(normalize_usage(usage)["cost_usd"])

    def test_duplicate_session_groups_cannot_inflate_total(self):
        usage=cost_fixture()
        usage["groups"].append(dict(usage["groups"][0]))
        result=normalize_usage(usage)
        self.assertEqual(result["cost_usd"],0.02381332571433457)
        self.assertEqual(result["total_tokens"],157647)
        self.assertIsNone(result["input_tokens"])
        self.assertIn("duplicate_session_group",result["warnings"])

    def test_parent_child_groups_are_disjoint_not_recursive_totals(self):
        usage={"summary":{"total":{"total":30,"requests":2,"cost":0.3,"hasUncosted":False}},
               "groupBy":"session","groups":[
                   {"key":"parent","cacheRead":0,"cacheWrite":5,"output":5,"total":10},
                   {"key":"child","cacheRead":0,"cacheWrite":10,"output":10,"total":20}]}
        result=normalize_usage(usage)
        self.assertEqual(result["cost_usd"],0.3)
        self.assertEqual(result["total_tokens"],30)
        self.assertEqual(result["input_tokens"],15)


if __name__=="__main__":
    unittest.main()
