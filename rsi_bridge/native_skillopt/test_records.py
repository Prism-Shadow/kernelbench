import copy
import json
from pathlib import Path
import tempfile
import unittest

import records


def config():
    return {
        'method': 'skillopt',
        'outer': {'model': 'penguin-go/deepseek-flash', 'thinking': 'max',
                  'budget': {'max_turns': 20, 'timeout_seconds': 1200}},
        'target': {'model': 'penguin-go/deepseek-flash', 'thinking': 'max',
                   'budget': {'max_turns': 8, 'timeout_seconds': 300}},
        'rounds': 1,
        'toolkit': {'package': '@penguinharness/skillopt-rsi-toolkit',
                    'version': '0.2.19-rc.1', 'sha256': '1' * 64},
        'penguin_cli_version': '0.2.20', 'code_sha256': '2' * 64,
        'gpu': {'model': 'NVIDIA A100-SXM4-40GB', 'cuda': '12.4'},
        'verifier': {'sha256': '3' * 64, 'settings': {'seeds': [1001, 1002]}},
        'initial_state': {'outer_sha256': '4' * 64, 'target_sha256': '5' * 64},
    }


def candidate(name, speedup, *, compiled=True, correct=True):
    return {'candidate_id': name, 'compiled': compiled, 'correctness': correct,
            'speedup_eager': speedup, 'kernel_ms': None}


def record(slug='level1-001-test', *, rounds=None):
    p = records.protocol_fingerprint(config())
    return {'schema': records.RESULT_SCHEMA, 'protocol_fingerprint': p,
            'task_fingerprint': records.task_fingerprint(p, slug, '6' * 64, 0),
            'task_slug': slug, 'task_source_sha256': '6' * 64, 'seed': 0,
            'planned_rounds': 1, 'status': 'completed',
            'rounds': rounds if rounds is not None else [
                {'round': 0, 'status': 'completed', 'candidates': [candidate('v0', .8)]},
                {'round': 1, 'status': 'completed', 'candidates': [candidate('v1', 2.5)]},
            ],
            'costs': {'outer': {'cost_usd': .1, 'complete': True},
                      'target': {'cost_usd': .2, 'complete': True}}}


class FingerprintTests(unittest.TestCase):
    def test_expansion_and_order_do_not_invalidate_previous_tasks(self):
        a, b = config(), config()
        a.update(tasks=[f't{i}' for i in range(35)], task_count=35, run_id='rep35', output_dir='/a')
        b.update(tasks=[f't{i}' for i in reversed(range(100))], task_count=100, run_id='rep100', output_dir='/b')
        self.assertEqual(records.protocol_fingerprint(a), records.protocol_fingerprint(b))
        p = records.protocol_fingerprint(a)
        self.assertEqual(records.task_fingerprint(p, 't1', '6'*64, 17),
                         records.task_fingerprint(records.protocol_fingerprint(b), 't1', '6'*64, 17))

    def test_protocol_changes_invalidate_results(self):
        base = config()
        for path, value in [
            (('outer', 'thinking'), 'medium'), (('target', 'thinking'), 'medium'),
            (('outer', 'model'), 'other/model'), (('target', 'model'), 'other/model'),
            (('target', 'budget', 'max_turns'), 10), (('outer', 'budget', 'max_turns'), 30),
            (('rounds',), 3), (('toolkit', 'version'), 'new'),
            (('toolkit', 'sha256'), 'a'*64), (('penguin_cli_version',), 'new'),
            (('code_sha256',), 'b'*64), (('gpu', 'model'), 'H100'),
            (('verifier', 'sha256'), 'c'*64),
            (('verifier', 'settings', 'seeds'), [1003]),
            (('initial_state', 'outer_sha256'), 'd'*64),
            (('initial_state', 'target_sha256'), 'e'*64),
        ]:
            with self.subTest(path=path):
                modified = copy.deepcopy(base)
                obj = modified
                for key in path[:-1]: obj = obj[key]
                obj[path[-1]] = value
                self.assertNotEqual(records.protocol_fingerprint(base), records.protocol_fingerprint(modified))

    def test_source_and_seed_invalidate_task(self):
        p = records.protocol_fingerprint(config())
        first = records.task_fingerprint(p, 'a', '6'*64, 0)
        self.assertNotEqual(first, records.task_fingerprint(p, 'a', '7'*64, 0))
        self.assertNotEqual(first, records.task_fingerprint(p, 'a', '6'*64, 1))

    def test_candidate_submission_budget_cannot_reuse_old_turn_only_results(self):
        old=config()
        candidate10=copy.deepcopy(old)
        candidate10['target']['budget']['candidate_submissions']={
            'total':10,'stage_limits':{'initial':3,'rollout':4,'selection':3}}
        fingerprint=records.protocol_fingerprint(candidate10)
        self.assertNotEqual(fingerprint,records.protocol_fingerprint(old))
        redistributed=copy.deepcopy(candidate10)
        redistributed['target']['budget']['candidate_submissions']['stage_limits']={
            'initial':4,'rollout':3,'selection':3}
        self.assertNotEqual(fingerprint,records.protocol_fingerprint(redistributed))
        turn_changed=copy.deepcopy(candidate10)
        turn_changed['target']['budget']['max_turns']=10
        self.assertNotEqual(fingerprint,records.protocol_fingerprint(turn_changed))
        self.assertEqual(turn_changed['target']['budget']['candidate_submissions'],
                         candidate10['target']['budget']['candidate_submissions'])

    def test_required_protocol_fields_and_finite_values(self):
        c = config()
        del c['outer']['thinking']
        with self.assertRaises(ValueError): records.protocol_fingerprint(c)
        c = config()
        c['target']['budget']['timeout_seconds'] = float('nan')
        with self.assertRaises(ValueError): records.protocol_fingerprint(c)


class RecordTests(unittest.TestCase):
    def test_atomic_roundtrip_and_reuse_gates(self):
        r = record()
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'task' / 'result.json'
            records.write_result_atomic(p, r)
            kwargs = {'expected_protocol': r['protocol_fingerprint'], 'expected_task': r['task_fingerprint']}
            self.assertEqual(records.load_reusable_result(p, **kwargs), r)
            self.assertIsNone(records.load_reusable_result(p, **{**kwargs, 'expected_protocol':'9'*64}))
            self.assertIsNone(records.load_reusable_result(p, **{**kwargs, 'expected_task':'9'*64}))
            self.assertIsNone(records.load_reusable_result(p, **kwargs, expected_rounds=3))
            r['status'] = 'running'
            records.write_result_atomic(p, r)
            self.assertIsNone(records.load_reusable_result(p, **kwargs))
            r['status'] = 'completed'
            r['rounds'].pop()
            records.write_result_atomic(p, r)
            self.assertIsNone(records.load_reusable_result(p, **kwargs))
            self.assertEqual([f.name for f in p.parent.iterdir()], ['result.json'])

    def test_atomic_writer_preserves_other_task_results(self):
        a, b = record('a'), record('b')
        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory)/'a.json', Path(directory)/'b.json'
            records.write_result_atomic(first, a)
            before = first.read_bytes()
            records.write_result_atomic(second, b)
            self.assertEqual(first.read_bytes(), before)
            b['rounds'][1]['candidates'][0]['speedup_eager'] = 3
            records.write_result_atomic(second, b)
            self.assertEqual(first.read_bytes(), before)
            self.assertNotEqual(a['task_fingerprint'], b['task_fingerprint'])

    def test_invalid_fast_candidate_cannot_win(self):
        good = candidate('correct', 2)
        candidates = [candidate('wrong', 1000, correct=False), good,
                      candidate('uncompiled', 2000, compiled=False)]
        self.assertEqual(records.select_best_correct(candidates), good)
        r = record()
        r['rounds'][1]['candidates'] = [candidate('wrong', 1000, correct=False)]
        summary = records.summarize_results([r])
        self.assertEqual(summary['per_task'][0]['best_correct']['candidate_id'], 'v0')
        self.assertEqual(summary['metrics']['fast_1'], 0)

    def test_curve_does_not_fill_missing_round(self):
        a, b = record('a'), record('b')
        b['rounds'].pop()
        b['status'] = 'running'
        s = records.summarize_results([a, b])
        self.assertEqual(s['n_complete_episodes'], 1)
        self.assertEqual(s['iteration_curve'][0]['n_tasks'], 2)
        self.assertEqual(s['iteration_curve'][1]['n_tasks'], 1)
        self.assertEqual(s['iteration_curve'][1]['coverage'], .5)
        self.assertEqual(s['iteration_curve'][1]['missing_round_tasks'], ['b'])
        self.assertAlmostEqual(s['costs']['total_cost_usd'], .6)

    def test_rates_and_geomean_declare_denominators(self):
        a, b = record('a'), record('b')
        b['rounds'] = [{'round': i, 'status': 'completed', 'candidates': [candidate('bad', 100, correct=False)]} for i in range(2)]
        m = records.summarize_results([a, b])['metrics']
        self.assertEqual(m['correctness_rate'], .5)
        self.assertEqual(m['fast_1'], .5)
        self.assertEqual(m['fast_2'], .5)
        self.assertEqual(m['rate_denominator'], 2)
        self.assertEqual(m['geometric_mean_denominator'], 1)
        self.assertAlmostEqual(m['geometric_mean_speedup_correct_only'], 2.5)

    def test_correct_without_timing_is_not_given_fake_speedup(self):
        r = record()
        for row in r['rounds']:
            row['candidates'][0]['speedup_eager'] = None
        m = records.summarize_results([r])['metrics']
        self.assertEqual(m['correctness_rate'], 1)
        self.assertIsNone(m['geometric_mean_speedup_correct_only'])
        self.assertEqual(m['geometric_mean_denominator'], 0)
        self.assertTrue(m['fast_rates_are_lower_bounds'])

    def test_missing_cost_does_not_become_zero(self):
        r = record()
        r['costs'] = {}
        c = records.summarize_results([r])['costs']
        self.assertEqual(c['status'], 'missing')
        self.assertIsNone(c['total_cost_usd'])
        self.assertIsNone(c['known_cost_usd'])
        r['costs'] = {'target': {'cost_usd': .25, 'complete': True}}
        c = records.summarize_results([r])['costs']
        self.assertEqual(c['status'], 'lower_bound')
        self.assertEqual(c['known_cost_usd'], .25)
        self.assertIsNone(c['total_cost_usd'])
        r['costs']['outer'] = {'cost_usd': 0.0, 'complete': True}
        c = records.summarize_results([r])['costs']
        self.assertEqual(c['status'], 'known')
        self.assertEqual(c['total_cost_usd'], .25)

    def test_partial_cost_remains_lower_bound(self):
        r = record()
        r['costs']['target']['complete'] = False
        c = records.summarize_costs([r])
        self.assertEqual(c['status'], 'lower_bound')
        self.assertEqual(c['partial_components'], [r['task_slug']+':target'])

    def test_duplicate_or_mixed_protocol_aggregation_rejected(self):
        r = record()
        with self.assertRaises(ValueError): records.summarize_results([r, r])
        other = record('other')
        other['protocol_fingerprint'] = '9'*64
        with self.assertRaises(ValueError): records.summarize_results([r, other])


if __name__ == '__main__':
    unittest.main()
