"""Regression tests for bounded perturbations and equivalent representation reuse."""
import os
os.environ.setdefault('OPENROUTER_API_KEY', 'offline-test')
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch
import torch
from detectors.utils import scoring_cache as cache
from detectors.utils import rsm_calculation, dc_calculation, rsi_calculation
from detectors.rep_stiff import RepStiffDetector


class Inputs(dict):
    def to(self, device):
        return self


class ScoringCacheTests(unittest.TestCase):
    def test_representation_equivalence_reuse_and_scope_cleanup(self):
        tokenizer = Mock(side_effect=lambda text, **kw: Inputs(value=text))
        def forward(value, **kw):
            x = float(len(value))
            return SimpleNamespace(hidden_states=tuple(
                torch.tensor([[[x+i, 2*x-i], [x*x+i, x-i]]])
                for i in range(4)))
        model = Mock(side_effect=forward)
        for module in (rsm_calculation, dc_calculation, rsi_calculation):
            self.addCleanup(patch.stopall)
            patch.object(module, 'model', model).start()
            patch.object(module, 'tokenizer', tokenizer).start()
            patch.object(module, 'DEVICE', 'cpu').start()
        baseline = [module.extract_representation(text, layer)
                    for module in (rsm_calculation, dc_calculation, rsi_calculation)
                    for text in ('abc', 'longer') for layer in range(3)]
        self.assertEqual(model.call_count, 18)
        model.reset_mock()
        with cache.sample_scope():
            actual = [module.extract_representation(text, layer)
                      for module in (rsm_calculation, dc_calculation, rsi_calculation)
                      for text in ('abc', 'longer') for layer in range(3)]
            self.assertEqual(model.call_count, 2)
        for before, after in zip(baseline, actual):
            torch.testing.assert_close(before, after, rtol=0, atol=0)
        with cache.sample_scope():
            rsm_calculation.extract_representation('abc', 0)
        self.assertEqual(model.call_count, 3)
        self.assertIsNone(cache._active)

    def test_failed_preparation_is_not_retried_per_layer(self):
        detectors = [RepStiffDetector(layer_name=f'L{i}', output_dir='/tmp') for i in range(36)]
        with patch.object(RepStiffDetector, '_prepare_incomplete_pairs',
                          side_effect=cache.PerturbationBudgetExceeded('budget')) as prepare:
            with cache.sample_scope():
                for detector in detectors:
                    with self.assertRaises(cache.PerturbationBudgetExceeded):
                        detector._get_or_create_incomplete_pairs({'original_question':'q'}, {})
            self.assertEqual(prepare.call_count, 1)

    def test_invalid_partial_preparation_is_shared(self):
        with patch.object(RepStiffDetector, '_prepare_incomplete_pairs',
                          return_value=([{'incomplete_question': None}], 'cache')) as prepare:
            with cache.sample_scope():
                for i in range(36):
                    detector = RepStiffDetector(layer_name=f'L{i}', output_dir='/tmp')
                    result = detector._get_or_create_incomplete_pairs({'original_question':'q'}, {})
                    self.assertIsNone(result[0][0]['incomplete_question'])
            self.assertEqual(prepare.call_count, 1)

    def test_budget_shared_across_workers_and_timeout_bounded(self):
        with patch.object(cache.requests, 'post', return_value='ok') as post:
            with cache.sample_scope(max_requests=3):
                def call(_):
                    try:
                        return cache.post('https://example.invalid', timeout=90)
                    except cache.PerturbationBudgetExceeded:
                        return 'limited'
                with ThreadPoolExecutor(max_workers=8) as pool:
                    results = list(pool.map(call, range(12)))
            self.assertEqual(results.count('ok'), 3)
            self.assertEqual(results.count('limited'), 9)
            self.assertEqual(post.call_count, 3)
            self.assertTrue(all(c.kwargs['timeout'] == 30 for c in post.call_args_list))

    def test_long_preparation_timeout_still_enforces_request_budget(self):
        with patch.object(cache.requests, 'post') as post:
            with cache.sample_scope(max_requests=1, timeout_seconds=90):
                cache.post('https://example.invalid', timeout=120)
                with self.assertRaises(cache.PerturbationBudgetExceeded):
                    cache.post('https://example.invalid')
        self.assertEqual(post.call_count, 1)
        self.assertEqual(post.call_args.kwargs['timeout'], 90)

    def test_cached_variants_with_lost_mask_are_regenerated_selectively(self):
        import json
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as temp:
            detector = RepStiffDetector(output_dir=temp)
            similar = {'original_question': 'q'}
            pairs = [dict(type='original' if i == 0 else 'similar',
                          similar_question_id=None if i == 0 else i,
                          original_question='q', incomplete_question=f'part {i} [BLANK]')
                     for i in range(3)]
            def generate(question, **kwargs):
                return [question + f' variant {i}' for i in range(5)]
            with patch('detectors.rep_stiff.generate_incomplete_variants_batch', side_effect=generate) as generate_mock:
                entries, path = detector._get_or_create_rsi_variants(similar, pairs)
                self.assertEqual(generate_mock.call_count, 3)
                payload = json.loads(Path(path).read_text())
                payload['entries'][0]['variants'][0]['variant'] = 'lost mask'
                Path(path).write_text(json.dumps(payload))
                generate_mock.reset_mock()
                entries, _ = detector._get_or_create_rsi_variants(similar, pairs)
                generate_mock.assert_called_once()
                self.assertEqual(len(entries), 3)
                self.assertTrue(all('[BLANK]' in v['variant'] for e in entries for v in e['variants']))

    def test_nested_retry_loops_stop_on_budget(self):
        from detectors.utils import make_incomplete_questions as generator
        with patch.object(cache.requests, 'post', side_effect=RuntimeError('network')) as post:
            with patch.object(generator.time, 'sleep') as sleep:
                with cache.sample_scope(max_requests=2):
                    with self.assertRaises(cache.PerturbationBudgetExceeded):
                        generator.generate_incomplete_questions_by_importance_batch(['question'])
            self.assertEqual(post.call_count, 2)
            self.assertLessEqual(sleep.call_count, 1)

    def test_cache_only_never_calls_api_and_reports_missing_scores(self):
        detector = RepStiffDetector(output_dir='/tmp')
        with patch.object(cache.requests, 'post') as post:
            with patch.object(detector, '_prepare_similar_questions',
                              side_effect=lambda *args: cache.post('https://example.invalid')):
                with cache.sample_scope(max_requests=0):
                    with self.assertWarnsRegex(RuntimeWarning, 'budget exhausted'):
                        scores, paths = detector.calculate_scores({'original_user_content': 'uncached question'})
            post.assert_not_called()
        self.assertEqual(paths, {})
        import math
        self.assertTrue(all(math.isnan(value) for value in scores.values()))

    def test_exception_cleans_up_scope(self):
        with self.assertRaises(ValueError):
            with cache.sample_scope():
                raise ValueError('interrupted')
        self.assertIsNone(cache._active)


if __name__ == '__main__':
    unittest.main()
