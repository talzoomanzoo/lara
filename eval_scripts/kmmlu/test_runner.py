"""Offline regression tests; no external endpoint, weights, or GPU needed."""
import asyncio
import json
import threading
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from eval_scripts.kmmlu.api import APIClient, APIError, generate_rows, token_statistics
from eval_scripts.kmmlu.run import ROOT, availability, normalize, parser, run_model


def choice(probabilities=True):
    tokens = [{'token': 'a', 'logprob': math.log(.6),
               'top_logprobs': [{'token': 'a', 'logprob': math.log(.6)},
                                {'token': 'b', 'logprob': math.log(.2)}]} for _ in range(5)]
    return {'message': {'content': 'aaaaa'}, 'finish_reason': 'stop',
            'logprobs': {'content': tokens} if probabilities else None}


def response(probabilities=True, code=200, message=''):
    result = Mock(status_code=code, ok=code == 200, text=message)
    result.json.return_value = {'model': 'test', 'choices': [choice(probabilities)]}
    return result


class RunnerTests(unittest.TestCase):
    def test_prompt_does_not_leak_solution_or_year(self):
        row = normalize([{'question': '질문', 'options': ['가', '나'], 'solution': 'SECRET', 'year': 2026}], 'test')[0]
        self.assertEqual(row['original_user_content'], '질문\n\n1. 가\n2. 나')
        self.assertIsNone(row['ground_truth_label'])
        self.assertEqual(row['year'], 2026)

    def test_deduplicates_identical_prompts(self):
        sample = {'question': 'q', 'options': ['a', 'b']}
        self.assertEqual(len(normalize([sample, sample], 'test')), 1)
        with self.assertRaises(ValueError):
            normalize([{'question': 'q', 'options': 'invalid'}], 'test')

    def test_top_k_distribution_math(self):
        result = token_statistics(choice(), 'renorm')
        self.assertAlmostEqual(result['logprobs'][0], math.log(.6))
        self.assertAlmostEqual(result['mink_logprobs'][0], math.log(.75))
        self.assertAlmostEqual(result['entropies'][0], -(.75 * math.log(.75) + .25 * math.log(.25)))
        rest = token_statistics(choice(), 'rest')
        self.assertAlmostEqual(rest['entropies'][0], -(.6 * math.log(.6) + .4 * math.log(.2)))

    def test_missing_probability_data_is_not_synthesized(self):
        self.assertEqual(token_statistics(choice(False), 'renorm')['logprobs'], [])
        item = choice()
        item['logprobs']['content'][0]['top_logprobs'] = []
        result = token_statistics(item, 'renorm')
        self.assertEqual(len(result['logprobs']), 5)
        self.assertEqual(result['entropies'], [])
        item['logprobs']['content'][1]['logprob'] = -9999
        self.assertEqual(token_statistics(item, 'renorm')['logprobs'], [])

    @patch.dict(os.environ, {'OPENAI_API_KEY': 'offline-test'})
    def test_unsupported_logprobs_fallback_and_auth_failure(self):
        args = parser().parse_args(['--dataset', 'ori', '--api-base-url', 'https://example.invalid/v1'])
        with patch('requests.Session') as session:
            session.return_value.post.side_effect = [
                response(code=400, message='top_logprobs is not supported'),
                response(code=400, message='logprobs is not supported'), response(False)]
            client = APIClient(args, 'test')
            self.assertEqual(client.generate('q')['logprobs'], [])
            self.assertEqual(client.probability_mode, 'none')
            self.assertEqual(session.return_value.post.call_count, 3)
        with patch('requests.Session') as session:
            session.return_value.post.return_value = response(code=401)
            with self.assertRaisesRegex(RuntimeError, 'HTTP 401'):
                APIClient(args, 'test').generate('q')
            self.assertEqual(session.return_value.post.call_count, 1)

    @patch.dict(os.environ, {'OPENROUTER_API_KEY': 'offline-test'})
    def test_async_workers_overlap_preserve_order_and_resume(self):
        args = parser().parse_args(['--dataset', 'ori', '--api-workers', '2'])
        rows = normalize([{'question': f'q{i}', 'options': ['a', 'b']} for i in range(4)], 'test')
        barrier = threading.Barrier(2)
        lock = threading.Lock()
        active = peak = 0
        cache = {}
        def generate(client, prompt, **kwargs):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            barrier.wait(timeout=5)
            with lock:
                active -= 1
            result = token_statistics(choice(False), 'renorm')
            result['generated_text'] = prompt
            return result
        def read(row):
            return cache.get(row['sample_id'], {})
        def save(row, result):
            with lock:
                cache[row['sample_id']] = json.loads(json.dumps(result))
        with patch.object(APIClient, 'generate', autospec=True, side_effect=generate) as mock:
            outputs = asyncio.run(generate_rows(args, 'test', rows, ['ppl'], read, save))
            self.assertEqual(mock.call_count, 4)
            self.assertEqual(peak, 2)
            self.assertEqual([r['sample_id'] for r in outputs], [r['sample_id'] for r in rows])
            resumed = asyncio.run(generate_rows(args, 'test', rows, ['ppl'], read, save))
            self.assertEqual(mock.call_count, 4)
            self.assertEqual(resumed, outputs)

    @patch.dict(os.environ, {'OPENROUTER_API_KEY': 'offline-test'})
    def test_partial_random_checkpoint_survives_failure_and_resume(self):
        args = parser().parse_args(['--dataset', 'ori', '--api-workers', '1', '--num-random-samples', '2'])
        rows = normalize([{'question': f'q{i}', 'options': ['a', 'b']} for i in range(2)], 'test')
        cache = {}
        def read(row):
            return json.loads(json.dumps(cache.get(row['sample_id'], {})))
        def save(row, value):
            cache[row['sample_id']] = json.loads(json.dumps(value))
        result = token_statistics(choice(False), 'renorm')
        with patch.object(APIClient, 'generate', side_effect=[result, result, RuntimeError('interrupted'),
                                                            result, result, result]) as mock:
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                asyncio.run(generate_rows(args, 'test', rows, ['cdd'], read, save))
            self.assertEqual(mock.call_count, 6)
        self.assertEqual(len(cache[rows[0]['sample_id']]['original_random_results']), 1)
        with patch.object(APIClient, 'generate', return_value=result) as mock:
            outputs = asyncio.run(generate_rows(args, 'test', rows, ['cdd'], read, save))
            self.assertEqual(mock.call_count, 1)
            self.assertTrue(all(len(row['original_random_results']) == 2 for row in outputs))

    @patch.dict(os.environ, {'OPENROUTER_API_KEY': 'offline-test'})
    def test_async_fatal_auth_error_stops_queued_rows(self):
        args = parser().parse_args(['--dataset', 'ori', '--api-workers', '1'])
        rows = normalize([{'question': f'q{i}', 'options': ['a', 'b']} for i in range(5)], 'test')
        with patch.object(APIClient, 'generate', side_effect=APIError('test', response(code=401))) as mock:
            with self.assertRaisesRegex(RuntimeError, 'HTTP 401'):
                asyncio.run(generate_rows(args, 'test', rows, ['ppl'], lambda row: {}, lambda row, value: None))
            self.assertEqual(mock.call_count, 1)

    @patch.dict(os.environ, {'OPENROUTER_API_KEY': 'offline-test'})
    def test_inflight_budget_retries_but_account_credit_error_does_not(self):
        args = parser().parse_args(['--dataset', 'ori'])
        for source, retries in [('openrouter_in_flight_budget', True), ('openrouter_credits', False)]:
            failure = response(code=402)
            failure.json.return_value = {'error': {'metadata': {'limit_source': source}}}
            failure.headers = {'Retry-After': '3'}
            with patch('requests.Session') as session, patch('eval_scripts.kmmlu.api.time.sleep') as sleep:
                session.return_value.post.side_effect = [failure, response(False)]
                if retries:
                    APIClient(args, 'test').generate('q')
                    self.assertEqual(session.return_value.post.call_count, 2)
                    sleep.assert_called_once_with(3.)
                else:
                    with self.assertRaisesRegex(APIError, source):
                        APIClient(args, 'test').generate('q')
                    self.assertEqual(session.return_value.post.call_count, 1)
                    sleep.assert_not_called()

    @patch.dict(os.environ, {'OPENROUTER_API_KEY': 'offline-test'})
    def test_generation_only_resume_keeps_sampling_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            args = parser().parse_args(['--dataset', 'ori', '--output-root', temp, '--stage', 'generate'])
            rows = normalize([{'question': 'q', 'options': ['a', 'b']}], 'test')
            with patch('requests.Session') as session:
                session.return_value.post.return_value = response(False)
                run_model(args, 'black', 'test', ['ppl'], rows, {'revision': 'fixture'})
                directory = Path(temp) / 'ori/test'
                self.assertTrue((directory / 'generated.jsonl').exists())
                self.assertFalse((directory / 'scoring_input.jsonl').exists())
                config_path = directory / 'run_config.json'
                previous = json.loads(config_path.read_text())
                previous['code_sha256'] = 'old-code'
                config_path.write_text(json.dumps(previous))
                args.resume = True
                args.model_group = 'black'
                args.api_workers = 2
                with self.assertRaisesRegex(ValueError, 'settings/input changed'):
                    run_model(args, 'black', 'test', ['ppl'], rows, {'revision': 'fixture'})
                args.allow_code_change = True
                run_model(args, 'black', 'test', ['ppl'], rows, {'revision': 'fixture'})
                self.assertEqual(session.return_value.post.call_count, 1)
                self.assertEqual(len(list((directory / '.run_config_history').glob('*.json'))), 1)
                args.max_tokens += 1
                with self.assertRaisesRegex(ValueError, 'settings/input changed'):
                    run_model(args, 'black', 'test', ['ppl'], rows, {'revision': 'fixture'})

    def test_mink_direction_and_adjusted_probabilities(self):
        from detectors.mink import MinkDetector
        result = token_statistics(choice(), 'renorm')
        raw = MinkDetector()
        plus = MinkDetector(use_plus_plus=True)
        self.assertEqual(raw.get_direction(), -1)
        self.assertEqual(plus.get_direction(), 1)
        expected = (result['mink_logprobs'][0] - result['mus'][0]) / result['sigmas'][0]
        self.assertAlmostEqual(plus.calculate_score({'original_greedy_results': [result]}), expected)

    def test_launchers_select_correct_datasets_and_methods(self):
        for edition in ('ori', 'new_2025', 'new_2026'):
            env = dict(os.environ, PYTHON=sys.executable)
            output = subprocess.check_output(['bash', str(ROOT / f'eval_scripts/run_kmmlu_{edition}.sh'), '--dry-run'],
                                             cwd='/tmp', env=env, text=True)
            jobs = json.loads(output)['jobs']
            self.assertEqual(len(jobs), 6)
            for job in jobs:
                self.assertEqual(len(job['detectors']), 7 if job['kind'] == 'black' else 9)
                self.assertEqual('lara' in job['detectors'], job['kind'] == 'white')

    def test_slurm_spooled_launchers_preserve_allocation_and_arguments(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            srun = directory / 'srun'
            srun.write_text('#!' + sys.executable + '\n' +
                            'import os, sys\n'
                            'assert sys.argv[1] == "--ntasks=1"\n'
                            'assert "--resume" in sys.argv\n'
                            'assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"\n'
                            'assert os.environ["OMP_NUM_THREADS"] == "4"\n'
                            'os.execv(sys.argv[2], sys.argv[2:])\n')
            srun.chmod(0o755)
            for edition in ('ori', 'new_2025', 'new_2026'):
                spool = directory / 'slurm_script'
                spool.write_text((ROOT / f'eval_scripts/run_kmmlu_{edition}.sh').read_text())
                for submit_dir, override in ((ROOT, None), (ROOT / 'eval_scripts', None), (directory, ROOT)):
                    env = dict(os.environ, PYTHON=sys.executable, SLURM_JOB_ID='test',
                               SLURM_SUBMIT_DIR=str(submit_dir), SLURM_CPUS_PER_TASK='4',
                               CUDA_VISIBLE_DEVICES='3', PATH=str(directory) + os.pathsep + os.environ['PATH'])
                    env.pop('OMP_NUM_THREADS', None)
                    env.pop('KMMLU_REPO_ROOT', None)
                    if override:
                        env['KMMLU_REPO_ROOT'] = str(override)
                    output = subprocess.check_output(['bash', str(spool), '--model-group', 'white', '--dry-run'],
                                                     cwd=directory, env=env, text=True)
                    jobs = json.loads(output)['jobs']
                    self.assertEqual(len(jobs), 2)
                    self.assertTrue(all(job['kind'] == 'white' and 'lara' in job['detectors'] for job in jobs))

    @patch.dict(os.environ, {'OPENAI_API_KEY': 'offline-test'})
    def test_api_to_real_scorer_and_resume(self):
        from transformers import AutoTokenizer
        for probabilities in (True, False):
            with self.subTest(probabilities=probabilities), tempfile.TemporaryDirectory() as temp:
                args = parser().parse_args(['--dataset', 'ori', '--api-base-url', 'https://example.invalid/v1',
                                            '--output-root', temp, '--num-random-samples', '2'])
                rows = normalize([{'question': 'q1', 'options': ['a', 'b']},
                                  {'question': 'q2', 'options': ['a', 'b']}], 'test')
                from eval_scripts.kmmlu.run import BASELINES
                with patch('requests.Session') as session, patch.object(AutoTokenizer, 'from_pretrained') as tokenizer:
                    tokenizer.return_value.encode.side_effect = lambda text, **kw: list(text)
                    session.return_value.post.return_value = response(probabilities)
                    run_model(args, 'black', 'test-model', BASELINES, rows, {'revision': 'fixture'})
                    count = session.return_value.post.call_count
                    args.resume = True
                    run_model(args, 'black', 'test-model', BASELINES, rows, {'revision': 'fixture'})
                    self.assertEqual(session.return_value.post.call_count, count)
                directory = Path(temp) / 'ori/test-model'
                summary = json.loads((directory / 'evaluation_summary.json').read_text())
                self.assertEqual(summary['cdd_peak_score_alpha_0.05']['raw_scores']['mean'], 1.)
                self.assertEqual(summary['perplexity_score']['raw_scores']['count'], 2 if probabilities else 0)
                self.assertTrue(all(s['membership_metrics'] is None for s in summary.values()))
                scores = [json.loads(s) for s in (directory / 'all_method_scores.jsonl').read_text().splitlines()]
                self.assertTrue(all(s['ground_truth_label'] is None and s['sample_id'] for s in scores))
                status = json.loads((directory / 'method_status.json').read_text())
                self.assertEqual(status['self_critique']['status'], 'ready' if probabilities else 'unavailable')
                args.max_tokens += 1
                with self.assertRaisesRegex(ValueError, 'settings/input changed'):
                    run_model(args, 'black', 'test-model', BASELINES, rows, {'revision': 'fixture'})

    def test_white_box_generation_and_all_lara_layers(self):
        from transformers import AutoConfig, AutoTokenizer
        from eval_scripts.kmmlu.run import BASELINES, LARA, write_jsonl
        with tempfile.TemporaryDirectory() as temp:
            args = parser().parse_args(['--dataset', 'new_2025', '--output-root', temp])
            rows = normalize([{'question': 'q', 'options': ['a', 'b']}], 'test')
            commands = []
            def execute(args, argv):
                commands.append(argv)
                if Path(argv[0]).name == 'generate_full_data.py':
                    result = token_statistics(choice(), 'renorm')
                    output = dict(rows[0])
                    for field in ('original_greedy_results', 'original_random_results',
                                  'perturbed_greedy_results', 'critique_greedy_results', 'unfamiliar_greedy_results'):
                        output[field] = [result.copy()]
                    write_jsonl(Path(argv[argv.index('--output_file') + 1]), [output])
            with patch('eval_scripts.kmmlu.run.command', side_effect=execute), \
                    patch.object(AutoConfig, 'from_pretrained', return_value=Mock(num_hidden_layers=28)), \
                    patch.object(AutoTokenizer, 'from_pretrained') as tokenizer:
                tokenizer.return_value.encode.return_value = [1, 2, 3, 4, 5]
                run_model(args, 'white', 'Qwen/Qwen3-4B', BASELINES + LARA, rows, {'revision': 'fixture'})
            self.assertEqual(len(commands), 2)
            self.assertIn('--unlabeled', commands[0])
            self.assertIn('--scores_only', commands[1])
            layers = commands[1][commands[1].index('--rep_stiff_layers') + 1]
            self.assertEqual(layers.split(','), [f'L{i}' for i in range(28)])
            self.assertIn('self_critique_lara', commands[1])
            args.stage = 'score'
            args.resume = True
            args.lara_cache_only = True
            with patch('eval_scripts.kmmlu.run.command') as execute, \
                    patch.object(AutoConfig, 'from_pretrained', return_value=Mock(num_hidden_layers=28)), \
                    patch.object(AutoTokenizer, 'from_pretrained') as tokenizer:
                tokenizer.return_value.encode.return_value = [1, 2, 3, 4, 5]
                run_model(args, 'white', 'Qwen/Qwen3-4B', BASELINES + LARA, rows, {'revision': 'fixture'})
            execute.assert_called_once()
            self.assertIn('--rep_stiff_cache_only', execute.call_args.args[1])

    def test_lara_aggregation_accepts_unknown_membership(self):
        import numpy as np
        import pandas as pd
        from evaluate_all_methods import DetectorEvaluationApplication, _compute_rep_stiff_derived_columns
        args = DetectorEvaluationApplication.create_parser().parse_args([
            '--input_file', 'unused', '--output_summary_json', 'unused', '--output_plot', 'unused', '--scores_only'])
        frame = pd.DataFrame({'ground_truth_label': [None] * 3, 'self_critique_score': [.1, .2, .3]})
        layers = ['L0', 'L1', 'L2']
        for layer in layers:
            for metric in ('rsi', 'rsm', 'directional_collapse'):
                frame[f'rep_stiff_{metric}_{layer}_score'] = [1., 2., 4.]
        _compute_rep_stiff_derived_columns(frame, args, layers, None)
        self.assertTrue(np.isfinite(frame.rep_stiff_lara).all())
        self.assertTrue(np.isfinite(frame.self_critique_rep_stiff_lara_mix).all())
        self.assertTrue(frame.ground_truth_label.isna().all())

    def test_unlabeled_loader_preserves_default_validation(self):
        # Import only the dataset class to avoid starting/importing a GPU backend.
        import ast
        import pandas as pd
        source = ast.parse((ROOT / 'generate_full_data.py').read_text())
        node = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == 'EvaluationDataset')
        namespace = {'pd': pd, 'Path': Path}
        exec(compile(ast.Module(body=[node], type_ignores=[]), '<dataset>', 'exec'), namespace)
        loader = namespace['EvaluationDataset'].load_evaluation_tasks
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'input.jsonl'
            path.write_text(json.dumps({'prompt': [{'role': 'user', 'content': 'q'}]}) + '\n')
            with self.assertRaises(ValueError):
                loader(str(path))
            frame = loader(str(path), unlabeled=True)
            self.assertTrue(frame.member.isna().all())


if __name__ == '__main__':
    unittest.main()
