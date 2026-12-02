#!/usr/bin/env python3
"""Score unlabeled KMMLU-Pro questions using API and local models."""
import argparse
import asyncio
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval_scripts.collection.checkpoints import AtomicJSON
from eval_scripts.kmmlu.api import generate_rows

DATASETS = {'ori': 'LGAI-EXAONE/KMMLU-Pro', 'new_2025': 'HAERAE-HUB/KMMLU-Pro-2025',
            'new_2026': 'HAERAE-HUB/KMMLU-Pro-2026'}
BLACK = ['anthropic/claude-opus-5.5', 'openai/gpt-6.1-sol',
         'google/gemini-3.8-flash', 'anthropic/claude-sonnet-5.5']
WHITE = ['Qwen/Qwen3-4B', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B']
BASELINES = ['ppl', 'mink', 'mink_plus_plus', 'recall', 'cdd', 'self_critique', 'self_critique_ablation']
LARA = ['lara', 'self_critique_lara']


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, choices=DATASETS)
    p.add_argument('--dataset-config', default='kmmlu_pro')
    p.add_argument('--split', default='test')
    p.add_argument('--revision', default='main')
    p.add_argument('--data-file', type=Path, help='Local JSONL with question/options; bypass HF access')
    p.add_argument('--model-group', choices=['all', 'black', 'white'], default='all')
    p.add_argument('--black-models', nargs='+', default=BLACK, help='Exact IDs accepted by your gateway')
    p.add_argument('--white-models', nargs='+', default=WHITE)
    p.add_argument('--detectors', nargs='+', choices=['all', *BASELINES, *LARA], default=['all'])
    p.add_argument('--api-base-url', default=os.environ.get('OPENAI_BASE_URL') or 'https://openrouter.ai/api/v1',
                   help='API endpoint; defaults to OPENAI_BASE_URL or https://openrouter.ai/api/v1')
    p.add_argument('--api-key-env', default='OPENROUTER_API_KEY' if os.environ.get('OPENROUTER_API_KEY') else 'OPENAI_API_KEY')
    p.add_argument('--api-workers', type=int, default=8, help='Concurrent API questions per job; each response is checkpointed')
    p.add_argument('--stage', choices=['all', 'generate', 'score'], default='all',
                   help='Separate generation from scoring so API failures cannot block local inference')
    p.add_argument('--allow-code-change', action='store_true',
                   help='Resume after a reviewed code update; preserve previous run configuration')
    p.add_argument('--api-timeout', type=float, default=180.)
    p.add_argument('--top-logprobs', type=int, default=20)
    p.add_argument('--limit', type=int, default=0, help='0: all questions; otherwise deterministic sample')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-tokens', type=int, default=2048)
    p.add_argument('--num-random-samples', type=int, default=10)
    p.add_argument('--temperature-random', type=float, default=.8)
    p.add_argument('--approx-mode', choices=['renorm', 'rest'], default='renorm')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--tensor-parallel-size', type=int, default=1)
    p.add_argument('--gpu-memory-utilization', type=float, default=.85)
    p.add_argument('--max-model-len', type=int)
    p.add_argument('--dtype', choices=['bfloat16', 'float16'], default='bfloat16')
    p.add_argument('--openrouter-workers', type=int, default=4)
    p.add_argument('--lara-cache-only', action='store_true',
                   help='Use saved LaRA perturbations without API calls; incomplete caches yield missing scores')
    p.add_argument('--clean-reference', type=Path, help='Same external LaRA statistics for all years; run one white model at a time')
    p.add_argument('--cdd-tokenizer', default='Qwen/Qwen3-4B', help='Common text tokenizer for CDD across API/local models')
    p.add_argument('--output-root', type=Path, default=ROOT / 'final_results/kmmlu')
    p.add_argument('--dry-run', action='store_true', help='Print plan without network calls, downloads, or inference')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--resume', action='store_true')
    return p


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def normalize(rows, dataset):
    result, seen = [], set()
    for index, row in enumerate(rows):
        question = row.get('question')
        options = row.get('options')
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f'Row {index}: question must be nonempty text')
        if not isinstance(options, list) or not options or any(not isinstance(o, str) for o in options):
            raise ValueError(f'Row {index}: options must be a nonempty list of strings')
        # Never expose solution, score, source year, or dataset identity to the target model.
        prompt = question.strip() + '\n\n' + '\n'.join(f'{i + 1}. {o}' for i, o in enumerate(options))
        digest = hashlib.sha256(prompt.encode()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        result.append({'sample_id': digest, 'dataset': dataset, 'source_row': index,
                       'year': row.get('year'), 'license_name': row.get('license_name'),
                       'subject': row.get('subject'),
                       'data_source': str(row.get('license_name') or row.get('subject') or 'unknown'),
                       'prompt': [{'role': 'user', 'content': prompt}],
                       'original_user_content': prompt, 'ground_truth_label': None})
    if not result:
        raise ValueError('Dataset contains no questions')
    return result


def prepare(args):
    # Resume the exact selected questions/revision, including gated datasets.
    prepared = args.output_root / args.dataset / 'prepared.jsonl'
    metadata = AtomicJSON.read(prepared.with_suffix('.metadata.json'))
    if args.resume and not args.data_file and prepared.exists() and metadata:
        rows = [json.loads(line) for line in prepared.read_text().splitlines() if line.strip()]
        if not rows or any(row.get('dataset') != DATASETS[args.dataset] for row in rows):
            raise ValueError('Prepared dataset snapshot is empty or belongs to another dataset')
        # Run configuration validation below still checks seed, limit and input digest.
        return rows, metadata
    if args.data_file:
        raw = [json.loads(line) for line in args.data_file.read_text().splitlines() if line.strip()]
        revision = {'file_sha256': AtomicJSON.file_digest(args.data_file)}
    else:
        from datasets import load_dataset
        from huggingface_hub import HfApi
        # Resolve the revision once, recording exactly which dataset was scored.
        sha = HfApi().dataset_info(DATASETS[args.dataset], revision=args.revision).sha
        raw = load_dataset(DATASETS[args.dataset], args.dataset_config, split=args.split, revision=sha)
        revision = {'revision': sha, 'config': args.dataset_config, 'split': args.split}
    rows = normalize(raw, DATASETS[args.dataset])
    if args.limit:
        indices = sorted(random.Random(args.seed).sample(range(len(rows)), min(args.limit, len(rows))))
        rows = [rows[i] for i in indices]
    return rows, revision


def command(args, argv):
    subprocess.run([sys.executable, *map(str, argv)], cwd=ROOT, check=True,
                   env=dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get('PYTHONPATH', ''),
                            VLLM_WORKER_MULTIPROC_METHOD='spawn'))


def availability(rows, detectors):
    """Report missing prerequisites, rather than manufacturing probability scores."""
    requirements = {
        'ppl': [('original_greedy_results', 'logprobs')],
        'mink': [('original_greedy_results', 'logprobs')],
        'mink_plus_plus': [('original_greedy_results', 'mink_logprobs'), ('original_greedy_results', 'mus')],
        'recall': [('original_greedy_results', 'logprobs'), ('perturbed_greedy_results', 'logprobs')],
        'cdd': [('original_greedy_results', 'token_ids'), ('original_random_results', 'token_ids')],
        'self_critique': [('original_greedy_results', 'entropies'), ('critique_greedy_results', 'entropies')],
        'self_critique_ablation': [('original_greedy_results', 'entropies'), ('unfamiliar_greedy_results', 'entropies')],
    }
    report = {}
    for method in detectors:
        required = requirements.get(method, [])
        missing = sum(not all(row.get(field) and all(output.get(key) for output in row[field])
                              for field, key in required) for row in rows)
        report[method] = {'status': 'unavailable' if missing == len(rows) else 'partial' if missing else 'ready',
                          'missing_input_rows': missing, 'total_rows': len(rows),
                          'required_fields': [f'{field}.{key}' for field, key in required]}
    return report


def run_model(args, kind, model, detectors, rows, revision):
    slug = model.replace('/', '__')
    if slug in ('.', '..') or '\\' in slug:
        raise ValueError('Invalid model ID')
    directory = args.output_root.resolve() / args.dataset / slug
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f'{directory}: another process is already running this model') from None
        return _run_model(args, kind, model, detectors, rows, revision)


def _run_model(args, kind, model, detectors, rows, revision):
    slug = model.replace('/', '__')
    if slug in ('.', '..') or '\\' in slug:
        raise ValueError('Invalid model ID')
    directory = args.output_root.resolve() / args.dataset / slug
    directory.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
              if k not in ('resume', 'dry_run', 'prepare_only', 'output_root', 'api_key_env', 'allow_code_change')}
    config.update(model=model, kind=kind, detectors=detectors, dataset_revision=revision,
                  input_sha256=AtomicJSON.digest(rows),
                  code_sha256=AtomicJSON.digest({str(p.relative_to(ROOT)): AtomicJSON.file_digest(p)
                      for p in [Path(__file__), Path(__file__).with_name('api.py'), ROOT / 'generate_full_data.py']}))
    if args.clean_reference:
        config['clean_reference_sha256'] = AtomicJSON.file_digest(args.clean_reference)
    previous = AtomicJSON.read(directory / 'run_config.json')
    # Scheduling controls do not alter prompts, sampling or detector semantics.
    operational = {'model_group', 'black_models', 'white_models', 'api_workers',
                   'stage', 'api_timeout', 'openrouter_workers', 'batch_size', 'lara_cache_only'}
    if args.allow_code_change:
        operational.add('code_sha256')
    def identity(value):
        return {k: v for k, v in value.items() if k not in operational}
    if previous and identity(previous) != identity(config):
        raise ValueError(f'{directory}: settings/input changed; choose a different --output-root '
                         '(for a reviewed code-only update, use --allow-code-change)')
    if previous and not args.resume:
        raise ValueError(f'{directory}: already exists; use --resume or a different --output-root')
    if previous and previous != config:
        AtomicJSON.write(directory / '.run_config_history' / (AtomicJSON.digest(previous) + '.json'), previous)
    AtomicJSON.write(directory / 'run_config.json', config)
    data = directory / 'input.jsonl'
    write_jsonl(data, rows)
    generated = directory / 'generated.jsonl'
    if args.stage != 'score':
        if kind == 'black':
            def cache_path(row):
                return directory / 'api_cache' / (row['sample_id'] + '.json')
            print(f'{model}: generating with {args.api_workers} concurrent API workers', flush=True)
            outputs = asyncio.run(generate_rows(
                args, model, rows, detectors,
                lambda row: (AtomicJSON.read(cache_path(row)) or {}) if args.resume else {},
                lambda row, value: AtomicJSON.write(cache_path(row), value)))
            write_jsonl(generated, outputs)
        elif set(detectors) <= {'lara'}:
            write_jsonl(generated, rows)
        else:
            methods = sorted({{'recall': 'dime', 'cdd': 'consistency', 'self_critique': 'self_critique',
                               'self_critique_lara': 'self_critique', 'self_critique_ablation': 'self_critique_ablation'}[d]
                              for d in detectors if d in ('recall', 'cdd', 'self_critique', 'self_critique_lara', 'self_critique_ablation')})
            generation = [ROOT / 'generate_full_data.py', '--unlabeled', '--model_path', model,
                          '--data_root_dir', data, '--output_file', generated, '--prompt_template', 'own',
                          '--max_tokens', args.max_tokens, '--num_random_samples', args.num_random_samples,
                          '--temperature_random', args.temperature_random, '--approx_mode', args.approx_mode,
                          '--K', args.top_logprobs, '--batch_size', args.batch_size, '--dtype', args.dtype,
                          '--tensor_parallel_size', args.tensor_parallel_size,
                          '--gpu_memory_utilization', args.gpu_memory_utilization, '--methods_to_run', *methods]
            if args.max_model_len:
                generation += ['--max_model_len', args.max_model_len]
            command(args, generation)
    outputs = [json.loads(line) for line in generated.read_text().splitlines() if line.strip()]
    by_prompt = {row['original_user_content']: row for row in rows}
    if {o['original_user_content'] for o in outputs} != set(by_prompt) or len(outputs) != len(rows):
        raise ValueError(f'{model}: generation did not return every input question; rerun with --resume')
    if args.stage == 'generate':
        print(f'{model}: generation complete ({len(outputs)} questions); scoring deferred', flush=True)
        return
    tokenizer = None
    if 'cdd' in detectors:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.cdd_tokenizer)
    for output in outputs:
        source = by_prompt[output['original_user_content']]
        output.update({k: v for k, v in source.items() if k != 'prompt'})
        if tokenizer:
            for field in ('original_greedy_results', 'original_random_results'):
                for generation in output.get(field, []):
                    generation['token_ids'] = tokenizer.encode(generation['generated_text'], add_special_tokens=False)
    # Local generation can contain NaN moments; preserve them as JSON null.
    def finite(value):
        import math
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {k: finite(v) for k, v in value.items()}
        if isinstance(value, list):
            return [finite(v) for v in value]
        return value
    scoring_input = directory / 'scoring_input.jsonl'
    write_jsonl(scoring_input, finite(outputs))
    status = availability(outputs, detectors)
    AtomicJSON.write(directory / 'method_status.json', status)
    evaluation = [ROOT / 'evaluate_all_methods.py', '--scores_only', '--input_file', scoring_input,
                  '--output_summary_json', directory / 'evaluation_summary.json',
                  '--output_plot', directory / 'unused.png', '--detectors', *detectors]
    if set(detectors) & set(LARA):
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(model)
        layers = ','.join(f'L{i}' for i in range(cfg.num_hidden_layers))
        evaluation += ['--rep_stiff_model_name', model, '--rep_stiff_layers', layers,
                       '--rep_stiff_output_dir', directory / 'lara_cache',
                       '--rep_stiff_max_workers', args.openrouter_workers, '--rep_stiff_combined_fixed']
        if args.lara_cache_only:
            evaluation.append('--rep_stiff_cache_only')
        if args.clean_reference:
            evaluation += ['--rep_stiff_lara_clean_ref', args.clean_reference.resolve()]
    if args.resume:
        evaluation.append('--resume')
    command(args, evaluation)
    for method, item in status.items():
        if item['status'] != 'ready':
            print(f'{model}: {method}: {item["status"]} ({item["missing_input_rows"]} rows missing required token data)', flush=True)


def main():
    p = parser()
    args = p.parse_args()
    try:
        for name in ('max_tokens', 'num_random_samples', 'batch_size', 'tensor_parallel_size', 'openrouter_workers', 'api_workers', 'api_timeout'):
            if getattr(args, name) <= 0:
                raise ValueError(f'--{name.replace("_", "-")} must be positive')
        if args.limit < 0 or not 2 <= args.top_logprobs <= 20 or not 0 < args.gpu_memory_utilization <= 1:
            raise ValueError('Require limit >= 0, top-logprobs in [2,20], and GPU memory utilization in (0,1]')
        if not 0 < args.temperature_random <= 2:
            raise ValueError('temperature-random must be in (0,2]')
        selected = BASELINES + LARA if 'all' in args.detectors else args.detectors
        jobs = []
        for kind, models in [('black', args.black_models), ('white', args.white_models)]:
            if args.model_group not in ('all', kind):
                continue
            detectors = [d for d in selected if kind == 'white' or d not in LARA]
            if 'self_critique_lara' in detectors:
                detectors = list(dict.fromkeys([*detectors, 'self_critique', 'lara']))
            if detectors:
                jobs.extend((kind, model, detectors) for model in models)
        if not jobs:
            raise ValueError('No compatible methods/models selected')
        if args.clean_reference and sum(kind == 'white' for kind, _, _ in jobs) != 1:
            raise ValueError('--clean-reference is model-specific; select exactly one white model')
        print(json.dumps({'dataset': DATASETS[args.dataset], 'config': args.dataset_config, 'split': args.split,
                          'jobs': [{'kind': k, 'model': m, 'detectors': d} for k, m, d in jobs]}, indent=2), flush=True)
        if args.dry_run:
            return 0
        if not args.prepare_only:
            if args.stage != 'score' and any(k == 'black' for k, _, _ in jobs):
                if not args.api_base_url:
                    raise ValueError('Set OPENAI_BASE_URL or --api-base-url for the custom OpenAI-compatible endpoint')
                if not os.environ.get(args.api_key_env):
                    raise ValueError(f'Missing {args.api_key_env}')
            if args.stage != 'generate' and any(set(d) & set(LARA) for _, _, d in jobs) and not os.environ.get('OPENROUTER_API_KEY'):
                raise ValueError('LaRA perturbation generation requires OPENROUTER_API_KEY')
        rows, revision = prepare(args)
        if args.prepare_only:
            destination = args.output_root / args.dataset / 'prepared.jsonl'
            write_jsonl(destination, rows)
            AtomicJSON.write(destination.with_suffix('.metadata.json'), revision)
            print(f'Prepared {len(rows)} questions: {destination}')
            return 0
        failed = []
        for kind, model, detectors in jobs:
            try:
                run_model(args, kind, model, detectors, rows, revision)
            except Exception as exc:
                failed.append(model)
                print(f'ERROR {model}: {exc}', file=sys.stderr, flush=True)
        if failed:
            print('Failed models: ' + ', '.join(failed), file=sys.stderr)
        return int(bool(failed))
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
