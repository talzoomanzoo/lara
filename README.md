![EMNLP 2026 city skyline](assets/EMNLP2026_city-line.png)

# LaRA: Layer-wise Representation Analysis for Detecting Data Contamination in RL Post-Training

Official implementation · **EMNLP 2026 Findings**

[Paper (arXiv)](https://arxiv.org/abs/2605.29888) · [Project page](https://talzoomanzoo.github.io/lara-project-page/) · [Model collection](https://huggingface.co/collections/talzoomanzoo/lara-contamination)

Implementation was based on the original code from [RL-Data-Contamination](https://github.com/yongding-tao/RL-Data-Contamination).

LaRA analyzes a model's internal representations across layers to detect data contamination after reinforcement learning (RL) post-training. This repository provides the LaRA detector, baseline detectors, evaluation scripts, and code for training contaminated models.

![LaRA method overview: controlled perturbations, representation geometry, and layer-wise contamination scores](assets/method_overview.png)

**Method overview.** LaRA removes key information from a question and creates variants that preserve its meaning. It measures representation shift, directional collapse, and local rigidity across layers, combining these signals into a contamination score. Higher scores indicate stronger evidence of contamination.

![Motivation for LaRA: output probability miscalibration and changes in internal representations](assets/motivating_figure.png)

**Why look inside the model?** Miscalibrated output probabilities can make contamination difficult to detect. LaRA examines how internal representations respond to perturbed questions, capturing changes in magnitude, direction, and variance across layers.

---

## 1. Set up the environment

Requires Linux, NVIDIA GPUs, and CUDA compatible with PyTorch and FlashAttention. Run all commands from the repository root.

```bash
conda create -n rl-contamination python=3.10 -y
conda activate rl-contamination

pip install -r RL_Contaminate/verl/verl/requirements.txt
pip install --no-build-isolation -e RL_Contaminate/verl
pip install -e RL_Contaminate/verl/verl
pip install scikit-learn tqdm requests python-dotenv hf_transfer

export PYTHONPATH="$PWD/RL_Contaminate/verl:$PWD/RL_Contaminate/verl/verl:${PYTHONPATH:-}"
export PYTHON="$(command -v python)"
```

LaRA and Self-Critique + LaRA require an OpenRouter API key:

```bash
export OPENROUTER_API_KEY="your-openrouter-api-key"
```

## 2. Train a model

Prepare training and validation Parquet files, then review the model and GPU settings in the selected [training script](RL_Contaminate/train_scripts/).

To train EURUS on four GPUs:

```bash
export TRAIN_FILE="/absolute/path/to/train.parquet"
export VAL_FILE="/absolute/path/to/validation.parquet"
export WANDB_MODE=offline

CUDA_VISIBLE_DEVICES=0,1,2,3 bash RL_Contaminate/train_scripts/eurus_grpo.sh
```

## 3. Evaluate a model

```bash
# Evaluate LaRA on EURUS KK epoch 0.
CUDA_VISIBLE_DEVICES=0 bash eval_scripts/KK/run_eurus_grpo_kk_mia_epoch_0.sh \
    --detectors lara

# Evaluate selected detectors across EURUS KK checkpoints.
bash eval_scripts/run_collection.sh \
    --family eurus --task kk --detectors lara ppl mink

# Evaluate all published checkpoints with all detectors.
bash eval_scripts/run_collection.sh
```
## 4. Compare KMMLU-Pro editions

The three launchers score the original, 2025, and 2026 `kmmlu_pro` / `test`
configurations. Each runs these exact model IDs by default:

- API (OpenRouter): `anthropic/claude-opus-5.5`, `openai/gpt-6.1-sol`,
  `google/gemini-3.8-flash`, `anthropic/claude-sonnet-5.5`.
- Local: `Qwen/Qwen3-4B`, `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`.

The API endpoint defaults to **OpenRouter at `https://openrouter.ai/api/v1`**;
no base URL configuration is needed. Export `OPENROUTER_API_KEY` before submission.
Override the endpoint with `OPENAI_BASE_URL` or `--api-base-url` when using a
different server, and select its credential with `--api-key-env OPENAI_API_KEY`.
For a local vLLM server without authentication, set `OPENAI_API_KEY=EMPTY` and
pass `--api-base-url http://localhost:8000/v1 --api-key-env OPENAI_API_KEY`. Local LaRA also needs `OPENROUTER_API_KEY` for its existing
question-perturbation service. Hugging Face access to the original dataset
requires accepting its access conditions and authenticating with `HF_TOKEN`.

```bash
# Optional override for a remote gateway:
# export OPENAI_BASE_URL="https://YOUR-GATEWAY/v1"
# Export OPENAI_API_KEY and OPENROUTER_API_KEY in your shell.

# Inspect all six model/method combinations without downloads or API calls.
bash eval_scripts/run_kmmlu_ori.sh --dry-run

# Submit from the repository root. Each job scores 50 questions with all six models sequentially.
# Add your cluster's --partition / --account options before the script filename.
sbatch eval_scripts/run_kmmlu_ori.sh
sbatch eval_scripts/run_kmmlu_new_2025.sh
sbatch eval_scripts/run_kmmlu_new_2026.sh
```

The launchers default to **50 unique questions per dataset**, sampled with seed 42.
Every model receives the same selected questions within an edition. Pilot outputs
are saved under `final_results/kmmlu_50/<edition>/<model>/`. To run the full
datasets later, pass `--limit 0 --output-root final_results/kmmlu_full`.

Each Slurm job requests one A40 GPU, eight CPUs, 32 GiB RAM, and 24 hours.
The A40 default matches the runner's bfloat16 precision; override the GPU type
with, for example, `sbatch --gres=gpu:l40s:1 ...`. The partition defaults to
`overcap`; the account is left to your cluster default. Override resources on the `sbatch`
command line; the scripts preserve Slurm's GPU assignment. Logs are written as
`kmmlu_<edition>-<jobid>.out` and `.err` in the submission directory. Resume is
enabled automatically, so rerun the same submission after an interrupted job.
Do not submit the same edition/model/output directory twice concurrently.

API generation uses **eight concurrent question workers per job** by default.
Set `--api-workers 4` (or `1` for serial execution) to change concurrency. Each
worker owns its HTTP session and checkpoints every response; completed answers
and random samples are reused on resume, and final rows remain in input order.
The limit is per job: three simultaneous edition jobs can issue 24 requests at
once. Network failures, HTTP 429/5xx, and transient in-flight budget errors retry
with bounded backoff; authentication and exhausted-credit errors stop new rows.

Generation and scoring can run separately, so local GPU inference does not wait
for API generation or LaRA's perturbation requests:

```bash
# Resume local generation, including partially generated datasets.
sbatch eval_scripts/run_kmmlu_new_2026.sh --model-group white --stage generate
# Later score the saved generations (LaRA requires working OpenRouter credits).
sbatch eval_scripts/run_kmmlu_new_2026.sh --model-group white --stage score
# Run API generation/scoring concurrently with local inference, without a GPU.
sbatch --gres=none --cpus-per-task=2 --mem=8G eval_scripts/run_kmmlu_new_2026.sh --model-group black --api-workers 8
```

On resume, the runner reuses the saved prepared dataset snapshot. It validates
sampling settings and the input digest before reusing model outputs. Worker
counts, model selection and stage can change without invalidating checkpoints.
After reviewing a code-only update, add `--allow-code-change` to resume older
runs; previous configurations are archived in `.run_config_history/`. Changed
prompts, sampling settings or inputs still require another output directory.
A per-model file lock prevents two jobs from writing the same checkpoints.

For just the two local models (including LaRA), submit:

```bash
sbatch eval_scripts/run_kmmlu_ori.sh --model-group white
sbatch eval_scripts/run_kmmlu_new_2025.sh --model-group white
sbatch eval_scripts/run_kmmlu_new_2026.sh --model-group white

# API-only jobs can release the GPU request; select a CPU partition if required.
sbatch --gres=none --cpus-per-task=2 --mem=8G eval_scripts/run_kmmlu_ori.sh --model-group black
```

Export API keys and `HF_TOKEN` before submission. The launchers use
`$HOME/miniconda3/envs/eval/bin/python` when available; set `PYTHON` to an absolute
interpreter path to override this. They also work with `bash` inside an existing
allocation. When submitting from outside the checkout, export
`KMMLU_REPO_ROOT=/absolute/path/to/lara`; this also handles Slurm's spooled script
location. The checkout, environment, model cache, and output directory must be
accessible on the compute node.

API-only jobs call OpenRouter directly and require outbound access from compute
nodes. These jobs do not start an API server. If you override the URL to
`localhost:8000`, it refers to the **allocated compute node**, not the login node.
The local white-box path loads its models directly and needs no API server for
target-model inference.

All launchers accept the same options; use `--help`. For a small run, use
`--limit 10 --output-root final_results/kmmlu_smoke`. Use a separate output root
when changing settings or inputs. `--model-group black` / `white` selects a group;
`--black-models` accepts gateway-specific aliases. The gateway must actually
serve the supplied IDs; no model substitution is performed. `--data-file`
accepts a local JSONL export with `question` and `options` fields, and
`--prepare-only` validates/prepares inputs without inference.

The seven baseline methods are PPL, Min-K, Min-K++, RECALL, CDD, Self-Critique,
and Self-Critique Ablation. Local models additionally run LaRA and
Self-Critique + LaRA. All seven baselines are requested for API models, but
PPL/Min-K/RECALL need sampled-token log probabilities, and Min-K++/Self-Critique
need top-token distributions. If the endpoint rejects or omits these data,
those scores remain null and `method_status.json` records missing prerequisites.
They cannot be computed faithfully from text-only responses. The runner retries
explicitly unsupported probability parameters; authentication, model, and other
request errors remain failures. One model's failure does not prevent the others
from running, and any failed model causes a nonzero launcher exit status.

The pilot outputs go under `final_results/kmmlu_50/<edition>/<model>/`:

- `run_config.json`, `input.jsonl`: dataset revision/hash, settings, and question metadata.
- `generated.jsonl`, `api_cache/`: generation data and resumable API responses.
- `scoring_input.jsonl`: outputs with common CDD tokenization.
- `all_method_scores.jsonl`: per-question raw scores, preserving unknown membership.
- `evaluation_summary.json`: counts, means, medians, standard deviations, and per-license summaries.
- `method_status.json`, `method_directions.json`: input availability and score directions.

Local LaRA scoring prepares perturbations once per question and reuses pooled
representations across layers and metrics. Each question has a shared budget of
24 perturbation API attempts (including worker threads and nested retries), with
a maximum 30-second request timeout. Exhausted budgets produce missing scores
and a warning, never a fabricated score. Logs report API attempts, unique model
inputs, and elapsed time per question. The in-memory cache is released between
questions. Perturbation arrays use strict JSON object schemas to preserve LaTeX
backslashes and exact item counts. JSON input boundaries keep numbered subparts
and answer choices inside their parent question, and output limits scale with
text length. Cached and newly generated paraphrases must preserve the number
of `[BLANK]` placeholders. The response wrapper is removed before the existing
validators run.
For recovery with existing perturbations, add `--lara-cache-only`
to a scoring invocation. This makes zero perturbation API attempts; questions
with incomplete caches retain missing scores. The mode is recorded in the run
configuration and uses a separate scoring checkpoint identity. Existing generation/perturbation files are reused; evaluator code
changes create a new scoring-checkpoint identity so old layer scores are not
mixed with scores from the updated evaluator.

Higher `raw_score * direction` indicates stronger contamination evidence.
Scores are **signals, not contamination probabilities**. No membership labels
are inferred from exam years, and no AUC/F1 is reported. Only question text and
numbered options enter target-model prompts; solutions and years are excluded.
CDD uses the same `--cdd-tokenizer` for all models (default Qwen3-4B), so API
text can be compared without claiming access to private provider tokenizers.
Probability moments use the same top-20 approximation by default; actual returned
candidate counts can differ by endpoint. These follow the repository's
response-based detectors, rather than teacher-forced likelihood of the exam text.

LaRA defaults to within-edition standardization when no clean reference exists,
and its rank-fused scores also depend on the evaluation cohort. **Do not compare
those normalized means across years as absolute contamination levels.** For
LaRA comparisons, supply the same held-out, model-specific `--clean-reference`
JSON across all three editions and select one local model per invocation, e.g.
`--model-group white --white-models Qwen/Qwen3-4B --clean-reference /path/qwen-ref.json`.
The existing reference format maps `L0`, `L1`, … to `rsi`, `rsm`, and
`directional_collapse` objects containing `mean`/`std`. Compare raw components and
matched license/subject cohorts as well: exam difficulty and domain mix can
change scores without training-data exposure. An earlier public release alone
does not establish contamination.

Offline regression checks (no model downloads or paid API calls):

```bash
"${PYTHON:-python}" -m unittest discover -s eval_scripts/kmmlu -p 'test_*.py'
```
