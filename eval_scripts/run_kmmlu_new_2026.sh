#!/usr/bin/env bash
#SBATCH --job-name=kmmlu_new_2026
#SBATCH --partition=overcap
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:a40:1
#SBATCH --time=24:00:00
#SBATCH --output=kmmlu_new_2026-%j.out
#SBATCH --error=kmmlu_new_2026-%j.err

# Override partition/account/GPU type/resources with sbatch options before the filename.
set -euo pipefail

# sbatch runs a spooled copy of this file. Locate the shared checkout using the
# original script location, submission directory, or an explicit override.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${KMMLU_REPO_ROOT:-}" ]]; then
    REPO_ROOT="$KMMLU_REPO_ROOT"
else
    REPO_ROOT=""
    candidates=("$SCRIPT_DIR/..")
    if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
        candidates+=("$SLURM_SUBMIT_DIR" "$SLURM_SUBMIT_DIR/..")
    fi
    for candidate in "${candidates[@]}"; do
        if [[ -f "$candidate/eval_scripts/kmmlu/run.py" ]]; then
            REPO_ROOT="$candidate"
            break
        fi
    done
fi
if [[ -z "$REPO_ROOT" || ! -f "$REPO_ROOT/eval_scripts/kmmlu/run.py" ]]; then
    echo "Cannot locate KMMLU checkout. Submit from the repository root or export KMMLU_REPO_ROOT=/path/to/lara." >&2
    exit 1
fi
cd -- "$REPO_ROOT"
REPO_ROOT="$PWD"

# Resolve the environment without depending on interactive conda activation.
if [[ -z "${PYTHON:-}" && -x "$HOME/miniconda3/envs/eval/bin/python" ]]; then
    PYTHON="$HOME/miniconda3/envs/eval/bin/python"
fi
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-1}}"
# Keep Slurm's CUDA_VISIBLE_DEVICES assignment; never select a physical GPU here.
command=("${PYTHON:-python}" "$REPO_ROOT/eval_scripts/kmmlu/run.py" --dataset new_2026 --limit 50 --output-root "$REPO_ROOT/final_results/kmmlu_50" --resume "$@")
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    export SLURM_EXPORT_ENV=ALL
    exec srun --ntasks=1 "${command[@]}"
fi
exec "${command[@]}"
