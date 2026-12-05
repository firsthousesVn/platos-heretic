#!/bin/bash
# Run runner subcommands in sequence on ONE GPU, low priority. Each argument is one subcommand line:
#   REPO=~/platos-heretic VENV=~/venvs/heretic OUT=~/platos-heretic/runs/ablation \
#     sbatch --export=ALL --time=01:30:00 scripts/faraday/steps.sbatch "verify 1-ara-lora" "parity 3-ara-hooks"
#SBATCH --job-name=heretic-steps
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --nice=100
#SBATCH --output=logs/%x_%j.out
set -uo pipefail
cd "$REPO"
unset PYTHONPATH
source "$VENV/bin/activate"
export PYTHONUTF8=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false ABL_TMP="${TMPDIR:-/tmp}"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
status=0
for step in "$@"; do
  echo "=== $step  $(date +%T)"
  # shellcheck disable=SC2086
  python scripts/run_ablation.py $step --out "$OUT" || { echo "FAILED: $step"; status=1; }
done
exit $status
