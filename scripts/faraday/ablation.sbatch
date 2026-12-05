#!/bin/bash
# One ablation variant per array task, ONE GPU AT A TIME (%1), low priority (--nice), hard time cap.
# Submit with scripts/faraday/submit_ablation.sh, not directly.
#SBATCH --job-name=heretic-abl
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --nice=100
#SBATCH --output=%x_%A_%a.out
set -euo pipefail
cd "$REPO"
unset PYTHONPATH  # the python/3.12 module points this at anaconda site-packages
source "$VENV/bin/activate"
export PYTHONUTF8=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
if [ "${SLURM_ARRAY_TASK_ID:-prep}" = "prep" ] || [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
  python scripts/run_ablation.py prep --out "$OUT" $ABL_ARGS
else
  NAME=$(python scripts/run_ablation.py list --out "$OUT" | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" | cut -f1)
  echo "variant: $NAME"
  python scripts/run_ablation.py arm "$NAME" --out "$OUT"
fi
