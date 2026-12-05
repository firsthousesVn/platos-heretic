#!/bin/bash
# Run on the Faraday head node (submission only; no compute here).
#   REPO=~/platos-heretic VENV=~/venvs/heretic OUT=~/platos-heretic/runs/ablation bash scripts/faraday/submit_ablation.sh
# Resubmitting is safe: prep refuses changed arguments, finished variants are skipped.
set -euo pipefail
: "${REPO:?set REPO}" "${VENV:?set VENV}" "${OUT:?set OUT}"
export REPO VENV OUT ABL_ARGS="${ABL_ARGS:-}"
cd "$REPO"
N=$("$VENV/bin/python" -c "import tomllib,glob; print(1 + sum(len(tomllib.load(open(f,'rb'))['ablation']['variants']) for f in glob.glob('config.ablation*.toml')))")
PREP=$(sbatch --parsable --export=ALL --time=00:40:00 --job-name=heretic-abl-prep scripts/faraday/ablation.sbatch)
ARR=$(sbatch --parsable --export=ALL --dependency=afterok:$PREP --array=0-$((N - 1))%1 scripts/faraday/ablation.sbatch)
echo "prep job $PREP; variant array $ARR (0-$((N - 1)), one at a time). Watch: squeue -u \$USER ; cancel: scancel $PREP $ARR"
echo "results: $OUT/ablation.csv"
