#!/usr/bin/env bash
# Phase 5 full run (exact rerun command): cd phase5 && bash run_full.sh
# Each step is skipped if its output already exists, so the script can be resumed.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1
PY=../.venv/Scripts/python
[ -x "$PY" ] || PY=../.venv/bin/python
LOG=runs/full.log
mkdir -p runs
step() {
  local done_file=$1; shift
  if [ -e "$done_file" ]; then echo "SKIP $* (have $done_file)" | tee -a "$LOG"; return; fi
  local s=$(date +%s)
  echo "START $(date -Is) $*" | tee -a "$LOG"
  "$@" >> "$LOG" 2>&1
  echo "TIMING $* : $(( $(date +%s) - s ))s" | tee -a "$LOG"
}
step runs/phase1/result.json $PY phase1_transfer.py
step runs/phase2/result.json $PY phase2_rotation.py
for seed in 0 1 2; do
  for arm in D F C; do
    step runs/search/$arm/seed$seed/selection.json $PY search.py --arm $arm --seed $seed
  done
done
step runs/search/E/seed0/selection.json $PY search.py --arm E --seed 0
# Test split opened only after every arm's configuration is frozen above.
step runs/test/A/seed0/summary.json $PY evaluate.py --arm A
step runs/test/B/seed0/summary.json $PY evaluate.py --arm B
step runs/test/E/seed0/summary.json $PY evaluate.py --arm E
for seed in 0 1 2; do
  for arm in D F C; do
    step runs/test/$arm/seed$seed/summary.json $PY evaluate.py --arm $arm --seed $seed
  done
done
$PY analyze.py >> "$LOG" 2>&1
echo "FULL_DONE $(date -Is)" | tee -a "$LOG"
