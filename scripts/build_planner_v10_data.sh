#!/usr/bin/env bash
# Build the planner v10 data (320k train rows + 2k val) and time it.
#   scripts/build_planner_v10_data.sh [OUT_DIR] [JOBS]
# Defaults: OUT_DIR=data, JOBS=2. Deterministic: the same seed gives the same files
# whatever JOBS is. Extra arguments after JOBS go to build_planner_v10_data.py.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-data}
JOBS=${2:-2}
shift $(( $# > 2 ? 2 : $# ))
PY=${PYTHON:-python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
mkdir -p "$OUT"
start=$(date +%s)
PYTHONPATH=src "$PY" scripts/build_planner_v10_data.py --out-dir "$OUT" --jobs "$JOBS" "$@" | tee "$OUT/planner_v10_build.log"
echo "wall $(( $(date +%s) - start )) s" | tee -a "$OUT/planner_v10_build.log"
sha256sum "$OUT/planner_v10_train.jsonl" "$OUT/planner_v10_val.jsonl" | tee -a "$OUT/planner_v10_build.log"
