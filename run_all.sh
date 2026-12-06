#!/bin/bash
# Reproduces every number, table and figure of the revised manuscript.
# Usage: bash run_all.sh            (about 4-6 hours on a 10-core CPU)
set -e
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
export TF_CPP_MIN_LOG_LEVEL=2
mkdir -p results/logs
run() { echo "== $*"; $PY "$@" > "results/logs/$(basename "$1" .py)_${2:-run}.out" 2>&1; }

if [ "$1" != "--after-search" ]; then
  run experiments/e2_architecture_search.py pso
  run experiments/e2_architecture_search.py random
  run experiments/e1_leakage.py B
fi
run experiments/e3_final_evaluation.py pso
run experiments/e3_final_evaluation.py random
run experiments/e3_final_evaluation.py default
run experiments/e4_imbalance_and_ablation.py imbalance
run experiments/e4_imbalance_and_ablation.py ablation
run experiments/e5_baselines_and_window.py baselines
run experiments/e5_baselines_and_window.py window
run experiments/e6_analyses.py
run experiments/e1_leakage.py A
run experiments/fig_workflow.py
run experiments/make_report.py
echo "all done"
