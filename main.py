# main.py
"""Runs the full revised Exon-CNN-PSO pipeline (same as `bash run_all.sh`).

Usage: python main.py [--after-search]
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
STEPS = [
    ("e2_architecture_search.py", "pso"), ("e2_architecture_search.py", "random"),
    ("e1_leakage.py", "B"),
    ("e3_final_evaluation.py", "pso"), ("e3_final_evaluation.py", "random"), ("e3_final_evaluation.py", "default"),
    ("e4_imbalance_and_ablation.py", "imbalance"), ("e4_imbalance_and_ablation.py", "ablation"),
    ("e5_baselines_and_window.py", "baselines"), ("e5_baselines_and_window.py", "window"),
    ("e6_analyses.py", None), ("e1_leakage.py", "A"), ("fig_workflow.py", None), ("make_report.py", None),
]

if __name__ == "__main__":
    steps = STEPS[3:] if "--after-search" in sys.argv else STEPS
    for script, arg in steps:
        cmd = [sys.executable, os.path.join(ROOT, "experiments", script)] + ([arg] if arg else [])
        print("==", " ".join(cmd[1:]), flush=True)
        subprocess.run(cmd, check=True, cwd=ROOT)
