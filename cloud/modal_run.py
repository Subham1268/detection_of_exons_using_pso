"""Re-run every post-search experiment on Modal GPUs, one container per step, in parallel.

    modal run cloud/modal_run.py --run smoke --smoke   # quick check with tiny settings
    modal run --detach cloud/modal_run.py --run run2  # full re-run; results land in the Modal volume
    modal volume get exon-cnn-pso-results run2 ./output_modal

training/trainer.py enables TensorFlow op determinism, so GPU runs repeat exactly.

The PSO and random searches (output/metrics/search) are reused, not re-run. Package versions
match requirements.txt; TensorFlow uses the CUDA build of the same version.
"""
import os
import shutil
import subprocess
import sys

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("tensorflow[and-cuda]==2.16.2", "keras==3.15.1", "numpy==1.26.4",
                 "biopython==1.88", "imbalanced-learn==0.14.2", "matplotlib==3.11.2",
                 "pandas==3.0.6", "pyswarms==1.3.0", "scikit-learn==1.9.1", "tabulate==0.10.0")
    .add_local_dir(ROOT, "/repo", ignore=[".venv", ".venv/**", ".git", ".git/**", "archive/**",
                                          "**/__pycache__/**", "output/**", "cloud/**", "*.log"])
    .add_local_dir(os.path.join(ROOT, "output", "metrics", "search"), "/seed/search")
)
vol = modal.Volume.from_name("exon-cnn-pso-results", create_if_missing=True)
app = modal.App("exon-cnn-pso-rerun", image=image)

# (script, argument); steps in one tuple run in sequence in the same container.
JOBS = [
    (("e3_final_evaluation.py", "pso"), ("e6_analyses.py", None)),
    (("e3_final_evaluation.py", "random"),),
    (("e3_final_evaluation.py", "default"),),
    (("e4_imbalance_and_ablation.py", "imbalance"),),
    (("e4_imbalance_and_ablation.py", "ablation"),),
    (("e5_baselines_and_window.py", "baselines"), ("e5_baselines_and_window.py", "window")),
    (("e1_leakage.py", "B"),),
    (("e1_leakage.py", "A"),),
]


@app.function(gpu="T4", cpu=4, memory=16384, timeout=4 * 3600, volumes={"/vol": vol})
def run_steps(steps, run="run1", smoke=False):
    out = f"/vol/{run}"
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    if not os.path.exists(os.path.join(out, "metrics", "search")):
        shutil.copytree("/seed/search", os.path.join(out, "metrics", "search"), dirs_exist_ok=True)
    env = dict(os.environ, EXON_RESULTS=out, TF_CPP_MIN_LOG_LEVEL="2", EXON_SMOKE="1" if smoke else "0")
    import tensorflow as tf
    print("TF", tf.__version__, "GPUs:", tf.config.list_physical_devices("GPU"), flush=True)
    codes = []
    for script, arg in steps:
        name = os.path.splitext(script)[0] + (f"_{arg}" if arg else "_run")
        with open(os.path.join(out, "logs", f"{name}.out"), "w") as f:
            rc = subprocess.run([sys.executable, f"experiments/{script}"] + ([arg] if arg else []),
                                cwd="/repo", env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        vol.commit()
        codes.append((name, rc))
        print(name, "exit", rc, flush=True)
        if rc:
            break
    return codes


@app.local_entrypoint()
def main(run: str = "run1", smoke: bool = False):
    for res in run_steps.starmap([(j, run, smoke) for j in JOBS], return_exceptions=True):
        print(res)
