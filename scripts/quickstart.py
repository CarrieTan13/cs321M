"""Quickstart: run all five experiments at small scale and render figures.

Runs in ~3-7 minutes on a modern laptop. Produces CSVs in results/ and
PNG + PDF figures in figures/, suffixed with _quickstart so they don't
overwrite full-sweep results.

For the full-sweep version, use scripts/run_all.py.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_module(mod: str, *args: str) -> None:
    cmd = [sys.executable, "-m", mod, *args]
    print(f"\n>>> {' '.join(cmd)}")
    t0 = time.time()
    result = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"!!! {mod} exited with code {result.returncode}")
    else:
        print(f"=== {mod} done in {elapsed:.1f}s ===")


def main() -> None:
    t0 = time.time()
    print("LabOS quickstart: running 5 experiments + figures")
    print(f"repo root: {REPO_ROOT}")
    for mod in [
        "experiments.e1_sample_efficiency",
        "experiments.e2_stepwise_vs_whole",
        "experiments.e3_tradeoff_detection",
        "experiments.e4_calibration",
        "experiments.e5_benchmark_irt",
    ]:
        _run_module(mod, "--quickstart")
    _run_module("scripts.figures", "--quickstart")
    print(f"\n=== quickstart complete in {time.time() - t0:.1f}s ===")
    print(f"CSVs    -> {REPO_ROOT / 'results'}")
    print(f"figures -> {REPO_ROOT / 'figures'}")


if __name__ == "__main__":
    main()
