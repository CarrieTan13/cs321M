"""Full sweep: run all five experiments with the manuscript-quality settings.

Takes several hours on a modern laptop -- intended to be left running.
Writes CSVs to results/ (no _quickstart suffix) and figures to figures/.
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
    print(f"=== {mod} done in {time.time()-t0:.1f}s, rc={result.returncode} ===")


def main() -> None:
    t0 = time.time()
    print("LabOS full sweep: this will take a while.")
    for mod in [
        "experiments.e1_sample_efficiency",
        "experiments.e2_stepwise_vs_whole",
        "experiments.e3_tradeoff_detection",
        "experiments.e4_calibration",
        "experiments.e5_benchmark_irt",
    ]:
        _run_module(mod)
    _run_module("scripts.figures")
    print(f"\n=== full sweep complete in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
