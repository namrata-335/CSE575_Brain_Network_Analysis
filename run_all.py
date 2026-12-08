"""Runs the whole pipeline in order, from data/normalized to the figures.

    python run_all.py            full run (about 18 min), writes results/
    python run_all.py --quick    short test run (about 3 min), writes results_quick/

The MATLAB steps are not run; their output is already in data/normalized.
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))


def run(script, *args, output_file=None):
    cmd = [sys.executable, os.path.join(ROOT, script), *args]
    print(f"\n=== {script} {' '.join(args)}", flush=True)
    env = dict(os.environ, MPLBACKEND="Agg")
    if output_file is None:
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)
        return
    result = subprocess.run(cmd, cwd=ROOT, env=env, check=True,
                            capture_output=True, text=True)
    print(result.stdout, end="")
    with open(output_file, "w") as handle:
        handle.write(result.stdout)
    print(f"(saved to {os.path.relpath(output_file, ROOT)})")


def check_features():
    """The regenerated features must match the team's committed spreadsheet."""
    import numpy as np
    import pandas as pd

    new = pd.read_csv(os.path.join(ROOT, "organized_brain_features.csv"))
    old = pd.read_excel(os.path.join(ROOT, "data", "organized_brain_features.xlsx"))
    if list(new.columns) != list(old.columns) or list(new["Subject_ID"]) != list(old["Subject_ID"]):
        sys.exit("Regenerated features do not have the same subjects/columns as "
                 "data/organized_brain_features.xlsx")
    a = new.drop(columns="Subject_ID").to_numpy(dtype=float)
    b = old.drop(columns="Subject_ID").to_numpy(dtype=float)
    if not np.allclose(a, b, rtol=1e-12, atol=1e-12):
        sys.exit("Regenerated features differ from data/organized_brain_features.xlsx")
    print(f"\n=== Feature check: {a.shape[0]} subjects x {a.shape[1]} features match "
          f"data/organized_brain_features.xlsx (max abs diff {np.abs(a - b).max():.1e})")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true",
                        help="1 CV repeat, small grids, 5 permutations (minutes, not the reported results)")
    args = parser.parse_args()
    start = time.time()

    run("feature_engineer.py")
    check_features()
    run(os.path.join("src", "build_features.py"),
        "--features", os.path.join(ROOT, "organized_brain_features.csv"))
    run(os.path.join("src", "run_models.py"), *(["--quick"] if args.quick else []))

    # stats.py always reads results/ and results_perm10000/ (the 10000-permutation
    # run is shipped; see README). In --quick mode its text goes to results_quick/.
    stats_out = (os.path.join(ROOT, "results_quick", "stats_output.txt") if args.quick
                 else os.path.join(ROOT, "statistics", "output.txt"))
    run(os.path.join("statistics", "stats.py"), output_file=stats_out)

    run("plot_connectivity.py")
    run("plot_feature_selection.py")
    run("plot_model_performance.py")

    print(f"\nAll steps finished in {time.time() - start:.0f}s.")


if __name__ == "__main__":
    main()
