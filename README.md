# CSE 575 Brain Network Analysis

## Overview

We predict sex from 70x70 structural brain connectivity matrices (114 subjects).
We use graph-theory features (clustering coefficient, PageRank, communicability,
edge betweenness) and SVM / L1 logistic regression with nested cross-validation.

This is a replication of Duarte-Carvajalino et al. (2012), NeuroImage 59(4):3784-3804.
The 114 normalized connectivity matrices in `data/normalized/` are included for
course grading only.

## Setup

You need Python 3.12 or newer, because the pinned numpy/scipy versions do not
install on 3.11. We tested with Python 3.12.10 on Windows 11. MATLAB is not
needed (see Data).

In Windows PowerShell, from the repository folder:

```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run_all.py
```

If activation is blocked ("running scripts is disabled"), run this once in the
same window, then activate again:

```
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

On macOS / Linux, use `python3.12 -m venv .venv` and `source .venv/bin/activate`,
then the same `pip` and `python` commands (not tested).

## Running

Times are from a 4-core laptop:

```
python run_all.py --quick    # about 3 minutes; smoke test, writes results_quick/
python run_all.py            # about 18 minutes; full run, writes results/
```

The full run overwrites the committed `results/`, `statistics/output.txt` and
`statistics/*.png`. The Results section explains what changes.

`run_all.py` runs these steps in order. You can also run each step on its own
from the repository folder.

| Step | Command | Output |
|---|---|---|
| 1. Compute topological features from the normalized matrices | `python feature_engineer.py` | `organized_brain_features.csv`, `extracted_features_X.npy`, `subject_ids.npy` |
| 2. Check step 1 against our spreadsheet | (inside `run_all.py`) | has to match `data/organized_brain_features.xlsx` |
| 3. Add edge betweenness and Sex labels | `python src/build_features.py --features organized_brain_features.csv` | `data/full_features.csv` |
| 4. Run the models (nested CV) and a 100-permutation test | `python src/run_models.py` (add `--quick` for a short run) | `results/` |
| 5. Run the statistics | `python statistics/stats.py` | text (saved to `statistics/output.txt` by `run_all.py`), `statistics/*.png` |
| 6. Make the figures | `python plot_connectivity.py`, `python plot_feature_selection.py`, `python plot_model_performance.py` | PNG files in the repository folder |

Without `--features`, `src/build_features.py` reads `data/organized_brain_features.xlsx`
instead. Both give the same feature table. They differ only by spreadsheet
rounding, about 1e-14.

## Results

Our headline model (all features, `svm_kbest`) has a mean balanced accuracy of **0.577**.

The default `src/run_models.py` runs a permutation test with 100 permutations
(`results/permutation.csv`, p = 0.079). The p-value in our final report, p = 0.036,
comes from the 10,000-permutation run in `results_perm10000/`. That is the file
`statistics/stats.py` reads. `results_perm1000/` holds a 1,000-permutation run
(p = 0.042).

`run_all.py` does not regenerate `results_perm1000/` or `results_perm10000/`.
They take much longer than the full run, because the permutation step is
10x / 100x larger. To regenerate them:

```
python src/run_models.py --n-perm 1000 --out results_perm1000
python src/run_models.py --n-perm 10000 --out results_perm10000
```

The committed `results/` were generated before commit `3fcde26`. That commit
drops `select__k` values larger than the number of features. If you re-run, you
get balanced accuracy 0.543 instead of 0.559 for `node_level` / `svm_kbest` only.
That feature set has 140 features, so k = 400 is no longer tried. All other
cells, including the headline `all` / `svm_kbest` = 0.577, and all statistics are
unchanged (one printed p-value in statistics/output.txt differs in its last digit).

## Data

- `data/normalized/`: 114 normalized connectivity matrices (`fibergraph`, 70x70,
  one `.mat` per subject). This is the input to the Python pipeline.
- `data/Subject_Data.xlsx`: subject IDs and Sex labels. We use the rows where
  `match == True`.
- `data/organized_brain_features.xlsx`: our feature table, used as a check.

The raw matrices (smallgraphs) are not included. They are not needed to run the
Python pipeline, since the normalized matrices are in data/normalized/. The two
MATLAB scripts show how the normalized files were made from the raw ones:

1. `symmetrize.m`: `A + A'` (the raw matrices are upper triangular)
2. `normalize.m`: divide each row by its total, then scale so the largest weight is 1

To rerun them, you need the raw `smallgraphs` folder from the course data. Edit
the `inputDir` on the first line of each script. `symmetrize.m` reads the raw
`smallgraphs` folder and writes a `symmetrized` subfolder. `normalize.m` reads
that `symmetrized` folder and writes a `normalized` subfolder.

## Who did what

| Team member | Part of the project |
|---|---|
| Kael Williams | Data preparation (`symmetrize.m`, `normalize.m`, `data/Subject_Data.xlsx`) |
| Namrata Dhebar | Feature engineering (`feature_engineer.py`, `organized_brain_features`) |
| Ian Mello | `src/` (feature table, nested-CV models, permutation test) |
| Fauzan Mohammed | `statistics/` |
| Felix Wu | `plot_*.py` and report figures |
