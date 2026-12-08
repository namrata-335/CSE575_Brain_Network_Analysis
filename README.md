# CSE 575 - Brain Network Analysis

## Project overview

We used structural brain connectivity data from 114 subjects to predict sex. We extracted graph features from 70x70 connectivity matrices and trained SVM and L1 logistic regression models using nested cross-validation.

Our project attempts to replicate Duarte-Carvajalino et al. (2012), NeuroImage 59(4):3784-3804.

## Setup

Use Python 3.12 (tested on Windows 11 with Python 3.12.10). Python 3.11 is not supported. MATLAB is not needed.

Run these commands from the repository folder.

**Windows (PowerShell):**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and try activating again.

**macOS/Linux (not tested):**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to run

```bash
python run_all.py --quick   # Quick check (~3 minutes)
python run_all.py           # Full run (~18 minutes)
```

Choose either command. Times are from a 4-core laptop.

- Quick run: saves model results in `results_quick/`. Statistics still use the included full results; plotting scripts also run.
- Full run: reproduces the main results and overwrites `results/`, `statistics/output.txt` and `statistics/*.png`.

## Code and outputs

`run_all.py` runs these scripts in order. They can also be run individually.

| Command | What it does / output |
|---|---|
| `python feature_engineer.py` | Extracts graph features; creates `organized_brain_features.csv`, `extracted_features_X.npy` and `subject_ids.npy` |
| `python src/build_features.py --features organized_brain_features.csv` | Adds edge betweenness and sex labels; creates `data/full_features.csv` |
| `python src/run_models.py` | Trains and evaluates the models; saves results in `results/` |
| `python statistics/stats.py` | Runs statistical tests and creates plots in `statistics/` |
| `python plot_connectivity.py` | Generates connectivity figures |
| `python plot_feature_selection.py` | Generates feature selection figures |
| `python plot_model_performance.py` | Generates model performance figures |

The main script checks the features against our original spreadsheet and saves the statistics text to `statistics/output.txt` (or `results_quick/stats_output.txt` in quick mode). Without `--features`, `build_features.py` uses the original spreadsheet.

## Expected results

Our main model (`all` / `svm_kbest`) achieved a mean balanced accuracy of **57.7%**.

The repository includes three permutation test runs:

| Permutations | p-value | Folder |
|---:|---:|---|
| 100 | 0.079 | `results/` |
| 1,000 | 0.042 | `results_perm1000/` |
| 10,000 | 0.036 | `results_perm10000/` |

The full run repeats the 100-permutation test. The report and `statistics/stats.py` use the included 10,000-permutation result. To repeat the longer tests (optional):

```bash
python src/run_models.py --n-perm 1000 --out results_perm1000
python src/run_models.py --n-perm 10000 --out results_perm10000
```

These runs take considerably longer.

**Small difference when rerunning:** Commit `3fcde26` fixed a feature selection setting that exceeded the available features. The `node_level` / `svm_kbest` score changes from 55.9% to 54.3%. Other scores, including the main result (57.7%), are unchanged. One printed p-value may differ in its last digit.

## Data

| File or folder | Contents |
|---|---|
| `data/normalized/` | 114 normalized 70x70 connectivity matrices, one `.mat` file per subject (variable `fibergraph`) |
| `data/Subject_Data.xlsx` | Subject IDs and sex labels; only rows with `match == True` are used |
| `data/organized_brain_features.xlsx` | Original feature table used to check the regenerated features |

The normalized matrices are included for course grading only. The original `smallgraphs` data are not included and are not required to run the Python code.

The MATLAB preprocessing scripts are included for reference. `symmetrize.m` makes the matrices symmetric (`A + A'`), and `normalize.m` normalizes row weights and scales the maximum weight to 1. To repeat preprocessing, obtain the course `smallgraphs` folder, set `inputDir` in each script, and run `symmetrize.m` followed by `normalize.m` using the `symmetrized` folder as input.

## Team contributions

| Team member | Contribution |
|---|---|
| Kael Williams | Data preparation (`symmetrize.m`, `normalize.m`, `data/Subject_Data.xlsx`) |
| Namrata Dhebar | Feature engineering (`feature_engineer.py`, `organized_brain_features`) |
| Ian Mello | Feature table, model training and evaluation, permutation testing (`src/`) |
| Fauzan Mohammed | Statistical analysis (`statistics/`) |
| Felix Wu | Plotting scripts (`plot_*.py`) and report figures |
