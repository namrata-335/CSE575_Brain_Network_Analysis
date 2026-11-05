"""
Model development & validation: sex classification from structural-connectivity
features (clustering, PageRank, communicability, edge betweenness).

Protocol (everything that learns from data happens INSIDE the training folds):
  - outer loop : repeated stratified K-fold  -> unbiased performance estimate
  - inner loop : stratified K-fold GridSearchCV -> hyperparameters (incl. number
                 of selected features)
  - pipeline   : StandardScaler -> [SelectKBest ANOVA-F] -> classifier
Models
  svm_kbest   linear SVM + ANOVA top-k feature selection   (primary)
  l1_logreg   L1-regularised logistic regression            (embedded selection)
  svm_nosel   linear SVM on all features, no selection      (baseline)
  dummy       majority class                                (chance reference)
Feature sets (ablation; the "no_ebc" set is the paper's original feature types)
  all, no_ebc, ebc_only, node_level (clustering + PageRank)

Usage (from the repo root):
    python src/run_models.py                      # full run
    python src/run_models.py --quick              # tiny run to check it works
    python src/run_models.py --n-perm 200         # more permutations

Outputs (results/):
    metrics.csv            mean/std of each metric per (feature_set, model)
    fold_scores.csv        one row per outer fold  (for paired tests / Fauzan)
    predictions.csv        out-of-fold probability/decision per subject, per model
    selected_features.csv  how often each feature was kept (primary models, all set)
    permutation.csv        permutation-test null scores + p-value (primary config)
"""
import argparse
import os
import time
import warnings

# must be set before joblib starts worker processes, so they stay quiet too
os.environ.setdefault("PYTHONWARNINGS", "ignore")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

PREFIX = {"cluster": "cluster_node_", "pagerank": "pagerank_node_",
          "comm": "comm_pair_", "ebc": "ebc_pair_"}
FEATURE_SETS = {
    "all": ["cluster", "pagerank", "comm", "ebc"],
    "no_ebc": ["cluster", "pagerank", "comm"],
    "ebc_only": ["ebc"],
    "node_level": ["cluster", "pagerank"],
}
PRIMARY = ("all", "svm_kbest")  # configuration used for the permutation test


def make_model(name, quick=False):
    """Return (estimator, param_grid). Grid keys are pipeline step names."""
    if name == "svm_kbest":
        est = Pipeline([("scale", StandardScaler()),
                        ("select", SelectKBest(f_classif)),
                        ("clf", SVC(kernel="linear"))])
        grid = {"select__k": [25, 100, 400], "clf__C": [0.01, 0.1, 1.0]}
        if quick:
            grid = {"select__k": [25, 100], "clf__C": [0.1]}
    elif name == "l1_logreg":
        est = Pipeline([("scale", StandardScaler()),
                        ("clf", LogisticRegression(penalty="l1", solver="liblinear",
                                                   max_iter=2000, random_state=0))])
        grid = {"clf__C": [0.05, 0.1, 0.5, 1.0]}
        if quick:
            grid = {"clf__C": [0.1]}
    elif name == "svm_nosel":
        est = Pipeline([("scale", StandardScaler()), ("clf", SVC(kernel="linear"))])
        grid = {"clf__C": [0.001, 0.01, 0.1, 1.0]}
        if quick:
            grid = {"clf__C": [0.01]}
    elif name == "dummy":
        est = DummyClassifier(strategy="prior")
        grid = None
    else:
        raise ValueError(name)
    return est, grid


def score_vector(est, X):
    """Continuous score for AUC (decision_function, else P(class 1))."""
    if hasattr(est, "decision_function"):
        return est.decision_function(X)
    return est.predict_proba(X)[:, 1]


def run_fold(X, y, tr, te, model_name, inner_splits, seed, quick):
    est, grid = make_model(model_name, quick)
    if grid is None:
        est.fit(X[tr], y[tr])
        best, params = est, {}
    else:
        gs = GridSearchCV(est, grid, scoring="balanced_accuracy",
                          cv=StratifiedKFold(inner_splits, shuffle=True, random_state=seed),
                          n_jobs=1, refit=True)
        gs.fit(X[tr], y[tr])
        best, params = gs.best_estimator_, gs.best_params_
    pred = best.predict(X[te])
    score = score_vector(best, X[te])
    try:
        auc = roc_auc_score(y[te], score)
    except ValueError:
        auc = np.nan
    # which features did this fold's final model actually use?
    support = None
    if isinstance(best, Pipeline):
        if "select" in best.named_steps:
            support = best.named_steps["select"].get_support()
        elif model_name == "l1_logreg":
            support = best.named_steps["clf"].coef_.ravel() != 0
    return dict(te=te, pred=pred, score=score, params=params, support=support,
                bal_acc=balanced_accuracy_score(y[te], pred),
                acc=accuracy_score(y[te], pred), auc=auc)


def nested_cv(X, y, model_name, n_outer, n_repeats, inner_splits, seed, quick, n_jobs):
    rskf = RepeatedStratifiedKFold(n_splits=n_outer, n_repeats=n_repeats, random_state=seed)
    splits = list(rskf.split(X, y))
    res = Parallel(n_jobs=n_jobs)(
        delayed(run_fold)(X, y, tr, te, model_name, inner_splits, seed + i, quick)
        for i, (tr, te) in enumerate(splits))
    for i, r in enumerate(res):
        r["repeat"], r["fold"] = divmod(i, n_outer)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/full_features.csv")
    ap.add_argument("--out", default=None,
                    help="output directory (default: results, or results_quick with --quick)")
    ap.add_argument("--outer", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--inner", type=int, default=3)
    ap.add_argument("--n-perm", type=int, default=100)
    ap.add_argument("--perm-repeats", type=int, default=0,
                    help="CV repeats inside the permutation test (default: same as --repeats)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--quick", action="store_true", help="tiny run to smoke-test")
    a = ap.parse_args()
    if a.quick:
        a.repeats, a.n_perm = 1, 5
    if a.out is None:  # keep smoke-test output away from the real results
        a.out = "results_quick" if a.quick else "results"
    os.makedirs(a.out, exist_ok=True)

    df = pd.read_csv(a.data)
    y = df["Sex"].astype(int).values
    ids = df["Subject_ID"].values
    feat_cols = [c for c in df.columns if c not in ("Subject_ID", "Sex")]
    print(f"{len(df)} subjects, {len(feat_cols)} features, class counts "
          f"{dict(zip(*np.unique(y, return_counts=True)))}")

    cols_of = {g: [c for c in feat_cols if c.startswith(p)] for g, p in PREFIX.items()}
    for g, c in cols_of.items():
        print(f"  {g}: {len(c)} features")

    metric_rows, fold_rows = [], []
    pred_store = {}   # model -> (n_subjects, sums)  for the 'all' feature set
    sel_store = {}
    t0 = time.time()
    for fs_name, groups in FEATURE_SETS.items():
        cols = [c for g in groups for c in cols_of[g]]
        X = df[cols].values.astype(float)
        for model in ["svm_kbest", "l1_logreg", "svm_nosel", "dummy"]:
            res = nested_cv(X, y, model, a.outer, a.repeats, a.inner, a.seed, a.quick, a.n_jobs)
            for r in res:
                fold_rows.append(dict(feature_set=fs_name, model=model, repeat=r["repeat"],
                                      fold=r["fold"], n_test=len(r["te"]), bal_acc=r["bal_acc"],
                                      acc=r["acc"], auc=r["auc"], best_params=str(r["params"])))
            bal = np.array([r["bal_acc"] for r in res])
            acc = np.array([r["acc"] for r in res])
            auc = np.array([r["auc"] for r in res])
            # repeat-level means -> std across repeats is the honest spread
            per_rep = pd.DataFrame(dict(rep=[r["repeat"] for r in res], bal=bal)).groupby("rep").bal.mean()
            metric_rows.append(dict(feature_set=fs_name, model=model, n_features=len(cols),
                                    bal_acc_mean=bal.mean(), bal_acc_sd_folds=bal.std(ddof=1),
                                    bal_acc_sd_repeats=per_rep.std(ddof=1) if len(per_rep) > 1 else np.nan,
                                    acc_mean=acc.mean(), auc_mean=np.nanmean(auc)))
            print(f"[{time.time()-t0:6.0f}s] {fs_name:10s} {model:10s} "
                  f"bal_acc={bal.mean():.3f}  auc={np.nanmean(auc):.3f}")
            if fs_name == "all" and model != "dummy":
                n = len(y)
                s, c = np.zeros(n), np.zeros(n)
                votes = np.zeros(n)
                for r in res:
                    s[r["te"]] += r["score"]; c[r["te"]] += 1; votes[r["te"]] += r["pred"]
                pred_store[model] = (s / np.maximum(c, 1), votes / np.maximum(c, 1))
                sup = np.array([r["support"] for r in res], dtype=float)
                sel_store[model] = sup.mean(axis=0)

    pd.DataFrame(metric_rows).to_csv(f"{a.out}/metrics.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(f"{a.out}/fold_scores.csv", index=False)

    pred = pd.DataFrame({"Subject_ID": ids, "Sex": y})
    for m, (score, vote) in pred_store.items():
        pred[f"{m}_score"] = score          # mean out-of-fold decision value
        pred[f"{m}_pred"] = (vote >= 0.5).astype(int)  # majority over repeats
    pred.to_csv(f"{a.out}/predictions.csv", index=False)

    sel = pd.DataFrame({"feature": feat_cols})
    for m, freq in sel_store.items():
        sel[f"{m}_selected_freq"] = freq
    sel["group"] = [next(g for g, p in PREFIX.items() if f.startswith(p)) for f in feat_cols]
    sel.sort_values(sel.columns[1], ascending=False).to_csv(f"{a.out}/selected_features.csv", index=False)

    # ---- permutation test for the primary configuration (single repeat) ----
    fs, model = PRIMARY
    cols = [c for g in FEATURE_SETS[fs] for c in cols_of[g]]
    X = df[cols].values.astype(float)
    # observed score and every permuted score use the SAME protocol (same number of
    # repeats, same splits), so the p-value compares like with like and matches
    # the headline number in metrics.csv.
    pr = a.perm_repeats or a.repeats
    obs = np.mean([r["bal_acc"] for r in nested_cv(X, y, model, a.outer, pr, a.inner, a.seed, a.quick, a.n_jobs)])
    rng = np.random.RandomState(a.seed)
    null = []
    for i in range(a.n_perm):
        yp = rng.permutation(y)   # labels shuffled; features untouched
        null.append(np.mean([r["bal_acc"] for r in
                             nested_cv(X, yp, model, a.outer, pr, a.inner, a.seed, a.quick, a.n_jobs)]))
        if (i + 1) % 10 == 0:
            print(f"[{time.time()-t0:6.0f}s] permutation {i+1}/{a.n_perm}")
    null = np.array(null)
    p = (1 + np.sum(null >= obs)) / (1 + len(null))
    pd.DataFrame({"null_bal_acc": null}).assign(observed=obs, p_value=p, config=f"{fs}/{model}") \
        .to_csv(f"{a.out}/permutation.csv", index=False)
    print(f"\nPermutation test ({fs}/{model}): observed bal_acc={obs:.3f}, "
          f"null mean={null.mean():.3f}, p={p:.4f}  (n_perm={len(null)})")
    print(f"Done in {time.time()-t0:.0f}s. Results in {a.out}/")


if __name__ == "__main__":
    main()
