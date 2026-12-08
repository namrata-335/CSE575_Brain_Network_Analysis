import argparse
import time
from pathlib import Path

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


ROOT = Path(__file__).resolve().parent.parent

FEATURE_PREFIXES = {
    "cluster": "cluster_node_",
    "pagerank": "pagerank_node_",
    "comm": "comm_pair_",
    "ebc": "ebc_pair_",
}

FEATURE_SETS = {
    "all": ["cluster", "pagerank", "comm", "ebc"],
    "no_ebc": ["cluster", "pagerank", "comm"],
    "ebc_only": ["ebc"],
    "node_level": ["cluster", "pagerank"],
}

MODEL_NAMES = ["svm_kbest", "l1_logreg", "svm_nosel", "dummy"]
PRIMARY_FEATURE_SET = "all"
PRIMARY_MODEL = "svm_kbest"


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluatee brain connectivity classifiers")
    parser.add_argument("--data", default=str(ROOT / "data" / "full_features.csv"))
    parser.add_argument("--out", default=None)
    parser.add_argument("--outer", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--inner", type=int, default=3)
    parser.add_argument("--n-perm", type=int, default=100)
    parser.add_argument("--perm-repeats", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.quick:
        args.repeats = 1
        args.n_perm = 5

    if args.out is None:
        args.out = str(ROOT / ("results_quick" if args.quick else "results"))
    if args.outer < 2 or args.inner < 2 or args.repeats < 1 or args.n_perm < 1:
        parser.error("--outer and --inner must be >= 2; repeats and permutations >= 1")

    return args


def load_data(path):
    df = pd.read_csv(path)
    if df["Subject_ID"].duplicated().any():
        raise ValueError("Duplicate subject IDs found in the feature table")

    labels = df["Sex"].astype(int).to_numpy()
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Sex labels must be encoded as 0 and 1")

    feature_columns = [c for c in df.columns if c not in ("Subject_ID", "Sex")]
    columns_by_group = {}
    for group, prefix in FEATURE_PREFIXES.items():
        columns_by_group[group] = [
            col for col in feature_columns if col.startswith(prefix)
        ]
        print(f"  {group}: {len(columns_by_group[group])} features")

    if any(not cols for cols in columns_by_group.values()):
        raise ValueError("One or more expected feature groups are missing")

    print(f"Loaded {len(df)} subjects and {len(feature_columns)} feature columns")
    print(f"Class counts: {pd.Series(labels).value_counts().sort_index().to_dict()}")
    return df, labels, columns_by_group


def get_feature_columns(feature_set, columns_by_group):
    columns = []
    for group in FEATURE_SETS[feature_set]:
        columns.extend(columns_by_group[group])
    return columns


def make_model(name, num_features, quick=False):
    if name == "svm_kbest":
        model = Pipeline([
            ("scale", StandardScaler()),
            ("select", SelectKBest(score_func=f_classif)),
            ("clf", SVC(kernel="linear")),
        ])

        k_options = [25, 100] if quick else [25, 100, 400]
        # A small feature set cannot select more columns than it contains.
        k_options = [k for k in k_options if k <= num_features]
        if not k_options:
            k_options = [num_features]

        grid = {
            "select__k": k_options,
            "clf__C": [0.1] if quick else [0.01, 0.1, 1.0],
        }
    elif name == "l1_logreg":
        model = Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(
                penalty="l1", solver="liblinear", max_iter=2000, random_state=0
            )),
        ])
        grid = {"clf__C": [0.1] if quick else [0.05, 0.1, 0.5, 1.0]}
    elif name == "svm_nosel":
        model = Pipeline([
            ("scale", StandardScaler()),
            ("clf", SVC(kernel="linear")),
        ])
        grid = {"clf__C": [0.01] if quick else [0.001, 0.01, 0.1, 1.0]}
    elif name == "dummy":
        model = DummyClassifier(strategy="prior")
        grid = None
    else:
        raise ValueError(f"Unknown model: {name}")

    return model, grid


def continuous_scores(model, X):
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def evaluate_fold(X, y, train_index, test_index, model_name, inner, seed, quick):
    model, grid = make_model(model_name, X.shape[1], quick)

    if grid is None:
        model.fit(X[train_index], y[train_index])
        best_model = model
        best_params = {}
    else:
        inner_cv = StratifiedKFold(n_splits=inner, shuffle=True, random_state=seed)
        search = GridSearchCV(
            model, grid, scoring="balanced_accuracy", cv=inner_cv, n_jobs=1
        )
        search.fit(X[train_index], y[train_index])
        best_model = search.best_estimator_
        best_params = search.best_params_

    predictions = best_model.predict(X[test_index])
    scores = continuous_scores(best_model, X[test_index])

    try:
        auc = roc_auc_score(y[test_index], scores)
    except ValueError:
        auc = np.nan

    selected = None
    if model_name == "svm_kbest":
        selected = best_model.named_steps["select"].get_support()
    elif model_name == "l1_logreg":
        selected = best_model.named_steps["clf"].coef_.ravel() != 0
    elif model_name == "svm_nosel":
        # No feature selection: the model receives every feature.
        selected = np.ones(X.shape[1], dtype=bool)

    return {
        "test_index": test_index,
        "predictions": predictions,
        "scores": scores,
        "best_params": best_params,
        "selected": selected,
        "balanced_accuracy": balanced_accuracy_score(y[test_index], predictions),
        "accuracy": accuracy_score(y[test_index], predictions),
        "auc": auc,
    }


def nested_cv(X, y, model_name, args, repeats=None):
    repeat_count = args.repeats if repeats is None else repeats
    outer_cv = RepeatedStratifiedKFold(
        n_splits=args.outer, n_repeats=repeat_count, random_state=args.seed
    )
    splits = list(outer_cv.split(X, y))

    results = Parallel(n_jobs=args.n_jobs)(
        delayed(evaluate_fold)(
            X, y, train, test, model_name, args.inner, args.seed + i, args.quick
        )
        for i, (train, test) in enumerate(splits)
    )

    for i, result in enumerate(results):
        result["repeat"], result["fold"] = divmod(i, args.outer)
    return results


def summarize_model(results, feature_set, model_name, num_features):
    balanced = np.array([r["balanced_accuracy"] for r in results])
    accuracy = np.array([r["accuracy"] for r in results])
    auc = np.array([r["auc"] for r in results])

    repeat_means = pd.DataFrame({
        "repeat": [r["repeat"] for r in results],
        "balanced_accuracy": balanced,
    }).groupby("repeat")["balanced_accuracy"].mean()

    metric = {
        "feature_set": feature_set,
        "model": model_name,
        "n_features": num_features,
        "bal_acc_mean": balanced.mean(),
        "bal_acc_sd_folds": balanced.std(ddof=1),
        "bal_acc_sd_repeats": repeat_means.std(ddof=1) if len(repeat_means) > 1 else np.nan,
        "acc_mean": accuracy.mean(),
        "auc_mean": np.nanmean(auc),
    }

    folds = []
    for result in results:
        folds.append({
            "feature_set": feature_set,
            "model": model_name,
            "repeat": result["repeat"],
            "fold": result["fold"],
            "n_test": len(result["test_index"]),
            "bal_acc": result["balanced_accuracy"],
            "acc": result["accuracy"],
            "auc": result["auc"],
            "best_params": str(result["best_params"]),
        })

    return metric, folds


def out_of_fold_predictions(results, num_subjects):
    score_sum = np.zeros(num_subjects)
    vote_sum = np.zeros(num_subjects)
    counts = np.zeros(num_subjects)

    for result in results:
        test = result["test_index"]
        score_sum[test] += result["scores"]
        vote_sum[test] += result["predictions"]
        counts[test] += 1

    mean_scores = score_sum / counts
    majority_votes = (vote_sum / counts >= 0.5).astype(int)
    return mean_scores, majority_votes


def save_predictions(path, ids, y, predictions):
    table = pd.DataFrame({"Subject_ID": ids, "Sex": y})
    for model_name, (scores, votes) in predictions.items():
        table[f"{model_name}_score"] = scores
        table[f"{model_name}_pred"] = votes
    table.to_csv(path, index=False)


def save_selected_features(path, feature_names, selected_frequencies):
    table = pd.DataFrame({"feature": feature_names})
    for model_name, frequencies in selected_frequencies.items():
        table[f"{model_name}_selected_freq"] = frequencies

    table["group"] = [
        next(group for group, prefix in FEATURE_PREFIXES.items() if name.startswith(prefix))
        for name in feature_names
    ]
    table = table.sort_values("svm_kbest_selected_freq", ascending=False)
    table.to_csv(path, index=False)


def permutation_test(X, y, args, start_time, observed=None):
    repeats = args.perm_repeats or args.repeats
    if observed is None:
        results = nested_cv(X, y, PRIMARY_MODEL, args, repeats=repeats)
        observed = np.mean([r["balanced_accuracy"] for r in results])

    rng = np.random.RandomState(args.seed)
    null_scores = []

    for i in range(args.n_perm):
        shuffled_labels = rng.permutation(y)
        results = nested_cv(X, shuffled_labels, PRIMARY_MODEL, args, repeats=repeats)
        fold_scores = [r["balanced_accuracy"] for r in results]
        null_scores.append(np.mean(fold_scores))

        if (i + 1) % 10 == 0:
            elapsed = time.time() - start_time
            print(f"[{elapsed:.0f}s] permutation {i + 1}/{args.n_perm}")

    null_scores = np.array(null_scores)
    count_as_good = np.sum(null_scores >= observed)
    p_value = (count_as_good + 1) / (len(null_scores) + 1)
    return observed, null_scores, p_value


def main():
    args = parse_args()
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    df, labels, columns_by_group = load_data(args.data)
    subject_ids = df["Subject_ID"].to_numpy()
    start_time = time.time()

    all_metrics = []
    all_fold_scores = []
    saved_predictions = {}
    selection_frequencies = {}
    observed_primary_score = None

    for feature_set in FEATURE_SETS:
        columns = get_feature_columns(feature_set, columns_by_group)
        X = df[columns].to_numpy(dtype=float)
        if not np.isfinite(X).all():
            raise ValueError(f"Missing or infinite values found in {feature_set}")

        for model_name in MODEL_NAMES:
            results = nested_cv(X, labels, model_name, args)
            metric, fold_scores = summarize_model(results, feature_set, model_name, len(columns))
            all_metrics.append(metric)
            all_fold_scores.extend(fold_scores)

            print(f"{feature_set:10s} {model_name:10s} "
                  f"balanced accuracy={metric['bal_acc_mean']:.3f}, "
                  f"AUC={metric['auc_mean']:.3f}")

            if feature_set == PRIMARY_FEATURE_SET and model_name == PRIMARY_MODEL:
                observed_primary_score = metric["bal_acc_mean"]

            if feature_set == "all" and model_name != "dummy":
                saved_predictions[model_name] = out_of_fold_predictions(results, len(df))
                selections = np.array([r["selected"] for r in results], dtype=float)
                selection_frequencies[model_name] = selections.mean(axis=0)

    pd.DataFrame(all_metrics).to_csv(output_dir / "metrics.csv", index=False)
    pd.DataFrame(all_fold_scores).to_csv(output_dir / "fold_scores.csv", index=False)
    save_predictions(output_dir / "predictions.csv", subject_ids, labels, saved_predictions)

    
    all_columns = get_feature_columns("all", columns_by_group)
    save_selected_features(output_dir / "selected_features.csv", all_columns, selection_frequencies)

    X_primary = df[all_columns].to_numpy(dtype=float)
    observed = observed_primary_score if (args.perm_repeats or args.repeats) == args.repeats else None
    observed, null_scores, p_value = permutation_test(
        X_primary, labels, args, start_time, observed=observed
    )
    pd.DataFrame({
        "null_bal_acc": null_scores,
        "observed": observed,
        "p_value": p_value,
        "config": f"{PRIMARY_FEATURE_SET}/{PRIMARY_MODEL}",
    }).to_csv(output_dir / "permutation.csv", index=False)

    print(f"Permutation test: observed={observed:.3f}, "
          f"null mean={null_scores.mean():.3f}, p={p_value:.4f}")
    print(f"Finished in {time.time() - start_time:.0f}s. Results saved to {output_dir}/")


if __name__ == "__main__":
    main()
