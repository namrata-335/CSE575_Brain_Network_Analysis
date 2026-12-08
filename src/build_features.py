import argparse
import re
from pathlib import Path

import bct
import numpy as np
import pandas as pd
from scipy.io import loadmat


NUM_NODES = 70
ROOT = Path(__file__).resolve().parent.parent

def get_subject_id(value):
    match = re.search(r"M\d+", str(value))
    return match.group(0) if match else None


def read_matrix(path):
    data = loadmat(path)
    variables = [key for key in data if not key.startswith("__")]

    if len(variables) != 1:
        raise ValueError(f"Expected one matrix in {path.name}, found {variables}")

    matrix = data[variables[0]]
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()

    return np.asarray(matrix, dtype=float)


def edge_betweenness_features(matrix):
    if matrix.shape != (NUM_NODES, NUM_NODES):
        raise ValueError(f"Expected a {NUM_NODES}x{NUM_NODES} matrix, got {matrix.shape}")

    # connections as undirected
    weights = (matrix + matrix.T) / 2
    np.fill_diagonal(weights, 0)

    # shortest-path using distances, not connection strengths.
    lengths = bct.weight_conversion(weights, "lengths")
    betweenness, _ = bct.edge_betweenness_wei(lengths)

    upper_triangle = np.triu_indices(NUM_NODES, k=1)
    return betweenness[upper_triangle]


def build_edge_table(mat_dir):
    files = sorted(mat_dir.rglob("*.mat"))
    if not files:
        raise FileNotFoundError(f"No .mat files found in {mat_dir}")

    upper_triangle = np.triu_indices(NUM_NODES, k=1)
    feature_names = [
        f"ebc_pair_{i + 1}_{j + 1}"
        for i, j in zip(*upper_triangle)
    ]

    ids = []
    values = []
    failures = []

    for path in files:
        try:
            subject = get_subject_id(path.name)
            if subject is None:
                raise ValueError("No subject ID in filename")

            matrix = read_matrix(path)
            values.append(edge_betweenness_features(matrix))
            ids.append(subject)
        except Exception as error:
            failures.append((path.name, str(error)))

    print(f"Calculated edge betweenness for {len(ids)} subjects")
    for filename, message in failures:
        print(f"  Failed {filename}: {message}")

    if not ids:
        raise ValueError("None of the input matrices could be processed")

    edges = pd.DataFrame(values, columns=feature_names)
    edges.insert(0, "Subject_ID", ids)

    duplicates = edges.loc[edges["Subject_ID"].duplicated(), "Subject_ID"]
    if not duplicates.empty:
        raise ValueError(f"Duplicate .mat subject IDs: {duplicates.tolist()}")

    return edges


def load_existing_features(path):
    features = pd.read_csv(path) if str(path).endswith(".csv") else pd.read_excel(path)
    features["Subject_ID"] = features["Subject_ID"].map(get_subject_id)

    if features["Subject_ID"].isna().any():
        raise ValueError("Some subjects in the features spreadsheet have no valid ID")
    if features["Subject_ID"].duplicated().any():
        raise ValueError("Duplicate subject IDs in the features spreadsheet")

    return features


def load_labels(path):
    labels = pd.read_excel(path)
    labels = labels.loc[labels["match"] == True, ["metainfo", "Sex"]].copy()
    labels["Subject_ID"] = labels["metainfo"].map(get_subject_id)
    labels = labels.dropna(subset=["Subject_ID"])

    if labels["Subject_ID"].duplicated().any():
        raise ValueError("Duplicate subject IDs in the matched label rows")

    return labels[["Subject_ID", "Sex"]]


def combine_features(features, edges, labels):
    combined = features.merge(edges, on="Subject_ID", how="outer", indicator=True)

    missing_matrix = combined.loc[combined["_merge"] == "left_only", "Subject_ID"]
    missing_features = combined.loc[combined["_merge"] == "right_only", "Subject_ID"]

    if not missing_matrix.empty:
        print(f"No matrix for {len(missing_matrix)} subjects: {missing_matrix.tolist()}")
    if not missing_features.empty:
        print(f"No original features for {len(missing_features)} subjects: {missing_features.tolist()}")


    combined = combined.loc[combined["_merge"] == "both"].drop(columns="_merge")
    combined = combined.merge(labels, on="Subject_ID", how="left", validate="one_to_one")

    missing_labels = combined.loc[combined["Sex"].isna(), "Subject_ID"]
    if not missing_labels.empty:
        print(f"No sex label for: {missing_labels.tolist()}")
        combined = combined.dropna(subset=["Sex"])

    return combined


def main():
    parser = argparse.ArgumentParser(description="Create the full labeled feature table")
    parser.add_argument("--mat-dir", default=str(ROOT / "data" / "normalized"))
    parser.add_argument("--features", default=str(ROOT / "data" / "organized_brain_features.xlsx"))
    parser.add_argument("--labels", default=str(ROOT / "data" / "Subject_Data.xlsx"))
    parser.add_argument("--out", default=str(ROOT / "data" / "full_features.csv"))
    args = parser.parse_args()

    edges = build_edge_table(Path(args.mat_dir))
    features = load_existing_features(args.features)
    labels = load_labels(args.labels)
    combined = combine_features(features, edges, labels)

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output, index=False)

    feature_count = len(combined.columns) - 2  
    print(f"Saved {output}: {len(combined)} subjects, {feature_count} features")
    print(f"Sex counts: {combined['Sex'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
