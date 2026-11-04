"""
One script: normalized .mat files -> edge betweenness features -> merged with
Namrata's features -> labelled with Sex -> data/full_features.csv

Usage (run from the repo root):
    python src/build_features.py

Optional overrides:
    python src/build_features.py --mat-dir data/normalized \
        --features data/organized_brain_features.xlsx \
        --labels data/Subject_Data.xlsx --out data/full_features.csv
"""
import argparse
import glob
import os
import re
import sys

import bct
import numpy as np
import pandas as pd
import scipy.io as sio

N = 70


def subject_id(text):
    m = re.search(r"M\d+", str(text))
    return m.group(0) if m else None


def load_matrix(path):
    mat = sio.loadmat(path)
    keys = [k for k in mat if not k.startswith("__")]
    if len(keys) != 1:
        raise ValueError(f"expected one variable, found {keys}")
    arr = mat[keys[0]]
    if hasattr(arr, "toarray"):
        arr = arr.toarray()
    return np.asarray(arr, dtype=float)


def ebc_vector(W):
    if W.shape != (N, N):
        raise ValueError(f"expected {N}x{N}, got {W.shape}")
    W = (W + W.T) / 2.0  # normalized matrices are directed; EBC needs undirected
    np.fill_diagonal(W, 0)
    L = bct.weight_conversion(W, "lengths")  # betweenness wants lengths, not weights
    EBC, _ = bct.edge_betweenness_wei(L)
    return EBC[np.triu_indices(N, k=1)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mat-dir", default="data/normalized")
    p.add_argument("--features", default="data/organized_brain_features.xlsx")
    p.add_argument("--labels", default="data/Subject_Data.xlsx")
    p.add_argument("--out", default="data/full_features.csv")
    a = p.parse_args()

    files = sorted(glob.glob(os.path.join(a.mat_dir, "**", "*.mat"), recursive=True))
    if not files:
        sys.exit(f"No .mat files under {a.mat_dir}")

    iu = np.triu_indices(N, k=1)
    names = [f"ebc_pair_{i+1}_{j+1}" for i, j in zip(*iu)]
    rows, ids, failed = [], [], []
    for f in files:
        sid = subject_id(os.path.basename(f))
        try:
            if sid is None:
                raise ValueError("no subject ID (M########) in filename")
            rows.append(ebc_vector(load_matrix(f)))
            ids.append(sid)
        except Exception as e:
            failed.append((os.path.basename(f), str(e)))
    ebc = pd.DataFrame(rows, columns=names)
    ebc.insert(0, "Subject_ID", ids)
    if ebc["Subject_ID"].duplicated().any():
        dups = ebc.loc[ebc["Subject_ID"].duplicated(), "Subject_ID"].tolist()
        sys.exit(f"Duplicate subjects among .mat files: {dups}")
    print(f"EBC computed for {len(ebc)} subjects ({len(failed)} failed)")
    for f, e in failed:
        print(f"  FAILED {f}: {e}")

    feats = pd.read_excel(a.features)
    feats["Subject_ID"] = feats["Subject_ID"].map(subject_id)
    full = feats.merge(ebc, on="Subject_ID", how="outer", indicator=True)
    for side, label in [("left_only", "in features file but no .mat file"),
                        ("right_only", "has .mat file but not in features file")]:
        miss = full.loc[full["_merge"] == side, "Subject_ID"].tolist()
        if miss:
            print(f"  WARNING {len(miss)} subject(s) {label}: {miss}")
    full = full[full["_merge"] == "both"].drop(columns="_merge")

    lab = pd.read_excel(a.labels)
    lab = lab[lab["match"] == True].copy()  # noqa: E712
    lab["Subject_ID"] = lab["metainfo"].map(subject_id)
    full = full.merge(lab[["Subject_ID", "Sex"]], on="Subject_ID", how="left")
    if full["Sex"].isna().any():
        print(f"  WARNING no label for: {full.loc[full['Sex'].isna(), 'Subject_ID'].tolist()}")
        full = full.dropna(subset=["Sex"])

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    full.to_csv(a.out, index=False)
    print(f"Wrote {a.out}: {len(full)} subjects x {full.shape[1] - 2} features "
          f"(+ Subject_ID, Sex). Sex counts: {full['Sex'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
