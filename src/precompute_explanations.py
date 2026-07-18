"""
precompute_explanations.py - per-order "why this NC" explanations for the demo.

Run:
  python src/precompute_explanations.py --feat-dir Outputs/by_type --out-dir Outputs/models
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from step05c_nctr_model import load_type
from modeling import build_preprocessor, build_pipeline

ALPHA = {"PCA": 10.0, "PCS": 100.0}
TOP_K = 4


def humanize(name):
    for p in ["num__", "cat__", "mi__"]:
        name = name.replace(p, "")
    name = name.replace("__missing", " (missing)").replace("_", " ")
    return name.strip()


def run_type(T, feat_dir, out_dir):
    tr, te, n, m, c = load_type(feat_dir, T)
    feat = n + m + c
    ytr = tr["_y"].values
    pipe = build_pipeline(build_preprocessor(n, m, c), Ridge(alpha=ALPHA[T]))
    pipe.fit(tr[feat], ytr)
    pre, ridge = pipe.named_steps["preprocess"], pipe.named_steps["model"]
    names = np.array([humanize(x) for x in pre.get_feature_names_out()])
    coef = ridge.coef_

    Z = pre.transform(te[feat])
    contrib = Z * coef  # exact per-feature contributions

    rows = []
    fa = te["fa_fa"].values
    grp = te["sensor_group"].values
    seen = set()
    for i in range(len(te)):
        key = fa[i]
        if key in seen:   # one explanation per order (first substrate is representative)
            continue
        seen.add(key)
        row = contrib[i]
        order = np.argsort(-np.abs(row))[:TOP_K]
        for rank, j in enumerate(order, 1):
            rows.append({"fa_fa": key, "sensor_group": grp[i], "rank": rank,
                         "factor": names[j], "contribution": round(float(row[j]), 5),
                         "direction": "raises NC" if row[j] > 0 else "lowers NC"})
    out = pd.DataFrame(rows)
    path = os.path.join(out_dir, f"{T}_explanations.csv")
    out.to_csv(path, index=False)
    print(f"  {T}: wrote {len(seen)} order explanations -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", default="Outputs/by_type")
    ap.add_argument("--out-dir", default="Outputs/models")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for T in ["PCA", "PCS"]:
        if os.path.exists(os.path.join(args.feat_dir, f"{T}_features.csv")):
            run_type(T, args.feat_dir, args.out_dir)


if __name__ == "__main__":
    main()