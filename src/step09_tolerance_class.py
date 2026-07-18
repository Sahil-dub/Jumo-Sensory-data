"""
step09_tolerance_class.py - tolerance-class prediction (secondary project goal).

Run:
  python src/step09_tolerance_class.py --feat-dir Outputs/by_type --out-dir Outputs/models
  python src/step09_tolerance_class.py --no-mlflow
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse, json, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from jumo_utils import num
from modeling import (NUMERIC_FEATURES, MISSING_INDICATORS, CATEGORICAL_FEATURES,
                      filter_to_available, build_preprocessor, build_pipeline)

warnings.filterwarnings("ignore")
SENSOR_TYPES = ["PCA", "PCS", "PCKL"]
BANDS = [(0.1, "F0.1"), (0.15, "F0.15"), (0.3, "F0.3")]


def to_class(dev):
    a = abs(dev)
    for lim, name in BANDS:
        if a <= lim:
            return name
    return "out_of_tol"


def run_type(T, feat_dir, out_dir, use_mlflow):
    f = pd.read_csv(os.path.join(feat_dir, f"{T}_features.csv"), dtype=str, keep_default_na=False)
    s = pd.read_csv(os.path.join(feat_dir, f"{T}_split_index.csv"), dtype=str, keep_default_na=False)
    f = f.merge(s.rename(columns={"fa": "fa_fa"})[["fa_fa", "split"]], on="fa_fa", how="left")
    f.loc[f["split"].isna() | (f["split"] == ""), "split"] = "train"
    f["sensor_type"] = T
    f["dev"] = num(f["final_pct_dev"])
    avail = set(f.columns)
    ncol = filter_to_available(NUMERIC_FEATURES, avail)
    mcol = filter_to_available(MISSING_INDICATORS, avail)
    ccol = filter_to_available([c for c in CATEGORICAL_FEATURES if c != "sensor_type"], avail)
    for c in ncol + mcol:
        f[c] = num(f[c])
    e = f[(f["train_eligible"].astype(str) == "True") & f["dev"].notna()].copy()
    e["tol_class"] = e["dev"].map(to_class)
    tr, te = e[e["split"] == "train"], e[e["split"] == "test"]
    if len(tr) < 50 or len(te) < 30:
        print(f"\n{T}: too few rows ({len(tr)}/{len(te)}) - skipping.")
        return None
    feat = ncol + mcol + ccol
    ytr, yte = tr["tol_class"].values, te["tol_class"].values

    maj = pd.Series(ytr).mode()[0]
    base_acc = float(np.mean(yte == maj))
    dist = pd.Series(yte).value_counts(normalize=True).round(4).to_dict()
    print(f"\n=== {T} : tolerance class ===")
    print(f"  test class distribution: {dist}")
    print(f"  MAJORITY baseline ('{maj}'): accuracy={base_acc*100:.1f}%")

    out = {"majority_class": maj, "majority_accuracy": round(base_acc, 4),
           "test_class_distribution": dist, "models": {}}
    models = {
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=12,
                                               min_samples_leaf=5, class_weight="balanced",
                                               random_state=42, n_jobs=-1),
    }
    for name, m in models.items():
        pipe = build_pipeline(build_preprocessor(ncol, mcol, ccol), m)
        pipe.fit(tr[feat], ytr)
        pred = pipe.predict(te[feat])
        acc = float(np.mean(pred == yte))
        # rare-class detection: binary "not F0.1"
        y_rare = (yte != "F0.1"); p_rare = (pred != "F0.1")
        n_rare = int(y_rare.sum())
        rec = float((y_rare & p_rare).sum() / n_rare) if n_rare else float("nan")
        prec = float((y_rare & p_rare).sum() / p_rare.sum()) if p_rare.sum() else float("nan")
        print(f"  {name:20s} accuracy={acc*100:.1f}% [{'>= baseline' if acc >= base_acc else 'BELOW baseline'}] "
              f"| rare(non-F0.1) n={n_rare}: recall={rec if rec==rec else float('nan'):.2f} precision={prec if prec==prec else float('nan'):.2f}")
        out["models"][name] = {"accuracy": round(acc, 4),
                               "rare_n": n_rare,
                               "rare_recall": round(rec, 3) if rec == rec else None,
                               "rare_precision": round(prec, 3) if prec == prec else None}
        if use_mlflow:
            import mlflow
            from mlops_utils import configure_mlflow, log_dvc_data_version
            configure_mlflow(f"JUMO_{T}_tolerance_class")
            with mlflow.start_run(run_name=f"{T}_{name}"):
                mlflow.log_param("model", name)
                mlflow.log_param("classes", "F0.1/F0.15/F0.3/out_of_tol")
                log_dvc_data_version("full_data.csv")
                mlflow.log_metric("accuracy", acc)
                mlflow.log_metric("majority_baseline", base_acc)
                if rec == rec:
                    mlflow.log_metric("rare_recall", rec)
                if prec == prec:
                    mlflow.log_metric("rare_precision", prec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", default="Outputs/by_type")
    ap.add_argument("--out-dir", default="Outputs/models")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    use_mlflow = not args.no_mlflow
    if use_mlflow:
        try:
            import mlflow  # noqa: F401
        except Exception:
            use_mlflow = False
    summary = {}
    for T in SENSOR_TYPES:
        if os.path.exists(os.path.join(args.feat_dir, f"{T}_features.csv")):
            r = run_type(T, args.feat_dir, args.out_dir, use_mlflow)
            if r:
                summary[T] = r
    with open(os.path.join(args.out_dir, "tolerance_class_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nwrote: {os.path.join(args.out_dir, 'tolerance_class_summary.json')}")


if __name__ == "__main__":
    main()