"""
step05c_nctr_model.py - Option A: predict NCTr directly from pre-laser features.

Run:
  python src/step05c_nctr_model.py --feat-dir Outputs/by_type --out-dir Outputs/models
  python src/step05c_nctr_model.py --no-mlflow
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse, json, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

from jumo_utils import num
from modeling import (NUMERIC_FEATURES, MISSING_INDICATORS, CATEGORICAL_FEATURES,
                      filter_to_available, build_preprocessor, build_pipeline)

warnings.filterwarnings("ignore", message="Skipping features without any observed values")
SENSOR_TYPES = ["PCA", "PCS", "PCKL"]
ALPHA_GRID = [0.1, 1, 10, 100, 1000]


def load_type(feat_dir, T):
    f = pd.read_csv(os.path.join(feat_dir, f"{T}_features.csv"), dtype=str, keep_default_na=False)
    s = pd.read_csv(os.path.join(feat_dir, f"{T}_split_index.csv"), dtype=str, keep_default_na=False)
    f = f.merge(s.rename(columns={"fa": "fa_fa"})[["fa_fa", "split"]], on="fa_fa", how="left")
    f.loc[f["split"].isna() | (f["split"] == ""), "split"] = "train"
    f["sensor_type"] = T
    f["_y"] = num(f["target_nctr"])                      # TARGET = NCTr
    avail = set(f.columns)
    # pre-laser features, EXCLUDING target_nctr (it is the target now)
    ncol = [c for c in filter_to_available(NUMERIC_FEATURES, avail) if c != "target_nctr"]
    mcol = filter_to_available(MISSING_INDICATORS, avail)
    ccol = filter_to_available([c for c in CATEGORICAL_FEATURES if c != "sensor_type"], avail)
    for c in ncol + mcol:
        f[c] = num(f[c])
    e = f[(f["train_eligible"].astype(str) == "True") & f["_y"].notna()].copy()
    return e[e["split"] == "train"], e[e["split"] == "test"], ncol, mcol, ccol


def metrics(y, p, baseline_mae):
    err = y - p
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2)); ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    skill = (1 - mae / baseline_mae) * 100 if baseline_mae > 0 else float("nan")
    return {"mae": mae, "rmse": rmse, "r2": r2, "skill_vs_naive_pct": skill}


def pick_alpha(tr, feat, ncol, mcol, ccol):
    """Choose Ridge alpha by GroupKFold CV on TRAIN ONLY (grouped by FA)."""
    groups = tr["fa_fa"].values
    n_groups = len(np.unique(groups))
    if n_groups < 3:
        return 10.0                                       # too few groups to CV; safe default
    gkf = GroupKFold(n_splits=min(5, n_groups))
    X, y = tr[feat], tr["_y"].values
    best_a, best_mae = 10.0, np.inf
    for a in ALPHA_GRID:
        maes = []
        for tri, vai in gkf.split(X, y, groups):
            pipe = build_pipeline(build_preprocessor(ncol, mcol, ccol), Ridge(alpha=a))
            pipe.fit(X.iloc[tri], y[tri])
            maes.append(np.mean(np.abs(y[vai] - pipe.predict(X.iloc[vai]))))
        m = float(np.mean(maes))
        if m < best_mae:
            best_mae, best_a = m, a
    return best_a


def per_config(te, ytr_mean):
    rows = []
    for g, sub in te.groupby("sensor_group"):
        mm = float(np.mean(np.abs(sub["_y"] - sub["_pred"])))
        nm = float(np.mean(np.abs(sub["_y"] - ytr_mean)))
        rows.append({"sensor_group": g, "n_substrates": int(len(sub)),
                     "n_orders": int(sub["fa_fa"].nunique()),
                     "model_mae": round(mm, 5), "naive_mae": round(nm, 5),
                     "model_better": bool(mm < nm)})
    return sorted(rows, key=lambda r: -r["n_substrates"])


def run_type(T, feat_dir, out_dir, use_mlflow):
    tr, te, ncol, mcol, ccol = load_type(feat_dir, T)
    if len(tr) == 0 or len(te) == 0:
        print(f"\n{T}: insufficient train/test ({len(tr)}/{len(te)}) - skipping.")
        return None
    feat = ncol + mcol + ccol
    ytr, yte = tr["_y"].values, te["_y"].values
    base_mae = float(np.mean(np.abs(yte - ytr.mean())))

    alpha = pick_alpha(tr, feat, ncol, mcol, ccol)
    ridge = build_pipeline(build_preprocessor(ncol, mcol, ccol), Ridge(alpha=alpha))
    ridge.fit(tr[feat], ytr)
    te = te.copy(); te["_pred"] = ridge.predict(te[feat])
    m_ridge = metrics(yte, te["_pred"].values, base_mae)
    m_ridge_train = metrics(ytr, ridge.predict(tr[feat]), base_mae)

    rf = build_pipeline(build_preprocessor(ncol, mcol, ccol),
                        RandomForestRegressor(n_estimators=200, max_depth=12,
                                              min_samples_leaf=5, random_state=42, n_jobs=-1))
    rf.fit(tr[feat], ytr)
    m_rf = metrics(yte, rf.predict(te[feat]), base_mae)
    m_rf_train = metrics(ytr, rf.predict(tr[feat]), base_mae)

    print(f"\n========== {T} : Option A (predict NCTr) ==========")
    print(f"  NCTr test: mean={yte.mean():+.4f} std={yte.std():.4f} n={len(yte)} FAs={te['fa_fa'].nunique()}")
    print(f"  naive train-mean baseline MAE: {base_mae:.5f}")
    print(f"  Ridge (alpha={alpha} via GroupKFold-CV): test MAE={m_ridge['mae']:.5f} "
          f"RMSE={m_ridge['rmse']:.5f} R2={m_ridge['r2']:.3f}  skill={m_ridge['skill_vs_naive_pct']:+.0f}% "
          f"(train MAE={m_ridge_train['mae']:.5f})")
    print(f"  RandomForest (comparison): test MAE={m_rf['mae']:.5f}  skill={m_rf['skill_vs_naive_pct']:+.0f}% "
          f"(train MAE={m_rf_train['mae']:.5f}) -> {'OVERFITS' if m_rf_train['mae'] < 0.4*m_rf['mae'] else 'ok'}")

    pc = per_config(te, ytr.mean())
    # save artifacts
    pd.DataFrame([
        {"model": "Ridge", "split": "test", "alpha": alpha, **m_ridge},
        {"model": "Ridge", "split": "train", "alpha": alpha, **m_ridge_train},
        {"model": "RandomForest", "split": "test", "alpha": "", **m_rf},
        {"model": "RandomForest", "split": "train", "alpha": "", **m_rf_train},
    ]).to_csv(os.path.join(out_dir, f"{T}_optionA_metrics.csv"), index=False)
    pd.DataFrame(pc).to_csv(os.path.join(out_dir, f"{T}_optionA_per_config.csv"), index=False)
    te[["fa_fa", "sensor_group", "_y", "_pred"]].rename(
        columns={"_y": "nctr_actual", "_pred": "nctr_predicted"}
    ).to_csv(os.path.join(out_dir, f"{T}_optionA_predictions.csv"), index=False)

    if use_mlflow:
        import mlflow
        from mlops_utils import configure_mlflow, log_dvc_data_version
        configure_mlflow(f"JUMO_{T}_optionA_nctr")
        with mlflow.start_run(run_name=f"{T}_Ridge_nctr"):
            mlflow.log_param("target", "target_nctr")
            mlflow.log_param("model", "Ridge")
            mlflow.log_param("alpha", alpha)
            mlflow.log_param("alpha_selection", "GroupKFold-CV on train")
            mlflow.log_param("n_features", len(feat))
            log_dvc_data_version("full_data.csv")
            mlflow.log_metric("test_mae", m_ridge["mae"])
            mlflow.log_metric("test_rmse", m_ridge["rmse"])
            mlflow.log_metric("test_r2", m_ridge["r2"])
            mlflow.log_metric("naive_baseline_mae", base_mae)
            mlflow.log_metric("skill_vs_naive_pct", m_ridge["skill_vs_naive_pct"])
            mlflow.log_metric("train_mae", m_ridge_train["mae"])
            mlflow.log_artifact(os.path.join(out_dir, f"{T}_optionA_metrics.csv"))
            mlflow.log_artifact(os.path.join(out_dir, f"{T}_optionA_per_config.csv"))

    return {"alpha": alpha, "n_features": len(feat), "naive_baseline_mae": round(base_mae, 5),
            "ridge_test": {k: round(v, 5) for k, v in m_ridge.items()},
            "ridge_train_mae": round(m_ridge_train["mae"], 5),
            "rf_test": {k: round(v, 5) for k, v in m_rf.items()},
            "per_config": pc}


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
            print("(mlflow not importable - running offline)")
            use_mlflow = False

    summary = {}
    for T in SENSOR_TYPES:
        if not os.path.exists(os.path.join(args.feat_dir, f"{T}_features.csv")):
            print(f"\n{T}: feature file not found, skipping.")
            continue
        r = run_type(T, args.feat_dir, args.out_dir, use_mlflow)
        if r:
            summary[T] = r

    with open(os.path.join(args.out_dir, "optionA_nctr_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nwrote: {os.path.join(args.out_dir, 'optionA_nctr_summary.json')}")
    if not use_mlflow:
        print("(MLflow disabled.)")


if __name__ == "__main__":
    main()
