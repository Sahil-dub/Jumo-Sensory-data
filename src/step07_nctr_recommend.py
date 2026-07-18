"""
Step 07 - NCTr recommendation by inverting the per-type forward model.

Run:
  python step07_nctr_recommend.py --feat-dir Outputs/by_type --out-dir Outputs/models
  python step07_nctr_recommend.py --model RandomForest
  python step07_nctr_recommend.py --no-mlflow            # fast local iteration
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import json
import warnings
import numpy as np
import pandas as pd

from jumo_utils import clean, num
from modeling import (
    NUMERIC_FEATURES, MISSING_INDICATORS, CATEGORICAL_FEATURES,
    TARGET, filter_to_available, build_preprocessor, build_pipeline,
    get_baseline_models,
)

# zyklen is FHR-only and structurally empty inside Senvac configs; the median
# imputer harmlessly skips it. Silence that specific, expected warning.
warnings.filterwarnings("ignore", message="Skipping features without any observed values")

SENSOR_TYPES = ["PCA", "PCS", "PCKL"]
NCTR_COL = "target_nctr"          # the trim correction; an INPUT to the forward model
F01_TOL = 0.1                     # |final_pct_dev| <= 0.1%  defines the F0.1 band


def load_single_type(feat_dir, sensor_type):
    feat_path = os.path.join(feat_dir, f"{sensor_type}_features.csv")
    split_path = os.path.join(feat_dir, f"{sensor_type}_split_index.csv")
    f = pd.read_csv(feat_path, dtype=str, keep_default_na=False)
    s = pd.read_csv(split_path, dtype=str, keep_default_na=False)
    f = f.merge(s.rename(columns={"fa": "fa_fa"})[["fa_fa", "split"]], on="fa_fa", how="left")
    f.loc[f["split"].isna() | (f["split"] == ""), "split"] = "train"
    return f


def prepare(df):
    """Eligible rows, typed columns, and the column lists for the per-type model.
    Mirrors step05_per_type_model.py exactly: keep sensor_group, drop sensor_type."""
    df = df.copy()
    df["_target"] = num(df[TARGET])
    df["_nctr_operator"] = num(df[NCTR_COL])
    avail = set(df.columns)
    num_cols = filter_to_available(NUMERIC_FEATURES, avail)
    mi_cols = filter_to_available(MISSING_INDICATORS, avail)
    cat_cols = filter_to_available([c for c in CATEGORICAL_FEATURES if c != "sensor_type"], avail)
    for c in num_cols + mi_cols:
        df[c] = num(df[c])
    elig = df[(df["train_eligible"].astype(str) == "True") &
              df["_target"].notna() & df["_nctr_operator"].notna()].copy()
    return elig, num_cols, mi_cols, cat_cols


def recommend_over_grid(pipeline, X, grid):
    """Sweep NCTr across `grid` for every row of X; return prediction matrix
    [n_rows x n_grid]. X must contain the NCTR_COL column (it is overwritten)."""
    Xs = X.copy()
    preds = np.empty((len(Xs), len(grid)), dtype=float)
    for j, v in enumerate(grid):
        Xs[NCTR_COL] = v
        preds[:, j] = pipeline.predict(Xs)
    return preds


def summarize_rows(preds, grid, nctr_operator):
    """From the sweep, derive per-row recommendation + F0.1 NCTr window."""
    abs_pred = np.abs(preds)
    best = abs_pred.argmin(axis=1)
    nctr_star = grid[best]
    pred_at_star = preds[np.arange(len(preds)), best]

    within = abs_pred <= F01_TOL
    step = grid[1] - grid[0]
    lo = np.full(len(preds), np.nan)
    hi = np.full(len(preds), np.nan)
    width = np.zeros(len(preds))
    for i in range(len(preds)):
        idx = np.where(within[i])[0]
        if idx.size:
            lo[i] = grid[idx.min()]
            hi[i] = grid[idx.max()]
            width[i] = idx.size * step
    return dict(nctr_recommended=nctr_star, pred_dev_at_recommended=pred_at_star,
                nctr_window_lo=lo, nctr_window_hi=hi, nctr_window_width=width,
                delta_vs_operator=nctr_star - nctr_operator)


def rf_tree_spread_at(pipeline, X, nctr_star):
    """RandomForest epistemic uncertainty: tree-prediction std at the recommended
    NCTr, in % deviation units. NaN for non-forest models."""
    model = pipeline.named_steps["model"]
    if not hasattr(model, "estimators_"):
        return np.full(len(X), np.nan)
    Xs = X.copy()
    Xs[NCTR_COL] = nctr_star
    Xt = pipeline.named_steps["preprocess"].transform(Xs)
    tree_preds = np.stack([est.predict(Xt) for est in model.estimators_])
    return tree_preds.std(axis=0)


def process_type(sensor_type, feat_dir, out_dir, model_name, grid_pcts, grid_points,
                 use_mlflow):
    print(f"\n{'='*70}\nSENSOR TYPE: {sensor_type}  (recommender = {model_name})\n{'='*70}")
    df = load_single_type(feat_dir, sensor_type)
    elig, num_cols, mi_cols, cat_cols = prepare(df)
    tr = elig[elig["split"] == "train"]
    te = elig[elig["split"] == "test"]
    if len(tr) == 0 or len(te) == 0:
        print(f"  insufficient train/test rows ({len(tr)}/{len(te)}) - skipping.")
        return None

    # forward model = per-type pooled (05a), retrained here for self-containment
    pre = build_preprocessor(num_cols, mi_cols, cat_cols)
    model_obj, params = get_baseline_models()[model_name]
    pipeline = build_pipeline(pre, model_obj)
    feat_all = num_cols + mi_cols + cat_cols
    pipeline.fit(tr[feat_all], tr["_target"].values)

    # NCTr sweep grid from the TRAIN operator-NCTr distribution (avoid extrapolation)
    lo_p, hi_p = grid_pcts
    g_lo, g_hi = np.percentile(tr["_nctr_operator"], [lo_p, hi_p])
    grid = np.linspace(g_lo, g_hi, grid_points)

    X_te = te[feat_all].copy()
    nctr_op = te["_nctr_operator"].values
    preds = recommend_over_grid(pipeline, X_te, grid)
    rec = summarize_rows(preds, grid, nctr_op)
    rec["nctr_uncertainty_tree_std"] = rf_tree_spread_at(pipeline, X_te, rec["nctr_recommended"])

    # per-substrate recommendation table (test rows)
    out = pd.DataFrame({
        "sensor_type": sensor_type,
        "fa_fa": clean(te["fa_fa"]).values,
        "sub_substrat_id": te["sub_substrat_id"].values if "sub_substrat_id" in te else np.nan,
        "sensor_group": clean(te["sensor_group"]).values,
        "nctr_operator": nctr_op,
        "final_pct_dev_actual": te["_target"].values,
        **{k: rec[k] for k in ("nctr_recommended", "pred_dev_at_recommended",
                               "nctr_window_lo", "nctr_window_hi", "nctr_window_width",
                               "nctr_uncertainty_tree_std", "delta_vs_operator")},
    })
    rec_path = os.path.join(out_dir, f"{sensor_type}_nctr_recommendations.csv")
    out.to_csv(rec_path, index=False)

    # order (FA) level recommendation: one trim value per order
    fa = out.groupby("fa_fa").agg(
        sensor_group=("sensor_group", "first"),
        nctr_operator_med=("nctr_operator", "median"),
        nctr_recommended_med=("nctr_recommended", "median"),
        final_pct_dev_actual=("final_pct_dev_actual", "first"),
        nctr_window_width_med=("nctr_window_width", "median"),
    ).reset_index()
    fa["delta_vs_operator"] = fa["nctr_recommended_med"] - fa["nctr_operator_med"]
    fa_path = os.path.join(out_dir, f"{sensor_type}_nctr_recommendations_by_order.csv")
    fa.to_csv(fa_path, index=False)

    # observational validation: agreement with operators on already-good orders
    good = np.abs(out["final_pct_dev_actual"].values) <= F01_TOL
    stats = {
        "model": model_name,
        "test_substrates": int(len(out)),
        "test_orders": int(out["fa_fa"].nunique()),
        "nctr_grid": {"lo": float(g_lo), "hi": float(g_hi), "points": int(grid_points)},
        "pred_dev_at_recommended_mean_abs_pct": float(np.mean(np.abs(rec["pred_dev_at_recommended"]))),
        "delta_vs_operator_mean_abs": float(np.mean(np.abs(rec["delta_vs_operator"]))),
        "delta_vs_operator_median_abs": float(np.median(np.abs(rec["delta_vs_operator"]))),
        "f01_window_width_median": float(np.median(rec["nctr_window_width"])),
        "rows_with_empty_f01_window": int((rec["nctr_window_width"] == 0).sum()),
        "agreement_on_operator_good_rows_mean_abs": (
            float(np.mean(np.abs(rec["delta_vs_operator"][good]))) if good.any() else None),
        "n_operator_good_rows": int(good.sum()),
    }
    print(f"  test: {stats['test_substrates']} subs / {stats['test_orders']} orders")
    print(f"  predicted dev at recommended NCTr: mean|dev|={stats['pred_dev_at_recommended_mean_abs_pct']:.5f}% (≈0 by construction)")
    print(f"  recommended vs operator NCTr:      mean|Δ|={stats['delta_vs_operator_mean_abs']:.4f}  median|Δ|={stats['delta_vs_operator_median_abs']:.4f}")
    print(f"  F0.1 NCTr window width:            median={stats['f01_window_width_median']:.4f}  empty-window rows={stats['rows_with_empty_f01_window']}")
    print(f"  agreement on operator-good rows:   mean|Δ|={stats['agreement_on_operator_good_rows_mean_abs']}  (n={stats['n_operator_good_rows']})")
    print(f"  wrote: {rec_path}\n         {fa_path}")

    if use_mlflow:
        import mlflow
        import mlflow.sklearn
        from mlops_utils import configure_mlflow, log_dvc_data_version
        configure_mlflow(f"JUMO_{sensor_type}_nctr_recommendation")
        with mlflow.start_run(run_name=f"{sensor_type}_{model_name}_recommend"):
            mlflow.log_param("sensor_type", sensor_type)
            mlflow.log_param("recommender_model", model_name)
            mlflow.log_param("forward_model", "per_type_pooled")
            mlflow.log_param("grid_lo", g_lo)
            mlflow.log_param("grid_hi", g_hi)
            mlflow.log_param("grid_points", grid_points)
            for k, v in params.items():
                mlflow.log_param(f"fwd_{k}", v)
            log_dvc_data_version("full_data.csv")
            for k, v in stats.items():
                if isinstance(v, (int, float)) and v is not None:
                    mlflow.log_metric(k, v)
            mlflow.log_artifact(rec_path)
            mlflow.log_artifact(fa_path)
            safe = f"{sensor_type}_{model_name}_forward_for_recommend".replace(".", "_")
            mlflow.sklearn.log_model(pipeline, name=safe, serialization_format="pickle")

    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", default="Outputs/by_type")
    ap.add_argument("--out-dir", default="Outputs/models")
    ap.add_argument("--model", default="Ridge", choices=["Ridge", "RandomForest"],
                    help="forward model to invert for the recommendation")
    ap.add_argument("--grid-lo-pct", type=float, default=2.0)
    ap.add_argument("--grid-hi-pct", type=float, default=98.0)
    ap.add_argument("--grid-points", type=int, default=161)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    use_mlflow = not args.no_mlflow
    if use_mlflow:
        try:
            import mlflow  # noqa: F401
        except Exception:
            print("  (mlflow not importable - running in offline mode)")
            use_mlflow = False

    summary = {}
    for st in SENSOR_TYPES:
        if not os.path.exists(os.path.join(args.feat_dir, f"{st}_features.csv")):
            print(f"\n  {st}: feature file not found, skipping.")
            continue
        s = process_type(st, args.feat_dir, args.out_dir, args.model,
                         (args.grid_lo_pct, args.grid_hi_pct), args.grid_points, use_mlflow)
        if s:
            summary[st] = s

    sum_path = os.path.join(args.out_dir, "nctr_recommendation_summary.json")
    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n{'='*70}\nNCTR RECOMMENDATION SUMMARY ({args.model})\n{'='*70}")
    print(f"{'Type':6s} {'subs':>6s} {'orders':>7s} {'mean|Δ|':>9s} {'med window':>11s} {'good-row|Δ|':>12s}")
    for st, s in summary.items():
        g = s["agreement_on_operator_good_rows_mean_abs"]
        print(f"{st:6s} {s['test_substrates']:6d} {s['test_orders']:7d} "
              f"{s['delta_vs_operator_mean_abs']:9.4f} {s['f01_window_width_median']:11.4f} "
              f"{(f'{g:.4f}' if g is not None else 'n/a'):>12s}")
    print(f"\nwrote: {sum_path}")
    if not use_mlflow:
        print("(MLflow disabled - offline mode.)")


if __name__ == "__main__":
    main()
