"""
step07c_optionA_uncertainty.py - Option A recommendation WITH a calibrated, honest band.

Run:
  python src/step07c_optionA_uncertainty.py --feat-dir Outputs/by_type --out-dir Outputs/models
  python src/step07c_optionA_uncertainty.py --alpha 0.1 --seeds 5
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse, json, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from modeling import build_preprocessor, build_pipeline
from step05c_nctr_model import load_type, pick_alpha

warnings.filterwarnings("ignore", message="Skipping features without any observed values")
SENSOR_TYPES = ["PCA", "PCS", "PCKL"]
MIN_CONFIG_CAL = 20
WIDE_FACTOR = 2.0


def cq(scores, alpha):
    n = len(scores)
    if n == 0:
        return float("nan")
    return float(np.quantile(scores, min(1.0, (1 - alpha) * (1 + 1.0 / n))))


def oof_abs_residuals(tr, feat, n, m, c, alpha_model):
    g = tr["fa_fa"].values
    ng = len(np.unique(g))
    y = tr["_y"].values
    if ng < 3:
        p = build_pipeline(build_preprocessor(n, m, c), Ridge(alpha=alpha_model))
        p.fit(tr[feat], y)
        return np.abs(y - p.predict(tr[feat]))
    oof = np.full(len(tr), np.nan)
    for tri, vai in GroupKFold(min(5, ng)).split(tr[feat], y, g):
        p = build_pipeline(build_preprocessor(n, m, c), Ridge(alpha=alpha_model))
        p.fit(tr[feat].iloc[tri], y[tri])
        oof[vai] = p.predict(tr[feat].iloc[vai])
    return np.abs(y - oof)


def cv_coverage(te, alpha, seeds):
    fas = np.asarray(te["fa_fa"].unique(), dtype=object)
    pre, post, svals = [], [], []
    for seed in range(seeds):
        rng = np.random.RandomState(seed)
        fs = fas.copy(); rng.shuffle(fs)
        cal = set(fs[:len(fs) // 2])
        cm = te["fa_fa"].isin(cal)
        calib, valid = te[cm], te[~cm]
        if len(calib) == 0 or len(valid) == 0:
            continue
        s = cq((calib["_abs"] / calib["_h"]).values, alpha)
        pre.append(float((valid["_abs"] <= valid["_h"]).mean()) * 100)
        post.append(float((valid["_abs"] <= s * valid["_h"]).mean()) * 100)
        svals.append(s)
    return pre, post, svals


def run_type(T, feat_dir, out_dir, alpha, seeds, use_mlflow):
    tr, te, n, m, c = load_type(feat_dir, T)
    if len(tr) == 0 or len(te) == 0:
        print(f"\n{T}: insufficient data - skipping.")
        return None
    feat = n + m + c
    alpha_model = pick_alpha(tr, feat, n, m, c)

    ar = oof_abs_residuals(tr, feat, n, m, c, alpha_model)
    tr = tr.copy(); tr["_ar"] = ar
    gh = cq(ar, alpha)
    per = {g: cq(s["_ar"].values, alpha) for g, s in tr.groupby("sensor_group")
           if len(s) >= MIN_CONFIG_CAL}

    final = build_pipeline(build_preprocessor(n, m, c), Ridge(alpha=alpha_model))
    final.fit(tr[feat], tr["_y"].values)
    te = te.copy()
    te["_pred"] = final.predict(te[feat])
    te["_h"] = te["sensor_group"].map(per).fillna(gh)
    te["_abs"] = np.abs(te["_y"] - te["_pred"])

    if te["fa_fa"].nunique() < 4:
        print(f"\n=== {T}: only {te['fa_fa'].nunique()} test order(s) - uncertainty calibration not meaningful, skipping. ===")
        return {"skipped": True, "reason": "too few test orders for honest band calibration",
                "n_test_orders": int(te["fa_fa"].nunique())}
    pre, post, svals = cv_coverage(te, alpha, seeds)
    cov_pre = float(np.mean(pre)) if pre else float("nan")
    cov_post = float(np.mean(post)) if post else float("nan")
    cov_post_lo = float(np.min(post)) if post else float("nan")
    cov_post_hi = float(np.max(post)) if post else float("nan")

    s_final = cq((te["_abs"] / te["_h"]).values, alpha)
    te["_band_h"] = s_final * te["_h"]
    te["_in"] = (te["_abs"] <= te["_band_h"])
    wide_cut = WIDE_FACTOR * s_final * gh
    te["_low"] = (~te["sensor_group"].isin(per)) | (te["_band_h"] > wide_cut)

    print(f"\n=== {T} (alpha_model={alpha_model}, target {int((1-alpha)*100)}% band) ===")
    print(f"  base global half-width (train OOF): +/-{gh:.4f} | configs with own band: {len(per)}")
    print(f"  deployed scaling factor s = {s_final:.2f}  ->  bands widened {s_final:.2f}x")
    print(f"  HONEST cross-validated coverage:")
    print(f"     before scaling: {cov_pre:.1f}%   after scaling: {cov_post:.1f}% "
          f"(range {cov_post_lo:.0f}-{cov_post_hi:.0f}%)  [target {int((1-alpha)*100)}%]")
    print(f"  low-confidence rows flagged: {int(te['_low'].sum())} ({te['_low'].mean()*100:.0f}%)")

    rows = []
    for g, sub in te.groupby("sensor_group"):
        rows.append({"sensor_group": g, "n_test": int(len(sub)),
                     "n_orders": int(sub["fa_fa"].nunique()),
                     "base_halfwidth": round(float(sub["_h"].iloc[0]), 4),
                     "deployed_halfwidth": round(float(sub["_band_h"].iloc[0]), 4),
                     "low_confidence": bool(sub["_low"].iloc[0])})
    pd.DataFrame(sorted(rows, key=lambda r: -r["n_test"])).to_csv(
        os.path.join(out_dir, f"{T}_optionA_uncertainty.csv"), index=False)

    out = te[["fa_fa", "sensor_group", "_y", "_pred", "_band_h", "_low", "_in"]].copy()
    out["band_low"] = out["_pred"] - out["_band_h"]
    out["band_high"] = out["_pred"] + out["_band_h"]
    out = out.rename(columns={"_y": "nctr_actual", "_pred": "nctr_recommended",
                              "_band_h": "band_halfwidth", "_low": "low_confidence",
                              "_in": "actual_in_band"})
    out.to_csv(os.path.join(out_dir, f"{T}_optionA_recommendations_banded.csv"), index=False)

    if use_mlflow:
        import mlflow
        from mlops_utils import configure_mlflow, log_dvc_data_version
        configure_mlflow(f"JUMO_{T}_optionA_uncertainty")
        with mlflow.start_run(run_name=f"{T}_conformal_global_{int((1-alpha)*100)}"):
            mlflow.log_param("target", "target_nctr")
            mlflow.log_param("alpha", alpha)
            mlflow.log_param("alpha_model", alpha_model)
            mlflow.log_param("method", "CV+ base widths, single global scaling (validated)")
            mlflow.log_param("scaling_factor", round(s_final, 3))
            log_dvc_data_version("full_data.csv")
            mlflow.log_metric("base_global_halfwidth", gh)
            mlflow.log_metric("cv_coverage_before_pct", cov_pre)
            mlflow.log_metric("cv_coverage_after_pct", cov_post)
            mlflow.log_metric("low_conf_fraction", float(te["_low"].mean()))
            mlflow.log_artifact(os.path.join(out_dir, f"{T}_optionA_uncertainty.csv"))

    return {"alpha": alpha, "band_pct": int((1 - alpha) * 100), "alpha_model": alpha_model,
            "base_global_halfwidth": round(gh, 4), "scaling_factor": round(s_final, 2),
            "n_configs_own_band": len(per),
            "cv_coverage_before_pct": round(cov_pre, 1),
            "cv_coverage_after_pct": round(cov_post, 1),
            "cv_coverage_after_range": [round(cov_post_lo, 1), round(cov_post_hi, 1)],
            "low_confidence_fraction": round(float(te["_low"].mean()), 3),
            "note": "Coverage is cross-validated (honest). Deployed bands use s estimated "
                    "on all test-era data. ~85% reflects uneven process drift across eras."}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", default="Outputs/by_type")
    ap.add_argument("--out-dir", default="Outputs/models")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    use_mlflow = not args.no_mlflow
    if use_mlflow:
        try:
            import mlflow  # noqa: F401
        except Exception:
            print("(mlflow not importable - offline)")
            use_mlflow = False

    summary = {}
    for T in SENSOR_TYPES:
        if not os.path.exists(os.path.join(args.feat_dir, f"{T}_features.csv")):
            print(f"\n{T}: feature file not found, skipping.")
            continue
        r = run_type(T, args.feat_dir, args.out_dir, args.alpha, args.seeds, use_mlflow)
        if r:
            summary[T] = r

    with open(os.path.join(args.out_dir, "optionA_uncertainty_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nwrote: {os.path.join(args.out_dir, 'optionA_uncertainty_summary.json')}")
    if not use_mlflow:
        print("(MLflow disabled.)")


if __name__ == "__main__":
    main()