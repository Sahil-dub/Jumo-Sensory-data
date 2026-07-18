"""
step06c_optionA_explainability.py - explain the Option A NCTr model (Transparency).

Run:
  python src/step06c_optionA_explainability.py --feat-dir Outputs/by_type --out-dir Outputs/models
  python src/step06c_optionA_explainability.py --no-mlflow
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse, json, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from modeling import build_preprocessor, build_pipeline
from step05c_nctr_model import load_type, pick_alpha   # reuse validated Option A code

warnings.filterwarnings("ignore", message="Skipping features without any observed values")
SENSOR_TYPES = ["PCA", "PCS", "PCKL"]


def original_of(name, cat_cols):
    for pfx in ("num__", "mi__", "cat__"):
        if name.startswith(pfx):
            rest = name[len(pfx):]
            if pfx == "cat__":
                cands = [c for c in cat_cols if rest.startswith(c + "_")]
                return max(cands, key=len) if cands else rest
            return rest
    return name


def aggregation_matrix(enc_names, cat_cols):
    originals = [original_of(n, cat_cols) for n in enc_names]
    uniq = list(dict.fromkeys(originals))
    idx = {f: j for j, f in enumerate(uniq)}
    M = np.zeros((len(enc_names), len(uniq)))
    for i, o in enumerate(originals):
        M[i, idx[o]] = 1.0
    return M, uniq


def explain_type(T, feat_dir, out_dir, max_explain, bg_size, n_examples, use_mlflow):
    tr, te, ncol, mcol, ccol = load_type(feat_dir, T)
    if len(tr) == 0 or len(te) == 0:
        print(f"\n{T}: insufficient data - skipping.")
        return None
    feat = ncol + mcol + ccol
    alpha = pick_alpha(tr, feat, ncol, mcol, ccol)
    pipe = build_pipeline(build_preprocessor(ncol, mcol, ccol), Ridge(alpha=alpha))
    pipe.fit(tr[feat], tr["_y"].values)
    pre, ridge = pipe.named_steps["preprocess"], pipe.named_steps["model"]
    enc_names = list(pre.get_feature_names_out())
    M, originals = aggregation_matrix(enc_names, ccol)

    # rows to explain + background
    rng = np.random.RandomState(42)
    idx = te.index.to_numpy()
    if len(idx) > max_explain:
        idx = rng.choice(idx, max_explain, replace=False)
    X_explain = te.loc[idx, feat]
    X_bg = tr.sample(min(bg_size, len(tr)), random_state=42)[feat]

    import shap
    Xex = pre.transform(X_explain)
    explainer = shap.LinearExplainer(ridge, pre.transform(X_bg))
    shap_vals = np.asarray(explainer.shap_values(Xex))
    if shap_vals.ndim == 3:
        shap_vals = shap_vals[..., 0]

    agg = shap_vals @ M
    importance = np.abs(agg).mean(axis=0)
    net = agg.mean(axis=0)
    imp_df = (pd.DataFrame({"feature": originals, "mean_abs_shap": importance,
                            "mean_signed_shap": net})
              .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
    imp_df["direction"] = np.where(imp_df["mean_signed_shap"] >= 0, "raises NCTr", "lowers NCTr")
    imp_path = os.path.join(out_dir, f"{T}_optionA_shap_importance.csv")
    imp_df.to_csv(imp_path, index=False)

    # coefficient cross-check (exact for linear)
    coef_imp = (pd.Series(np.abs(ridge.coef_), index=enc_names)
                .groupby([original_of(n, ccol) for n in enc_names]).sum()
                .sort_values(ascending=False))
    cc_path = os.path.join(out_dir, f"{T}_optionA_coef_importance.csv")
    coef_imp.rename("abs_coef").to_csv(cc_path)

    print(f"\n=== {T} (alpha={alpha}) top features by mean |SHAP| ===")
    for _, r in imp_df.head(8).iterrows():
        print(f"   {r['feature']:28s} {r['mean_abs_shap']:.5f}  ({r['direction']})")

    # per-order examples
    examples = []
    pos = {ix: k for k, ix in enumerate(idx)}
    for _, exr in te.loc[idx].drop_duplicates("fa_fa").head(n_examples).iterrows():
        k = pos[exr.name]
        contrib = pd.Series(agg[k], index=originals).reindex(imp_df["feature"])
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(5)
        examples.append({"fa_fa": str(exr["fa_fa"]), "sensor_group": str(exr.get("sensor_group", "")),
                         "actual_nctr": float(exr["_y"]),
                         "predicted_nctr": float(pipe.predict(exr[feat].to_frame().T)[0]),
                         "top_feature_contributions": {f: round(float(v), 5) for f, v in top.items()}})

    if use_mlflow:
        import mlflow
        from mlops_utils import configure_mlflow, log_dvc_data_version
        configure_mlflow(f"JUMO_{T}_optionA_explainability")
        with mlflow.start_run(run_name=f"{T}_optionA_shap"):
            mlflow.log_param("target", "target_nctr")
            mlflow.log_param("alpha", alpha)
            mlflow.log_param("n_explained", int(len(X_explain)))
            log_dvc_data_version("full_data.csv")
            for _, r in imp_df.head(10).iterrows():
                mlflow.log_metric(f"shap_{r['feature']}", float(r["mean_abs_shap"]))
            mlflow.log_artifact(imp_path)
            mlflow.log_artifact(cc_path)

    return {"alpha": alpha, "top_shap": imp_df["feature"].head(8).tolist(),
            "top_coef": list(coef_imp.head(8).index), "examples": examples}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", default="Outputs/by_type")
    ap.add_argument("--out-dir", default="Outputs/models")
    ap.add_argument("--max-explain", type=int, default=1000)
    ap.add_argument("--bg-size", type=int, default=200)
    ap.add_argument("--n-examples", type=int, default=3)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    try:
        import shap  # noqa: F401
    except Exception:
        print("ERROR: shap not installed. Run:  pip install shap")
        sys.exit(1)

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
        r = explain_type(T, args.feat_dir, args.out_dir, args.max_explain,
                         args.bg_size, args.n_examples, use_mlflow)
        if r:
            summary[T] = r

    with open(os.path.join(args.out_dir, "optionA_explainability_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nwrote: {os.path.join(args.out_dir, 'optionA_explainability_summary.json')}")
    if not use_mlflow:
        print("(MLflow disabled.)")


if __name__ == "__main__":
    main()