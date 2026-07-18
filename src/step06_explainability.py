"""
Step 06 - SHAP explainability for the per-type forward model.

Run:
  python step06_explainability.py --feat-dir Outputs/by_type --out-dir Outputs/models
  python step06_explainability.py --models Ridge
  python step06_explainability.py --no-mlflow
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import json
import warnings
import numpy as np
import pandas as pd

from jumo_utils import num
from modeling import (
    NUMERIC_FEATURES, MISSING_INDICATORS, CATEGORICAL_FEATURES,
    TARGET, filter_to_available, build_preprocessor, build_pipeline,
    get_baseline_models,
)

warnings.filterwarnings("ignore", message="Skipping features without any observed values")

SENSOR_TYPES = ["PCA", "PCS", "PCKL"]


def load_single_type(feat_dir, sensor_type):
    feat_path = os.path.join(feat_dir, f"{sensor_type}_features.csv")
    split_path = os.path.join(feat_dir, f"{sensor_type}_split_index.csv")
    f = pd.read_csv(feat_path, dtype=str, keep_default_na=False)
    s = pd.read_csv(split_path, dtype=str, keep_default_na=False)
    f = f.merge(s.rename(columns={"fa": "fa_fa"})[["fa_fa", "split"]], on="fa_fa", how="left")
    f.loc[f["split"].isna() | (f["split"] == ""), "split"] = "train"
    return f


def prepare(df):
    """Mirror step05_per_type_model.py: keep sensor_group, drop sensor_type."""
    df = df.copy()
    df["_target"] = num(df[TARGET])
    avail = set(df.columns)
    num_cols = filter_to_available(NUMERIC_FEATURES, avail)
    mi_cols = filter_to_available(MISSING_INDICATORS, avail)
    cat_cols = filter_to_available([c for c in CATEGORICAL_FEATURES if c != "sensor_type"], avail)
    for c in num_cols + mi_cols:
        df[c] = num(df[c])
    elig = df[(df["train_eligible"].astype(str) == "True") & df["_target"].notna()].copy()
    return elig, num_cols, mi_cols, cat_cols


def original_of(encoded_name, cat_cols):
    """Map a ColumnTransformer encoded feature name back to its original input column.
    num__X / mi__X -> X ; cat__<col>_<category> -> <col> (longest-prefix match)."""
    for pfx in ("num__", "mi__", "cat__"):
        if encoded_name.startswith(pfx):
            rest = encoded_name[len(pfx):]
            if pfx == "cat__":
                cands = [c for c in cat_cols if rest.startswith(c + "_")]
                return max(cands, key=len) if cands else rest
            return rest
    return encoded_name


def aggregation_matrix(encoded_names, cat_cols):
    """Build (n_encoded x n_original) 0/1 matrix mapping encoded cols to original
    features, plus the ordered list of original feature names."""
    originals = [original_of(n, cat_cols) for n in encoded_names]
    uniq = list(dict.fromkeys(originals))            # preserve first-seen order
    idx = {f: j for j, f in enumerate(uniq)}
    M = np.zeros((len(encoded_names), len(uniq)))
    for i, o in enumerate(originals):
        M[i, idx[o]] = 1.0
    return M, uniq


def shap_for_model(model_name, pipeline, X_bg, X_explain):
    """Return SHAP values on the ENCODED feature space for the given fitted pipeline.
    Ridge -> LinearExplainer (exact); RandomForest -> TreeExplainer (exact)."""
    import shap
    model = pipeline.named_steps["model"]
    Xbg = pipeline.named_steps["preprocess"].transform(X_bg)
    Xex = pipeline.named_steps["preprocess"].transform(X_explain)
    if model_name == "RandomForest":
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.LinearExplainer(model, Xbg)
    vals = explainer.shap_values(Xex)
    vals = np.asarray(vals)
    if vals.ndim == 3:            # some versions return (n, f, 1) for single-output
        vals = vals[..., 0]
    return vals, Xex


def explain_type(sensor_type, feat_dir, out_dir, models, max_explain, bg_size,
                 n_examples, use_mlflow):
    print(f"\n{'='*70}\nSENSOR TYPE: {sensor_type}\n{'='*70}")
    df = load_single_type(feat_dir, sensor_type)
    elig, num_cols, mi_cols, cat_cols = prepare(df)
    tr = elig[elig["split"] == "train"]
    te = elig[elig["split"] == "test"]
    if len(tr) == 0 or len(te) == 0:
        print(f"  insufficient train/test ({len(tr)}/{len(te)}) - skipping.")
        return None
    feat = num_cols + mi_cols + cat_cols

    # sample the rows to explain (SHAP cost) and a background set
    rng = np.random.RandomState(42)
    te_idx = te.index.to_numpy()
    if len(te_idx) > max_explain:
        te_idx = rng.choice(te_idx, max_explain, replace=False)
    X_explain = elig.loc[te_idx, feat]
    bg = tr.sample(min(bg_size, len(tr)), random_state=42)
    X_bg = bg[feat]

    type_summary = {}
    for model_name in models:
        model_obj, params = get_baseline_models()[model_name]
        pipeline = build_pipeline(build_preprocessor(num_cols, mi_cols, cat_cols), model_obj)
        pipeline.fit(tr[feat], tr["_target"].values)

        enc_names = list(pipeline.named_steps["preprocess"].get_feature_names_out())
        M, originals = aggregation_matrix(enc_names, cat_cols)

        shap_vals, X_enc = shap_for_model(model_name, pipeline, X_bg, X_explain)
        # aggregate encoded SHAP -> original features (additivity preserved by summing)
        agg = shap_vals @ M                         # (n_explain x n_original)
        importance = np.abs(agg).mean(axis=0)       # mean |SHAP| per original feature
        net_dir = agg.mean(axis=0)                  # mean signed SHAP (net push)

        imp_df = (pd.DataFrame({"feature": originals,
                                "mean_abs_shap": importance,
                                "mean_signed_shap": net_dir})
                  .sort_values("mean_abs_shap", ascending=False)
                  .reset_index(drop=True))
        imp_df["direction"] = np.where(imp_df["mean_signed_shap"] >= 0, "raises dev", "lowers dev")
        imp_path = os.path.join(out_dir, f"{sensor_type}_{model_name}_shap_importance.csv")
        imp_df.to_csv(imp_path, index=False)

        print(f"\n  --- {model_name}: top features by mean |SHAP| ---")
        for _, r in imp_df.head(8).iterrows():
            print(f"    {r['feature']:30s} {r['mean_abs_shap']:.5f}  ({r['direction']})")

        # per-order example explanations
        examples = []
        ex_rows = elig.loc[te_idx].drop_duplicates(subset=["fa_fa"]).head(n_examples)
        pos = {ix: k for k, ix in enumerate(te_idx)}
        for _, exr in ex_rows.iterrows():
            k = pos[exr.name]
            contrib = pd.Series(agg[k], index=originals).reindex(imp_df["feature"])
            top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(5)
            examples.append({
                "fa_fa": str(exr["fa_fa"]),
                "sensor_group": str(exr.get("sensor_group", "")),
                "actual_final_pct_dev": float(num(pd.Series([exr[TARGET]]))[0]),
                "top_feature_contributions": {f: round(float(v), 5) for f, v in top.items()},
            })

        # Ridge cross-check: |standardized coefficient| ranking (no extra deps; SHAP
        # must agree with this for the numeric, standardized features)
        coef_rank = None
        if model_name == "Ridge":
            coef = pipeline.named_steps["model"].coef_
            coef_imp = (pd.Series(np.abs(coef), index=enc_names)
                        .groupby([original_of(n, cat_cols) for n in enc_names]).sum()
                        .sort_values(ascending=False))
            coef_rank = list(coef_imp.head(8).index)
            cc_path = os.path.join(out_dir, f"{sensor_type}_Ridge_coef_importance.csv")
            coef_imp.rename("abs_coef").to_csv(cc_path)

        type_summary[model_name] = {
            "n_explained": int(len(X_explain)),
            "top_features": imp_df["feature"].head(8).tolist(),
            "coef_crosscheck_top8": coef_rank,
            "examples": examples,
            "importance_csv": os.path.basename(imp_path),
        }

        if use_mlflow:
            import mlflow
            from mlops_utils import configure_mlflow, log_dvc_data_version
            configure_mlflow(f"JUMO_{sensor_type}_explainability")
            with mlflow.start_run(run_name=f"{sensor_type}_{model_name}_shap"):
                mlflow.log_param("sensor_type", sensor_type)
                mlflow.log_param("explained_model", model_name)
                mlflow.log_param("n_explained", int(len(X_explain)))
                mlflow.log_param("background_size", int(len(X_bg)))
                for k, v in params.items():
                    mlflow.log_param(f"fwd_{k}", v)
                log_dvc_data_version("full_data.csv")
                for _, r in imp_df.head(10).iterrows():
                    mlflow.log_metric(f"shap_{r['feature']}", float(r["mean_abs_shap"]))
                mlflow.log_artifact(imp_path)
                if coef_rank is not None:
                    mlflow.log_artifact(cc_path)

    return type_summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", default="Outputs/by_type")
    ap.add_argument("--out-dir", default="Outputs/models")
    ap.add_argument("--models", nargs="+", default=["Ridge", "RandomForest"],
                    choices=["Ridge", "RandomForest"])
    ap.add_argument("--max-explain", type=int, default=1000,
                    help="cap on test rows passed to SHAP (cost control)")
    ap.add_argument("--bg-size", type=int, default=200,
                    help="background sample size for the linear explainer")
    ap.add_argument("--n-examples", type=int, default=3)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    try:
        import shap  # noqa: F401
    except Exception:
        print("ERROR: shap is not installed. Run:  pip install shap")
        sys.exit(1)

    use_mlflow = not args.no_mlflow
    if use_mlflow:
        try:
            import mlflow  # noqa: F401
        except Exception:
            print("  (mlflow not importable - offline mode)")
            use_mlflow = False

    summary = {}
    for st in SENSOR_TYPES:
        if not os.path.exists(os.path.join(args.feat_dir, f"{st}_features.csv")):
            print(f"\n  {st}: feature file not found, skipping.")
            continue
        s = explain_type(st, args.feat_dir, args.out_dir, args.models,
                         args.max_explain, args.bg_size, args.n_examples, use_mlflow)
        if s:
            summary[st] = s

    sum_path = os.path.join(args.out_dir, "explainability_summary.json")
    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote: {sum_path}")
    if not use_mlflow:
        print("(MLflow disabled - offline mode.)")


if __name__ == "__main__":
    main()
