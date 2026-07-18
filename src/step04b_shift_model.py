"""
step04b_shift_model.py - model the SCREEN-PRINTING SHIFT.
Run:
  python src/step04b_shift_model.py --feat-dir Outputs/by_type --table Outputs/modeling_table_flagged.csv --out-dir Outputs/models
  python src/step04b_shift_model.py --no-mlflow
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse, json, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from jumo_utils import num
from modeling import (NUMERIC_FEATURES, MISSING_INDICATORS, CATEGORICAL_FEATURES,
                      filter_to_available, build_preprocessor, build_pipeline)

warnings.filterwarnings("ignore", message="Skipping features without any observed values")
SENSOR_TYPES = ["PCA", "PCS", "PCKL"]
SHIFT_LO, SHIFT_HI = -5.0, 10.0     # transparent plausibility filter (report dropped)


def load(feat_dir, table_path, T):
    f = pd.read_csv(os.path.join(feat_dir, f"{T}_features.csv"), dtype=str, keep_default_na=False)
    s = pd.read_csv(os.path.join(feat_dir, f"{T}_split_index.csv"), dtype=str, keep_default_na=False)
    f = f.merge(s.rename(columns={"fa": "fa_fa"})[["fa_fa", "split"]], on="fa_fa", how="left")
    f.loc[f["split"].isna() | (f["split"] == ""), "split"] = "train"
    # shift target from the modeling table (leakage cols kept there, absent from features)
    mt = pd.read_csv(table_path, dtype=str, keep_default_na=False,
                     usecols=lambda c: c in {"sub_substrat_id", "laser_r0_ft_mean", "laser_n_r0_ft_mean"})
    mt["ft"] = num(mt["laser_r0_ft_mean"]); mt["nft"] = num(mt["laser_n_r0_ft_mean"])
    mt = mt[(mt["ft"] > 0) & (mt["nft"] > 0)].copy()
    mt["shift_pct"] = (mt["nft"] - mt["ft"]) / mt["ft"] * 100
    f = f.merge(mt[["sub_substrat_id", "shift_pct"]], on="sub_substrat_id", how="inner")
    f["sensor_type"] = T
    return f


def prep(df):
    avail = set(df.columns)
    # pre-laser features (exclude target_nctr - not used to predict the shift)
    ncol = [c for c in filter_to_available(NUMERIC_FEATURES, avail) if c != "target_nctr"]
    mcol = filter_to_available(MISSING_INDICATORS, avail)
    ccol = filter_to_available([c for c in CATEGORICAL_FEATURES if c != "sensor_type"], avail)
    for c in ncol + mcol:
        df[c] = num(df[c])
    return ncol, mcol, ccol


def run_type(T, feat_dir, table_path, out_dir, use_mlflow):
    df = load(feat_dir, table_path, T)
    n_raw = len(df)
    if n_raw < 50:
        print(f"\n{T}: only {n_raw} substrates have a Nachmessung shift - skipping.")
        return None
    df = df[(df["shift_pct"] >= SHIFT_LO) & (df["shift_pct"] <= SHIFT_HI)].copy()
    ncol, mcol, ccol = prep(df)
    feat = ncol + mcol + ccol
    tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
    if len(tr) < 30 or len(te) < 20:
        print(f"\n{T}: too few train/test shift rows ({len(tr)}/{len(te)}) - skipping.")
        return None
    ytr, yte = tr["shift_pct"].values, te["shift_pct"].values

    base = float(np.mean(np.abs(yte - ytr.mean())))
    # configuration structure
    g = tr.groupby("sensor_group")["shift_pct"]
    between = float(g.mean().std())
    within = float(np.sqrt((g.var(ddof=0) * g.count()).sum() / g.count().sum()))
    # label only claims CONFIG-DRIVEN when between exceeds within by a clear margin;
    # near-equal spreads are labelled honestly as ambiguous.
    CONFIG_MARGIN = 1.5
    if between >= CONFIG_MARGIN * within:
        structure = "CONFIG-DRIVEN"
    elif between > within:
        structure = "WEAK/AMBIGUOUS (between only marginally above within)"
    else:
        structure = "mostly within-config noise"
    cfg_mean = g.mean()
    pc_pred = te["sensor_group"].map(cfg_mean).fillna(ytr.mean()).values
    pc_mae = float(np.mean(np.abs(yte - pc_pred)))
    # model
    pipe = build_pipeline(build_preprocessor(ncol, mcol, ccol), Ridge(alpha=10))
    pipe.fit(tr[feat], ytr)
    mdl_mae = float(np.mean(np.abs(yte - pipe.predict(te[feat]))))
    skill = (1 - mdl_mae / base) * 100 if base > 0 else float("nan")

    print(f"\n=== {T} : screen-printing shift ===")
    print(f"  substrates with shift: {n_raw} (Nachmessung sample) | after plausibility filter: {len(df)}")
    print(f"  shift median={df['shift_pct'].median():+.3f}%  std={df['shift_pct'].std():.3f}%")
    print(f"  config structure: between={between:.3f}%  within={within:.3f}%  -> {structure}")
    print(f"  naive-mean MAE={base:.4f}%  | per-config-mean MAE={pc_mae:.4f}%  | model MAE={mdl_mae:.4f}%")
    print(f"  model beats naive by {skill:+.0f}%")

    res = pd.DataFrame([{"sensor_type": T, "n_shift_substrates": len(df),
                         "shift_median_pct": round(float(df["shift_pct"].median()), 4),
                         "shift_std_pct": round(float(df["shift_pct"].std()), 4),
                         "between_config_std": round(between, 4),
                         "within_config_std": round(within, 4),
                         "config_structure": structure,
                         "config_driven": bool(between >= CONFIG_MARGIN * within),
                         "naive_mae": round(base, 4), "per_config_mae": round(pc_mae, 4),
                         "model_mae": round(mdl_mae, 4), "skill_vs_naive_pct": round(skill, 1)}])
    res.to_csv(os.path.join(out_dir, f"{T}_shift_metrics.csv"), index=False)
    te_out = te[["fa_fa", "sub_substrat_id", "sensor_group", "shift_pct"]].copy()
    te_out["shift_predicted"] = pipe.predict(te[feat])
    te_out.to_csv(os.path.join(out_dir, f"{T}_shift_predictions.csv"), index=False)

    if use_mlflow:
        import mlflow
        from mlops_utils import configure_mlflow, log_dvc_data_version
        configure_mlflow(f"JUMO_{T}_shift_model")
        with mlflow.start_run(run_name=f"{T}_screenprint_shift"):
            mlflow.log_param("target", "screen_print_shift_pct")
            mlflow.log_param("definition", "(n_r0_ft_mean - r0_ft_mean)/r0_ft_mean*100")
            mlflow.log_param("n_shift_substrates", len(df))
            log_dvc_data_version("full_data.csv")
            mlflow.log_metric("naive_mae", base)
            mlflow.log_metric("per_config_mae", pc_mae)
            mlflow.log_metric("model_mae", mdl_mae)
            mlflow.log_metric("skill_vs_naive_pct", skill)
            mlflow.log_metric("between_config_std", between)
            mlflow.log_metric("within_config_std", within)
            mlflow.log_artifact(os.path.join(out_dir, f"{T}_shift_metrics.csv"))

    return {"n_shift_substrates": len(df),
            "shift_median_pct": round(float(df["shift_pct"].median()), 4),
            "config_structure": structure,
            "config_driven": bool(between >= CONFIG_MARGIN * within),
            "between_config_std": round(between, 4), "within_config_std": round(within, 4),
            "naive_mae": round(base, 4), "per_config_mae": round(pc_mae, 4),
            "model_mae": round(mdl_mae, 4), "skill_vs_naive_pct": round(skill, 1),
            "note": "Shift is measured on the ~20% Nachmessung sample. Predictable/config-"
                    "driven for PCA. Does NOT rescue the forward model (operator already "
                    "compensates the config-level shift); serves as evidence explaining why "
                    "direct NCTr prediction (Option A) works."}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", default="Outputs/by_type")
    ap.add_argument("--table", default="Outputs/modeling_table_flagged.csv")
    ap.add_argument("--out-dir", default="Outputs/models")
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
        if not os.path.exists(args.table):
            print(f"ERROR: modeling table not found at {args.table}")
            sys.exit(1)
        r = run_type(T, args.feat_dir, args.table, args.out_dir, use_mlflow)
        if r:
            summary[T] = r

    with open(os.path.join(args.out_dir, "shift_model_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nwrote: {os.path.join(args.out_dir, 'shift_model_summary.json')}")
    if not use_mlflow:
        print("(MLflow disabled.)")


if __name__ == "__main__":
    main()