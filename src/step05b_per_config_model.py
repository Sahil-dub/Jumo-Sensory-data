"""
Step 05b - train standalone models PER CONFIGURATION for viable configs.

Run:  python step05b_per_config_model.py --feat-dir Outputs/by_type --out-dir Outputs/models
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import json
import numpy as np
import pandas as pd
import mlflow

from jumo_utils import clean, num
from mlops_utils import configure_mlflow, log_dvc_data_version
from modeling import (
    NUMERIC_FEATURES, MISSING_INDICATORS, CATEGORICAL_FEATURES,
    BASELINE_EXCLUDED, TARGET,
    filter_to_available, build_preprocessor, build_pipeline,
    get_baseline_models, compute_metrics,
)

SENSOR_TYPES = ["PCA", "PCS", "PCKL"]

# Viability thresholds — documented, tunable
MIN_TRAIN_FA = 20
MIN_TEST_FA = 5


def load_type_with_split(feat_dir, sensor_type):
    """Load one type's feature file + split index, merge split assignment."""
    feat_path = os.path.join(feat_dir, f"{sensor_type}_features.csv")
    split_path = os.path.join(feat_dir, f"{sensor_type}_split_index.csv")
    f = pd.read_csv(feat_path, dtype=str, keep_default_na=False)
    s = pd.read_csv(split_path, dtype=str, keep_default_na=False)
    f = f.merge(s.rename(columns={"fa": "fa_fa"})[["fa_fa", "split"]], on="fa_fa", how="left")
    f.loc[f["split"].isna() | (f["split"] == ""), "split"] = "train"
    return f


def find_viable_configs(df, min_train_fa, min_test_fa):
    """Identify configurations with enough orders for standalone modeling."""
    eligible = df[
        (df["train_eligible"].astype(str) == "True") &
        num(df[TARGET]).notna()
    ].copy()
    eligible["sg"] = clean(eligible["sensor_group"])

    results = []
    for sg, g in eligible.groupby("sg"):
        train_fa = clean(g.loc[g["split"] == "train", "fa_fa"]).nunique()
        test_fa = clean(g.loc[g["split"] == "test", "fa_fa"]).nunique()
        train_subs = (g["split"] == "train").sum()
        test_subs = (g["split"] == "test").sum()
        viable = train_fa >= min_train_fa and test_fa >= min_test_fa
        results.append({
            "config": sg, "train_fa": train_fa, "test_fa": test_fa,
            "train_subs": train_subs, "test_subs": test_subs, "viable": viable,
        })
    return pd.DataFrame(results).sort_values("train_fa", ascending=False)


def train_single_config(df, config_name, sensor_type, out_dir):
    """Train Ridge + RF on one configuration's data only."""
    eligible = df[
        (df["train_eligible"].astype(str) == "True") &
        num(df[TARGET]).notna() &
        (clean(df["sensor_group"]) == config_name)
    ].copy()

    available = set(eligible.columns)

    # Remove sensor_group and sensor_type from features — they're constant within one config
    cat_cols_for_config = [
        c for c in CATEGORICAL_FEATURES
        if c not in ("sensor_type", "sensor_group")
    ]

    num_cols = filter_to_available(NUMERIC_FEATURES, available)
    mi_cols = filter_to_available(MISSING_INDICATORS, available)
    cat_cols = filter_to_available(cat_cols_for_config, available)

    # Convert types
    eligible["_target"] = num(eligible[TARGET])
    for c in num_cols + mi_cols:
        eligible[c] = num(eligible[c])

    X = eligible[num_cols + mi_cols + cat_cols]
    y = eligible["_target"].values
    split = eligible["split"].values
    fa = clean(eligible["fa_fa"])

    train_mask = split == "train"
    test_mask = split == "test"
    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    n_train_fa = fa[train_mask].nunique()
    n_test_fa = fa[test_mask].nunique()

    if len(X_test) == 0:
        print(f"      WARNING: {config_name} has no test data — skipping")
        return None

    preprocessor = build_preprocessor(num_cols, mi_cols, cat_cols)
    models = get_baseline_models()
    config_results = {}

    for model_name, (model_obj, params) in models.items():
        pipeline = build_pipeline(preprocessor, model_obj)

        with mlflow.start_run(run_name=f"{sensor_type}_{config_name}_{model_name}"):
            mlflow.log_param("sensor_type", sensor_type)
            mlflow.log_param("configuration", config_name)
            mlflow.log_param("approach", "per_config_standalone")
            mlflow.log_param("split_method", "FA_grouped_time_based")
            mlflow.log_param("train_substrates", int(train_mask.sum()))
            mlflow.log_param("test_substrates", int(test_mask.sum()))
            mlflow.log_param("train_FAs", int(n_train_fa))
            mlflow.log_param("test_FAs", int(n_test_fa))
            for k, v in params.items():
                mlflow.log_param(k, v)
            log_dvc_data_version("full_data.csv")

            pipeline.fit(X_train, y_train)
            pred_train = pipeline.predict(X_train)
            pred_test = pipeline.predict(X_test)

            train_m = compute_metrics(y_train, pred_train)
            test_m = compute_metrics(y_test, pred_test)

            for prefix, m in [("train", train_m), ("test", test_m)]:
                for k, v in m.items():
                    mlflow.log_metric(f"{prefix}_{k}", v)

            # MLflow 3.x validates the model name and forbids '.', '/', ':', '%', '"', "'".
            # Config names contain dots (e.g. 1.2005.10S), so sanitize before logging.
            safe_model_name = f"{config_name}_{model_name}".replace(".", "_")
            mlflow.sklearn.log_model(pipeline, name=safe_model_name, serialization_format="pickle")

            config_results[model_name] = {"train": train_m, "test": test_m}

    return config_results


def load_pooled_metrics(out_dir, sensor_type):
    """Load per-config metrics from the pooled model (Step 05a) for comparison."""
    comparison = {}
    for model_name in ["Ridge", "RandomForest"]:
        path = os.path.join(out_dir, f"{sensor_type}_{model_name}_config_metrics.csv")
        if os.path.exists(path):
            df = pd.read_csv(path)
            name_col = [c for c in df.columns if c in ("configuration", "config", "sensor_group")][0]
            for _, row in df.iterrows():
                key = (str(row[name_col]), model_name)
                comparison[key] = {
                    "pooled_mae": row["mae_pct"],
                    "pooled_f01": row["pred_yield_F01"],
                }
    return comparison


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", default="Outputs/by_type")
    ap.add_argument("--out-dir", default="Outputs/models")
    ap.add_argument("--min-train-fa", type=int, default=MIN_TRAIN_FA)
    ap.add_argument("--min-test-fa", type=int, default=MIN_TEST_FA)
    args = ap.parse_args()
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    all_comparisons = []

    for sensor_type in SENSOR_TYPES:
        feat_path = os.path.join(args.feat_dir, f"{sensor_type}_features.csv")
        if not os.path.exists(feat_path):
            continue

        print(f"\n{'='*70}")
        print(f"SENSOR TYPE: {sensor_type}")
        print(f"{'='*70}")

        df = load_type_with_split(args.feat_dir, sensor_type)
        viability = find_viable_configs(df, args.min_train_fa, args.min_test_fa)

        print(f"\n  Configuration viability (min {args.min_train_fa} train FAs, {args.min_test_fa} test FAs):")
        print(f"  {'config':18s} {'train_fa':>9s} {'test_fa':>8s} {'train_sub':>10s} {'test_sub':>9s}  verdict")
        for _, row in viability.iterrows():
            v = "STANDALONE" if row["viable"] else "pooled-only"
            print(f"  {str(row['config']):18s} {int(row['train_fa']):9d} {int(row['test_fa']):8d} "
                  f"{int(row['train_subs']):10d} {int(row['test_subs']):9d}  {v}")

        viable = viability[viability["viable"]]
        not_viable = viability[~viability["viable"]]

        if len(viable) == 0:
            print(f"\n  No viable standalone configs for {sensor_type}. All use pooled model.")
            continue

        print(f"\n  Training standalone models for {len(viable)} viable config(s)...")

        # MLflow experiment for standalone configs of this type
        configure_mlflow(f"JUMO_{sensor_type}_per_config_standalone")

        # Load pooled results for comparison
        pooled_metrics = load_pooled_metrics(out_dir, sensor_type)

        for _, cfg_row in viable.iterrows():
            config_name = cfg_row["config"]
            print(f"\n    --- {config_name} ---")
            print(f"        train: {int(cfg_row['train_subs'])} subs / {int(cfg_row['train_fa'])} FAs")
            print(f"        test:  {int(cfg_row['test_subs'])} subs / {int(cfg_row['test_fa'])} FAs")

            result = train_single_config(df, config_name, sensor_type, out_dir)
            if result is None:
                continue

            # Print comparison
            for model_name, metrics in result.items():
                t = metrics["test"]
                pooled = pooled_metrics.get((config_name, model_name), {})
                pooled_mae = pooled.get("pooled_mae", "n/a")
                pooled_f01 = pooled.get("pooled_f01", "n/a")
                print(f"        {model_name}:")
                print(f"          standalone: MAE={t['mae_pct']:.5f}%  F0.1={t['pred_yield_F01']:.1f}%")
                print(f"          pooled:     MAE={pooled_mae}%  F0.1={pooled_f01}%")
                better = "standalone" if isinstance(pooled_mae, float) and t["mae_pct"] < pooled_mae else "pooled"
                print(f"          -> {better} wins on MAE")

                all_comparisons.append({
                    "sensor_type": sensor_type,
                    "config": config_name,
                    "model": model_name,
                    "standalone_mae": t["mae_pct"],
                    "standalone_f01": t["pred_yield_F01"],
                    "pooled_mae": pooled_mae,
                    "pooled_f01": pooled_f01,
                })

        print(f"\n  Not-viable configs ({len(not_viable)} — use pooled model, documented):")
        for _, row in not_viable.iterrows():
            print(f"    {str(row['config']):18s}  train_fa={int(row['train_fa'])}  test_fa={int(row['test_fa'])}")

    # Final comparison table
    if all_comparisons:
        print(f"\n{'='*70}")
        print("COMPARISON: STANDALONE vs POOLED (test set)")
        print(f"{'='*70}")
        comp_df = pd.DataFrame(all_comparisons)
        print(f"{'Type':6s} {'Config':18s} {'Model':15s} {'Standalone MAE%':>16s} {'Pooled MAE%':>12s} {'Winner':>10s}")
        for _, r in comp_df.iterrows():
            pm = r["pooled_mae"]
            winner = "standalone" if isinstance(pm, float) and r["standalone_mae"] < pm else "pooled"
            print(f"{r['sensor_type']:6s} {str(r['config']):18s} {r['model']:15s} "
                  f"{r['standalone_mae']:16.5f} {str(pm):>12s} {winner:>10s}")

        comp_df.to_csv(f"{out_dir}/standalone_vs_pooled.csv", index=False)
        print(f"\nwrote: {out_dir}/standalone_vs_pooled.csv")
    else:
        print("\nNo standalone models trained (no viable configs found).")

    print("Check MLflow UI for per-config run details.")


if __name__ == "__main__":
    main()