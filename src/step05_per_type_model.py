"""
Step 05a - train baseline forward models PER SENSOR TYPE (pooled within type).

For each sensor type (PCA, PCS, PCKL):
  - Load that type's feature file and split index
  - Train Ridge + Random Forest with sensor_group (configuration) as a feature
  - Evaluate overall AND per-configuration on the locked FA-grouped test split
  - Log everything to MLflow (one experiment per type, one run per model)

Run:  python step05_per_type_model.py --feat-dir Outputs/by_type --out-dir Outputs/models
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
    BASELINE_EXCLUDED, BOOKKEEPING, TARGET,
    filter_to_available, build_preprocessor, build_pipeline,
    get_baseline_models, compute_metrics, metrics_by_group,
)

SENSOR_TYPES = ["PCA", "PCS", "PCKL"]


def load_single_type(feat_dir, sensor_type):
    """Load one type's feature file + split index, merge split assignment."""
    feat_path = os.path.join(feat_dir, f"{sensor_type}_features.csv")
    split_path = os.path.join(feat_dir, f"{sensor_type}_split_index.csv")
    f = pd.read_csv(feat_path, dtype=str, keep_default_na=False)
    s = pd.read_csv(split_path, dtype=str, keep_default_na=False)
    f = f.merge(s.rename(columns={"fa": "fa_fa"})[["fa_fa", "split"]], on="fa_fa", how="left")
    f.loc[f["split"].isna() | (f["split"] == ""), "split"] = "train"
    return f


def prepare_xy(df, numeric_cols, missing_cols, categorical_cols):
    """Convert columns to proper types, filter to eligible rows, return X/y/split/meta."""
    df = df.copy()
    df["_target"] = num(df[TARGET])
    for c in numeric_cols + missing_cols:
        df[c] = num(df[c])
    eligible = df[
        (df["train_eligible"].astype(str) == "True") &
        df["_target"].notna()
    ].copy()
    X = eligible[numeric_cols + missing_cols + categorical_cols]
    y = eligible["_target"].values
    split = eligible["split"].values
    meta = eligible[["fa_fa", "sensor_group"]].copy()
    return X, y, split, meta


def train_and_evaluate(sensor_type, feat_dir, out_dir):
    """Full train-evaluate-log cycle for one sensor type."""
    print(f"\n{'='*70}")
    print(f"SENSOR TYPE: {sensor_type}")
    print(f"{'='*70}")

    # load
    df = load_single_type(feat_dir, sensor_type)
    available = set(df.columns)
    print(f"  rows: {len(df)}")

    # Note: sensor_type is NOT a feature here (it's constant within one type's file)
    # sensor_group IS a feature (configuration-level patterns)
    cat_cols_for_type = [c for c in CATEGORICAL_FEATURES if c != "sensor_type"]
    num_cols = filter_to_available(NUMERIC_FEATURES, available)
    mi_cols = filter_to_available(MISSING_INDICATORS, available)
    cat_cols = filter_to_available(cat_cols_for_type, available)
    print(f"  features: {len(num_cols)} numeric + {len(mi_cols)} missing-ind + {len(cat_cols)} categorical")

    # prepare
    X, y, split, meta = prepare_xy(df, num_cols, mi_cols, cat_cols)
    train_mask = split == "train"
    test_mask = split == "test"
    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    meta_test = meta[test_mask].reset_index(drop=True)
    meta_train = meta[train_mask].reset_index(drop=True)

    n_train_fa = clean(meta_train["fa_fa"]).nunique()
    n_test_fa = clean(meta_test["fa_fa"]).nunique()
    print(f"  train: {len(X_train)} substrates in {n_train_fa} orders")
    print(f"  test:  {len(X_test)} substrates in {n_test_fa} orders")

    if len(X_test) == 0:
        print(f"  WARNING: no test data for {sensor_type} — skipping evaluation.")
        return {}

    # preprocessor
    preprocessor = build_preprocessor(num_cols, mi_cols, cat_cols)

    # one MLflow experiment per sensor type
    configure_mlflow(f"JUMO_{sensor_type}_forward_model")
    models = get_baseline_models()
    type_results = {}

    for model_name, (model_obj, params) in models.items():
        print(f"\n  --- {model_name} ---")
        pipeline = build_pipeline(preprocessor, model_obj)

        with mlflow.start_run(run_name=f"{sensor_type}_{model_name}"):
            # log params
            mlflow.log_param("sensor_type", sensor_type)
            mlflow.log_param("approach", "per_type_pooled")
            mlflow.log_param("split_method", "FA_grouped_time_based")
            mlflow.log_param("train_substrates", len(X_train))
            mlflow.log_param("test_substrates", len(X_test))
            mlflow.log_param("train_FAs", n_train_fa)
            mlflow.log_param("test_FAs", n_test_fa)
            mlflow.log_param("n_configurations", clean(meta["sensor_group"]).nunique())
            for k, v in params.items():
                mlflow.log_param(k, v)
            log_dvc_data_version("full_data.csv")

            # fit
            pipeline.fit(X_train, y_train)
            pred_train = pipeline.predict(X_train)
            pred_test = pipeline.predict(X_test)

            # overall metrics
            train_m = compute_metrics(y_train, pred_train)
            test_m = compute_metrics(y_test, pred_test)
            print(f"    TRAIN: MAE={train_m['mae_pct']:.5f}%  RMSE={train_m['rmse_pct']:.5f}%  F0.1={train_m['pred_yield_F01']:.1f}%")
            print(f"    TEST:  MAE={test_m['mae_pct']:.5f}%  RMSE={test_m['rmse_pct']:.5f}%  F0.1={test_m['pred_yield_F01']:.1f}%")

            # log metrics
            for prefix, m in [("train", train_m), ("test", test_m)]:
                for k, v in m.items():
                    mlflow.log_metric(f"{prefix}_{k}", v)

            # per-configuration breakdown (test set)
            config_metrics = metrics_by_group(
                y_test, pred_test,
                meta_test["sensor_group"], "configuration"
            )
            config_metrics = config_metrics.sort_values("n_test", ascending=False)
            print(f"\n    Per configuration (test set):")
            print(f"    {'configuration':18s} {'MAE%':>8s} {'RMSE%':>8s} {'F0.1%':>8s} {'n_test':>7s}")
            for _, row in config_metrics.iterrows():
                print(f"    {str(row['configuration']):18s} {row['mae_pct']:8.5f} {row['rmse_pct']:8.5f} {row['pred_yield_F01']:8.1f} {int(row['n_test']):7d}")

            # save and log artifacts
            os.makedirs(out_dir, exist_ok=True)
            cfg_path = f"{out_dir}/{sensor_type}_{model_name}_config_metrics.csv"
            config_metrics.to_csv(cfg_path, index=False)
            mlflow.log_artifact(cfg_path)
            mlflow.sklearn.log_model(pipeline, f"{sensor_type}_{model_name}_pipeline", serialization_format="pickle")

            type_results[model_name] = {"train": train_m, "test": test_m}

    return type_results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", default="Outputs/by_type")
    ap.add_argument("--out-dir", default="Outputs/models")
    args = ap.parse_args()
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    all_results = {}
    for sensor_type in SENSOR_TYPES:
        feat_path = os.path.join(args.feat_dir, f"{sensor_type}_features.csv")
        if not os.path.exists(feat_path):
            print(f"\n  {sensor_type}: feature file not found, skipping.")
            continue
        result = train_and_evaluate(sensor_type, args.feat_dir, out_dir)
        all_results[sensor_type] = result

    # final comparison
    print(f"\n{'='*70}")
    print("SUMMARY: PER-TYPE POOLED MODELS (test set)")
    print(f"{'='*70}")
    print(f"{'Type':6s} {'Model':15s} {'MAE%':>10s} {'RMSE%':>10s} {'F0.1%':>10s} {'F0.3%':>10s}")
    for stype, models in all_results.items():
        for mname, r in models.items():
            t = r["test"]
            print(f"{stype:6s} {mname:15s} {t['mae_pct']:10.5f} {t['rmse_pct']:10.5f} "
                  f"{t['pred_yield_F01']:10.1f} {t['pred_yield_F03']:10.1f}")

    with open(f"{out_dir}/per_type_summary.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nwrote: {out_dir}/per_type_summary.json")
    print("Check MLflow UI for full details per type.")


if __name__ == "__main__":
    main()
