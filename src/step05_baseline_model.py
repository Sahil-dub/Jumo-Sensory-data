"""
Step 05 - train baseline forward models (Ridge + Random Forest) on pooled data.

Pipeline:  features_PCA/PCS/PCKL -> [THIS STEP] -> evaluation + MLflow logging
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


def load_and_pool(feat_dir, groups=("PCA", "PCS", "PCKL")):
    """Load per-group feature files and split indices, pool into one DataFrame."""
    frames, splits = [], []
    for g in groups:
        feat_path = os.path.join(feat_dir, f"{g}_features.csv")
        split_path = os.path.join(feat_dir, f"{g}_split_index.csv")
        if not os.path.exists(feat_path):
            print(f"  WARNING: {feat_path} not found, skipping {g}")
            continue
        f = pd.read_csv(feat_path, dtype=str, keep_default_na=False)
        f["sensor_type"] = g    # add back since it was constant within each file
        frames.append(f)
        s = pd.read_csv(split_path, dtype=str, keep_default_na=False)
        splits.append(s)
        print(f"  loaded {g}: {len(f)} rows")

    pooled = pd.concat(frames, ignore_index=True)
    split_all = pd.concat(splits, ignore_index=True)

    # merge split assignment onto the pooled data
    pooled = pooled.merge(
        split_all.rename(columns={"fa": "fa_fa"})[["fa_fa", "split"]],
        on="fa_fa", how="left"
    )
    pooled.loc[pooled["split"].isna() | (pooled["split"] == ""), "split"] = "train"
    return pooled


def prepare_xy(pooled, numeric_cols, missing_cols, categorical_cols):
    """Convert string columns to appropriate types and split into X, y, metadata."""
    # target
    pooled["_target"] = num(pooled[TARGET])

    # numeric: convert to float
    for c in numeric_cols + missing_cols:
        pooled[c] = num(pooled[c])

    # filter: train-eligible rows with a valid target
    eligible = pooled[
        (pooled["train_eligible"].astype(str) == "True") &
        pooled["_target"].notna()
    ].copy()

    X = eligible[numeric_cols + missing_cols + categorical_cols]
    y = eligible["_target"].values
    split = eligible["split"].values
    meta = eligible[["fa_fa", "sensor_type", "sensor_group"]].copy()
    return X, y, split, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", default="Outputs/by_type")
    ap.add_argument("--out-dir", default="Outputs/models")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Load and pool
    print("Loading and pooling feature files...")
    pooled = load_and_pool(args.feat_dir)
    available = set(pooled.columns)
    print(f"  pooled: {len(pooled)} rows")

    # 2. Filter column lists to what actually exists in the pooled data
    num_cols = filter_to_available(NUMERIC_FEATURES, available)
    mi_cols  = filter_to_available(MISSING_INDICATORS, available)
    cat_cols = filter_to_available(CATEGORICAL_FEATURES, available)
    print(f"  numeric features: {len(num_cols)}")
    print(f"  missing indicators: {len(mi_cols)}")
    print(f"  categorical features: {len(cat_cols)}")
    print(f"  baseline-excluded (documented): {len(BASELINE_EXCLUDED)}")

    # 3. Prepare X, y, split
    X, y, split, meta = prepare_xy(pooled, num_cols, mi_cols, cat_cols)
    train_mask = split == "train"
    test_mask = split == "test"
    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    meta_test = meta[test_mask].reset_index(drop=True)
    print(f"\n  train: {len(X_train)} rows ({len(X_train.drop_duplicates(subset=['fa_fa'] if 'fa_fa' in X_train.columns else []))} unique)"
          if "fa_fa" in X_train.columns else f"\n  train: {len(X_train)} rows")
    print(f"  test:  {len(X_test)} rows")

    # 4. Build preprocessor (fitted on train only - no leakage)
    preprocessor = build_preprocessor(num_cols, mi_cols, cat_cols)

    # 5. Train and evaluate each baseline model
    models = get_baseline_models()
    configure_mlflow("JUMO_forward_model_baseline")
    all_results = {}

    for model_name, (model_obj, params) in models.items():
        print(f"\n{'='*60}")
        print(f"Training: {model_name}")
        print(f"{'='*60}")

        pipeline = build_pipeline(preprocessor, model_obj)

        with mlflow.start_run(run_name=f"baseline_{model_name}"):
            # log params
            mlflow.log_param("split_method", "FA_grouped_time_based")
            mlflow.log_param("train_rows", len(X_train))
            mlflow.log_param("test_rows", len(X_test))
            mlflow.log_param("n_numeric_features", len(num_cols))
            mlflow.log_param("n_categorical_features", len(cat_cols))
            mlflow.log_param("n_missing_indicators", len(mi_cols))
            for k, v in params.items():
                mlflow.log_param(k, v)

            # log DVC data version
            log_dvc_data_version("full_data.csv")

            # fit
            pipeline.fit(X_train, y_train)

            # predict
            y_pred_train = pipeline.predict(X_train)
            y_pred_test = pipeline.predict(X_test)

            # overall metrics
            train_metrics = compute_metrics(y_train, y_pred_train)
            test_metrics = compute_metrics(y_test, y_pred_test)

            print(f"\n  TRAIN: MAE={train_metrics['mae_pct']:.5f}%  "
                  f"RMSE={train_metrics['rmse_pct']:.5f}%  "
                  f"F0.1 yield={train_metrics['pred_yield_F01']:.1f}%")
            print(f"  TEST:  MAE={test_metrics['mae_pct']:.5f}%  "
                  f"RMSE={test_metrics['rmse_pct']:.5f}%  "
                  f"F0.1 yield={test_metrics['pred_yield_F01']:.1f}%")

            # log metrics
            for prefix, m in [("train", train_metrics), ("test", test_metrics)]:
                for k, v in m.items():
                    mlflow.log_metric(f"{prefix}_{k}", v)

            # per-type breakdown
            print(f"\n  Per sensor type (test set):")
            type_metrics = metrics_by_group(
                y_test, y_pred_test,
                meta_test["sensor_type"], "sensor_type"
            )
            print(type_metrics.to_string(index=False))

            # per-configuration breakdown
            print(f"\n  Per configuration (test set, top 15 by n_test):")
            config_metrics = metrics_by_group(
                y_test, y_pred_test,
                meta_test["sensor_group"], "sensor_group"
            )
            config_metrics = config_metrics.sort_values("n_test", ascending=False)
            print(config_metrics.head(15).to_string(index=False))

            # log breakdowns as artifacts
            type_metrics.to_csv(f"{args.out_dir}/{model_name}_type_metrics.csv", index=False)
            config_metrics.to_csv(f"{args.out_dir}/{model_name}_config_metrics.csv", index=False)
            mlflow.log_artifact(f"{args.out_dir}/{model_name}_type_metrics.csv")
            mlflow.log_artifact(f"{args.out_dir}/{model_name}_config_metrics.csv")

            # save the pipeline (model + preprocessing)
            mlflow.sklearn.log_model(pipeline, f"{model_name}_pipeline")

            all_results[model_name] = {
                "train": train_metrics,
                "test": test_metrics,
            }

    # 6. Summary comparison
    print(f"\n{'='*60}")
    print("BASELINE COMPARISON (test set)")
    print(f"{'='*60}")
    print(f"{'Model':20s} {'MAE%':>10s} {'RMSE%':>10s} {'F0.1%':>10s} {'F0.3%':>10s}")
    for name, r in all_results.items():
        t = r["test"]
        print(f"{name:20s} {t['mae_pct']:10.5f} {t['rmse_pct']:10.5f} "
              f"{t['pred_yield_F01']:10.1f} {t['pred_yield_F03']:10.1f}")

    # 7. Save summary
    with open(f"{args.out_dir}/baseline_summary.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nwrote: {args.out_dir}/baseline_summary.json")
    print("Check MLflow UI at http://localhost:5000 for full run details.")


if __name__ == "__main__":
    main()
