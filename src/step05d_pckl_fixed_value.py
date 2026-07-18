"""
step05d_pckl_fixed_value.py - PCKL: fixed-value NCTr approach + MLOps training trigger.

Run:
  python src/step05d_pckl_fixed_value.py --feat-dir Outputs/by_type --out-dir Outputs/models
  python src/step05d_pckl_fixed_value.py --no-mlflow
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse, json
import numpy as np
import pandas as pd

from jumo_utils import num

SENSOR_TYPE = "PCKL"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", default="Outputs/by_type")
    ap.add_argument("--out-dir", default="Outputs/models")
    ap.add_argument("--min-orders", type=int, default=15)
    ap.add_argument("--min-substrates", type=int, default=300)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    f = pd.read_csv(os.path.join(args.feat_dir, f"{SENSOR_TYPE}_features.csv"),
                    dtype=str, keep_default_na=False)
    s = pd.read_csv(os.path.join(args.feat_dir, f"{SENSOR_TYPE}_split_index.csv"),
                    dtype=str, keep_default_na=False)
    f = f.merge(s.rename(columns={"fa": "fa_fa"})[["fa_fa", "split"]], on="fa_fa", how="left")
    f.loc[f["split"].isna() | (f["split"] == ""), "split"] = "train"
    f["nctr"] = num(f["target_nctr"])
    e = f[(f["train_eligible"].astype(str) == "True") & f["nctr"].notna()].copy()
    tr, te = e[e["split"] == "train"], e[e["split"] == "test"]

    rows, trigger_rows = [], []
    for g, sub in tr.groupby("sensor_group"):
        fixed = float(sub["nctr"].median())
        n_ord, n_sub = int(sub["fa_fa"].nunique()), int(len(sub))
        ml_ready = (n_ord >= args.min_orders) and (n_sub >= args.min_substrates)
        # validation against held-out test orders of this config (if any)
        tsub = te[te["sensor_group"] == g]
        val = None
        if len(tsub):
            val = float(np.mean(np.abs(tsub["nctr"] - fixed)))
        rows.append({"sensor_group": g, "fixed_nctr": round(fixed, 4),
                     "method": "median of training-era operator NCTr",
                     "train_orders": n_ord, "train_substrates": n_sub,
                     "train_nctr_std": round(float(sub["nctr"].std(ddof=0)), 4),
                     "test_orders": int(tsub["fa_fa"].nunique()),
                     "test_mae_vs_fixed": round(val, 4) if val is not None else None})
        trigger_rows.append({"sensor_group": g, "train_orders": n_ord,
                             "train_substrates": n_sub,
                             "min_orders": args.min_orders,
                             "min_substrates": args.min_substrates,
                             "ml_training_triggered": bool(ml_ready)})

    fixed_df = pd.DataFrame(rows)
    trig_df = pd.DataFrame(trigger_rows)
    fixed_path = os.path.join(args.out_dir, "PCKL_fixed_nctr.csv")
    trig_path = os.path.join(args.out_dir, "PCKL_ml_trigger_status.csv")
    fixed_df.to_csv(fixed_path, index=False)
    trig_df.to_csv(trig_path, index=False)

    print(f"PCKL fixed-value NCTr (method: median of training-era operator NCTr per config)\n")
    print(fixed_df.to_string(index=False))
    print("\nMLOps training trigger status "
          f"(criterion: >= {args.min_orders} orders AND >= {args.min_substrates} substrates):")
    print(trig_df.to_string(index=False))
    any_trig = bool(trig_df["ml_training_triggered"].any())
    print(f"\n=> {'TRIGGER: enough data - run step05c for PCKL' if any_trig else 'No config ML-ready yet: keep fixed values, re-check as data grows'}")

    summary = {"sensor_type": SENSOR_TYPE,
               "method": "per-config median of training-era operator NCTr",
               "trigger_criterion": {"min_orders": args.min_orders,
                                     "min_substrates": args.min_substrates},
               "ml_training_triggered": any_trig,
               "configs": rows}
    with open(os.path.join(args.out_dir, "PCKL_fixed_value_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nwrote: {fixed_path}, {trig_path}, PCKL_fixed_value_summary.json")

    if not args.no_mlflow:
        try:
            import mlflow
            from mlops_utils import configure_mlflow, log_dvc_data_version
            configure_mlflow(f"JUMO_{SENSOR_TYPE}_fixed_value")
            with mlflow.start_run(run_name="PCKL_fixed_nctr"):
                mlflow.log_param("method", "per-config median (training era)")
                mlflow.log_param("min_orders", args.min_orders)
                mlflow.log_param("min_substrates", args.min_substrates)
                log_dvc_data_version("full_data.csv")
                mlflow.log_metric("ml_training_triggered", int(any_trig))
                for r in rows:
                    mlflow.log_metric(f"fixed_nctr_{r['sensor_group'].replace('.','_')}", r["fixed_nctr"])
                    if r["test_mae_vs_fixed"] is not None:
                        mlflow.log_metric(f"test_mae_{r['sensor_group'].replace('.','_')}", r["test_mae_vs_fixed"])
                mlflow.log_artifact(fixed_path)
                mlflow.log_artifact(trig_path)
        except Exception as ex:
            print(f"(mlflow unavailable: {ex})")


if __name__ == "__main__":
    main()