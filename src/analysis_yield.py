"""
analysis_yield.py - measured resistance yield at Selektion (the production KPI).

Run:
  python src/analysis_yield.py --feat-dir Outputs/by_type --out-dir Outputs/models
  python src/analysis_yield.py --no-mlflow
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse, json
import numpy as np
import pandas as pd

from jumo_utils import num

SENSOR_TYPES = ["PCA", "PCS", "PCKL"]
BANDS = [("F0.1", 0.1), ("F0.15", 0.15), ("F0.3", 0.3)]


def yields(dev):
    a = dev.abs()
    return {name: round(float((a <= lim).mean()) * 100, 2) for name, lim in BANDS}


def run_type(T, feat_dir, out_dir):
    f = pd.read_csv(os.path.join(feat_dir, f"{T}_features.csv"), dtype=str, keep_default_na=False)
    s = pd.read_csv(os.path.join(feat_dir, f"{T}_split_index.csv"), dtype=str, keep_default_na=False)
    f = f.merge(s.rename(columns={"fa": "fa_fa"})[["fa_fa", "split"]], on="fa_fa", how="left")
    f.loc[f["split"].isna() | (f["split"] == ""), "split"] = "train"
    f["dev"] = num(f["final_pct_dev"])
    e = f[(f["train_eligible"].astype(str) == "True") & f["dev"].notna()].copy()
    if len(e) == 0:
        print(f"\n{T}: no eligible rows - skipping.")
        return None

    overall = {"train_era": yields(e[e["split"] == "train"]["dev"]) if (e["split"] == "train").any() else None,
               "test_era": yields(e[e["split"] == "test"]["dev"]) if (e["split"] == "test").any() else None,
               "overall": yields(e["dev"]), "n": int(len(e))}
    print(f"\n=== {T} (n={len(e)}) measured yield at Selektion ===")
    for k in ["train_era", "test_era", "overall"]:
        if overall[k]:
            print(f"  {k:9s} " + "  ".join(f"{b}={overall[k][b]:5.1f}%" for b, _ in BANDS))

    rows = []
    for g, d in e.groupby("sensor_group"):
        y = yields(d["dev"])
        te = d[d["split"] == "test"]
        y_te = yields(te["dev"]) if len(te) else {b: None for b, _ in BANDS}
        rows.append({"sensor_group": g, "n_substrates": int(len(d)),
                     "n_orders": int(d["fa_fa"].nunique()),
                     "yield_F01_pct": y["F0.1"], "yield_F015_pct": y["F0.15"],
                     "yield_F03_pct": y["F0.3"],
                     "n_test": int(len(te)), "test_yield_F01_pct": y_te["F0.1"]})
    cfg = pd.DataFrame(sorted(rows, key=lambda r: r["yield_F01_pct"]))
    path = os.path.join(out_dir, f"{T}_yield_by_config.csv")
    cfg.to_csv(path, index=False)
    low = cfg[(cfg["n_substrates"] >= 50) & (cfg["yield_F01_pct"] < 99)]
    if len(low):
        print("  low-yield configs (>=50 substrates, F0.1 < 99%):")
        for _, r in low.iterrows():
            print(f"    {r['sensor_group']:12s} n={r['n_substrates']:5d}  F0.1={r['yield_F01_pct']:.1f}%")
    return {"overall": overall, "yield_by_config_csv": os.path.basename(path),
            "low_yield_configs": low["sensor_group"].tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", default="Outputs/by_type")
    ap.add_argument("--out-dir", default="Outputs/models")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    summary = {}
    for T in SENSOR_TYPES:
        if os.path.exists(os.path.join(args.feat_dir, f"{T}_features.csv")):
            r = run_type(T, args.feat_dir, args.out_dir)
            if r:
                summary[T] = r
    with open(os.path.join(args.out_dir, "yield_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nwrote: {os.path.join(args.out_dir, 'yield_summary.json')}")

    if not args.no_mlflow:
        try:
            import mlflow
            from mlops_utils import configure_mlflow, log_dvc_data_version
            configure_mlflow("JUMO_yield_analysis")
            with mlflow.start_run(run_name="measured_yield_selektion"):
                log_dvc_data_version("full_data.csv")
                for T, r in summary.items():
                    for band, _ in BANDS:
                        key = band.replace(".", "")
                        mlflow.log_metric(f"{T}_overall_{key}", r["overall"]["overall"][band])
                        if r["overall"]["test_era"]:
                            mlflow.log_metric(f"{T}_test_{key}", r["overall"]["test_era"][band])
                    mlflow.log_artifact(os.path.join(args.out_dir, r["yield_by_config_csv"]))
        except Exception as ex:
            print(f"(mlflow unavailable: {ex})")


if __name__ == "__main__":
    main()