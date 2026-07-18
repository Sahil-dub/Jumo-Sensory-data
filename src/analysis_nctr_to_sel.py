"""
analysis_nctr_to_sel.py - explicit test of the "model just NCTr -> Sel".

Run:
  python src/analysis_nctr_to_sel.py --feat-dir Outputs/by_type --out-dir Outputs/models
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse, json, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from jumo_utils import num

warnings.filterwarnings("ignore")
SENSOR_TYPES = ["PCA", "PCS", "PCKL"]


def run_type(T, feat_dir, out_dir):
    f = pd.read_csv(os.path.join(feat_dir, f"{T}_features.csv"), dtype=str, keep_default_na=False)
    s = pd.read_csv(os.path.join(feat_dir, f"{T}_split_index.csv"), dtype=str, keep_default_na=False)
    f = f.merge(s.rename(columns={"fa": "fa_fa"})[["fa_fa", "split"]], on="fa_fa", how="left")
    f.loc[f["split"].isna() | (f["split"] == ""), "split"] = "train"
    f["nctr"] = num(f["target_nctr"]); f["dev"] = num(f["final_pct_dev"])
    e = f[(f["train_eligible"].astype(str) == "True") & f["nctr"].notna() & f["dev"].notna()].copy()
    tr, te = e[e["split"] == "train"], e[e["split"] == "test"]
    if len(tr) < 30 or len(te) < 20:
        print(f"\n{T}: too few rows ({len(tr)}/{len(te)}) - skipping.")
        return None

    r_global = float(np.corrcoef(e["nctr"], e["dev"])[0, 1])
    wc = []
    for g, sub in e.groupby("sensor_group"):
        if len(sub) >= 30 and sub["nctr"].std() > 0:
            wc.append(float(np.corrcoef(sub["nctr"], sub["dev"])[0, 1]))
    r_within = float(np.mean(wc)) if wc else float("nan")

    yte = te["dev"].values
    base = float(np.mean(np.abs(yte - tr["dev"].mean())))
    results = {"corr_global": round(r_global, 3),
               "corr_within_config_mean": round(r_within, 3),
               "n_configs_with_corr": len(wc), "naive_mae": round(base, 5)}
    print(f"\n=== {T} : NCTr -> Selection outcome ===")
    print(f"  corr(NCTr, final_pct_dev): global={r_global:+.3f}  within-config mean={r_within:+.3f} ({len(wc)} configs)")
    print(f"  naive-mean test MAE: {base:.5f}")
    for label, cols in [("NCTr only", ["nctr"]), ("NCTr + config", ["nctr", "sensor_group"])]:
        numc = ["nctr"]; catc = [c for c in cols if c == "sensor_group"]
        pre = ColumnTransformer([("n", StandardScaler(), numc)] +
                                ([("c", OneHotEncoder(handle_unknown="ignore"), catc)] if catc else []))
        pipe = Pipeline([("p", pre), ("m", Ridge(alpha=10))])
        pipe.fit(tr[cols], tr["dev"].values)
        mae = float(np.mean(np.abs(yte - pipe.predict(te[cols]))))
        beats = mae < base
        print(f"  model [{label:13s}] test MAE={mae:.5f}  [{'BEATS naive' if beats else 'worse than naive'}]")
        results[f"mae_{label.replace(' ', '_').replace('+', 'plus')}"] = round(mae, 5)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", default="Outputs/by_type")
    ap.add_argument("--out-dir", default="Outputs/models")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    summary = {}
    for T in SENSOR_TYPES:
        if os.path.exists(os.path.join(args.feat_dir, f"{T}_features.csv")):
            r = run_type(T, args.feat_dir, args.out_dir)
            if r:
                summary[T] = r
    with open(os.path.join(args.out_dir, "nctr_to_sel_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nwrote: {os.path.join(args.out_dir, 'nctr_to_sel_summary.json')}")


if __name__ == "__main__":
    main()