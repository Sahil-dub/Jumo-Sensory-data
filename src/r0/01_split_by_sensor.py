"""STEP 01 - split full_data.csv into the four per-sensor datasets. NO columns are dropped.
"""
import argparse, os
import pandas as pd
from r0_common import clean

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", default="full_data.csv")
    ap.add_argument("--out-dir", default="Outputs/r0")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    df = pd.read_csv(a.full, dtype=str, keep_default_na=False, low_memory=False)
    df = df[clean(df["sub_substrat_id"]).notna()].copy()          # real substrates only
    fam = clean(df["tn_sensortyp"]).astype(str).str.split().str[0]
    df["family"] = fam
    print(f"STEP 01: {len(df)} substrates from full_data.csv")
    for f in ["PCA", "PCS", "PCKL", "PCF"]:
        d = df[df.family == f]
        d.to_csv(f"{a.out_dir}/sensor_{f}.csv", index=False)
        print(f"  {f:5s}: {len(d):6d} substrates x {d.shape[1]} cols  (no columns dropped)")

if __name__ == "__main__":
    main()