"""STEP 06 - validation and integrity assertions. Run this before believing anything above.
"""
import argparse, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

BANNED_FOR = {"PCS": ["DS1_", "ds1_"], "PCF": ["DS1_", "ds1_"]}
BANNED_ALL = ["DS2_", "GS_", "_FT_", "R0_N_AVG", "R0_KEL_N_AVG", "R20"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="Outputs/r0")
    a = ap.parse_args()
    print("STEP 06 - validation")
    ok = True
    # A. leakage
    for fam in ["PCA", "PCS", "PCKL", "PCF"]:
        p = f"{a.in_dir}/shift_{fam}.csv"
        if not os.path.exists(p):
            continue
        feats = pd.read_csv(p, nrows=1).feature_spec.iloc[0].split(",")
        bad = [f for f in feats if any(b.lower() in f.lower() for b in BANNED_ALL)]
        bad += [f for f in feats if any(b.lower() in f.lower() for b in BANNED_FOR.get(fam, []))]
        status = "PASS" if not bad else f"FAIL {bad}"
        ok &= not bad
        print(f"  A. leakage {fam:5s}: {status}  (features: {len(feats)})")
    # C. baselines
    S = pd.read_csv(f"{a.in_dir}/nc_star_summary.csv")
    m = S.dropna(subset=["yield_nc_star"])
    print(f"\n  C. modelled cells: {len(m)} | NC* beats operator in "
          f"{(m.gain_vs_operator_pp > 0).sum()}/{len(m)} | beats NC=0 in "
          f"{(m.gain_vs_nc0_pp > 0).sum()}/{len(m)}")
    print(f"     mean expected yield  NC*={m.yield_nc_star.mean():.3f}  "
          f"operator={m.yield_operator.mean():.3f}  NC=0={m.yield_nc0.mean():.3f}")
    # D. mechanism
    print("\n  D. mechanism corr(NC, ft_dev) per cell:")
    for fam in ["PCA", "PCS"]:
        d = pd.read_csv(f"{a.in_dir}/shift_{fam}.csv")
        for (nom, rule), c in d.groupby(["nominal", "rule"]):
            if len(c) >= 15:
                print(f"     {fam} @ {int(nom):4d} {rule:6s} n={len(c):3d} "
                      f"corr={c.nc.corr(c.ft_dev):+.3f} slope={np.polyfit(c.nc, c.ft_dev, 1)[0]:+.3f}")
    print("\n  VERDICT:", "integrity checks PASS" if ok else "LEAKAGE DETECTED - do not use")


if __name__ == "__main__":
    main()