"""
test_nt_switch.py - verify the NT / first-NC target rule.

"""
import argparse
import numpy as np
import pandas as pd

TYPES = ["PCA", "PCS", "PCKL"]


def num(s):
    return pd.to_numeric(s, errors="coerce")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="Outputs/modeling_table_flagged.csv")
    args = ap.parse_args()

    cols = ["sensor_type", "target_nctr", "nominalvaluecorrection", "nt_nominalvaluecorrection"]
    df = pd.read_csv(args.table, dtype=str, keep_default_na=False,
                     usecols=lambda c: c in cols)
    for c in ["target_nctr", "nominalvaluecorrection", "nt_nominalvaluecorrection"]:
        df[c] = num(df[c])

    hard_fail = 0
    for T in TYPES:
        d = df[df.sensor_type == T].copy()
        d = d[d.target_nctr.notna()]
        if len(d) == 0:
            print(f"\n{T}: no rows - skipping.")
            continue
        has_nt = d.nt_nominalvaluecorrection.notna()

        t1_ok = bool(np.isclose(d[has_nt].target_nctr,
                                d[has_nt].nt_nominalvaluecorrection).all()) if has_nt.any() else True
        nc_only = d[~has_nt & d.nominalvaluecorrection.notna()]
        t2_ok = bool(np.isclose(nc_only.target_nctr, nc_only.nominalvaluecorrection).all()) if len(nc_only) else True
        # T3: the real bug - target used coarse NC while an NT existed
        bug = int((has_nt
                   & np.isclose(d.target_nctr, d.nominalvaluecorrection)
                   & ~np.isclose(d.target_nctr, d.nt_nominalvaluecorrection)).sum())

        print(f"\n=== {T} (n={len(d)}) ===")
        print(f"  NT-sensors: {int(has_nt.sum())} | NC-only: {int((~has_nt).sum())}")
        print(f"  T1 target==NT where NT exists:      [{'PASS' if t1_ok else 'FAIL'}]")
        print(f"  T2 target==NC where no NT:          [{'PASS' if t2_ok else 'FAIL'}]")
        print(f"  T3 coarse-NC-used-despite-NT count: {bug}  [{'PASS' if bug == 0 else 'FAIL'}]")
        hard_fail += (not t1_ok) + (not t2_ok) + (bug != 0)

        if has_nt.any() and (~has_nt).any():
            nt_mean = d[has_nt].target_nctr.mean()
            nc_mean = d[~has_nt].target_nctr.mean()
            ratio = abs(nc_mean) / max(abs(nt_mean), 1e-9)
            note = "MIXED SCALES (expected for PCKL; supports its fixed-value treatment)" if ratio > 3 or ratio < 0.33 else "comparable scales"
            print(f"  T4 scale: NT mean={nt_mean:+.4f}, NC-only mean={nc_mean:+.4f}  -> {note}")

    print(f"\n=========== DONE. Hard failures: {hard_fail} ===========")


if __name__ == "__main__":
    main()