"""
derive_nominal.py - derive the per-configuration nominal target resistance.
Run:
  python src/derive_nominal.py --table Outputs/modeling_table_flagged.csv --out-dir Outputs/models
"""
import argparse
import os
import numpy as np
import pandas as pd

STANDARD_NOMINALS = np.array([100, 500, 1000, 2000])
TOL_PCT = 5.0   # deliberate laser undershoot (~3%) is within this; larger => non-standard


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="Outputs/modeling_table_flagged.csv")
    ap.add_argument("--out-dir", default="Outputs/models")
    ap.add_argument("--tol-pct", type=float, default=TOL_PCT)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.table, dtype=str, keep_default_na=False,
                     usecols=lambda c: c in {"sensor_type", "sensor_group", "laser_r0_ft_mean"})
    df["ft"] = pd.to_numeric(df["laser_r0_ft_mean"], errors="coerce")
    d = df[df["ft"] > 0]

    rows = []
    for (t, g), sub in d.groupby(["sensor_type", "sensor_group"]):
        med = float(sub["ft"].median())
        nom = int(STANDARD_NOMINALS[np.argmin(np.abs(STANDARD_NOMINALS - med))])
        off = abs(med - nom) / nom * 100
        known = off <= args.tol_pct
        rows.append({"sensor_type": t, "sensor_group": g,
                     "nominal_ohm": nom if known else "",
                     "laser_target_ohm": round(med, 1),
                     "target_known": known,
                     "n_substrates": int(len(sub))})

    lut = pd.DataFrame(rows).sort_values(["sensor_type", "sensor_group"])
    out = os.path.join(args.out_dir, "nominal_by_config.csv")
    lut.to_csv(out, index=False)

    known = int(lut["target_known"].sum())
    print(f"derived nominal target for {len(lut)} configurations "
          f"({known} clean, {len(lut) - known} non-standard).")
    ns = lut.loc[~lut["target_known"], "sensor_group"].tolist()
    if ns:
        print(f"  non-standard (show laser target instead): {ns}")
    print(f"wrote: {out}")


if __name__ == "__main__":
    main()