"""
Step 03 - split the flagged canonical table into one RAW dataset per sensor type.

Pipeline:  ... -> add_flags -> [THIS STEP] -> per-group feature engineering
Outputs (RAW = split only, NOT cleaned, NOT model-ready):
    <out-dir>/PCA_raw.csv, PCS_raw.csv, PCKL_raw.csv, PCF_raw.csv

PCF is written too (so it is never silently dropped) but reported as modeling-excluded;
record that in the project documentation. No columns are dropped here.

Run:  python step03_split_by_type.py --in Outputs/modeling_table_flagged.csv --out-dir Outputs
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
from jumo_utils import load_table
from split_by_type import split_by_type, group_landscape


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="Outputs/modeling_table_flagged.csv")
    ap.add_argument("--out-dir", dest="out", default="Outputs")
    args = ap.parse_args()

    df = load_table(args.inp)
    parts = split_by_type(df)
    os.makedirs(args.out, exist_ok=True)

    print(f"{'type':5s} {'rows':>7s} {'configs':>8s} {'usable_orders':>14s} "
          f"{'cfg>=25':>8s} {'cfg<10':>7s}  modelable")
    for t, sub in parts.items():
        path = os.path.join(args.out, f"{t}_raw.csv")
        sub.to_csv(path, index=False)
        s = group_landscape(sub)
        print(f"{t:5s} {s['rows']:7d} {s['configurations']:8d} {s['usable_orders_total']:14d} "
              f"{s['configs_ge_25_orders']:8d} {s['configs_lt_10_orders']:7d}  "
              f"{'YES' if s['modelable'] else 'NO  (document as excluded)'}")
    print(f"\nwrote {len(parts)} files to {args.out}/  (suffix _raw = split only, not yet cleaned)")


if __name__ == "__main__":
    main()
