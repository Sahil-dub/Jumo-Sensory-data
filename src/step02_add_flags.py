"""
Step 02 - add row-quality flags to the canonical modeling table.

Pipeline position:  extract -> build_canonical -> [THIS STEP] -> feature engineering
Reads  modeling_table.csv (from build_canonical) and writes it back with the flag
columns added. Rows are flagged, not removed. Prints a summary for the data contract.

Run:  python step02_add_flags.py --in modeling_table.csv --out modeling_table.csv
"""
import argparse
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jumo_utils import load_table
from flags import add_test_order_flag, add_outlier_flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in",  dest="inp", default="Outputs/modeling_table.csv")
    ap.add_argument("--out", dest="out", default="Outputs/modeling_table.csv")
    args = ap.parse_args()

    df = load_table(args.inp)
    n = len(df)
    df = add_test_order_flag(df)
    df = add_outlier_flags(df)
    df.to_csv(args.out, index=False)

    print(f"rows: {n}")
    print(f"  is_test_order            : {int(df['is_test_order'].sum())}")
    print(f"  flag_impossible_outcome  : {int(df['flag_impossible_outcome'].sum())}")
    print(f"  flag_extreme_nctr        : {int(df['flag_extreme_nctr'].sum())}")
    any_flag = df["is_test_order"] | df["flag_impossible_outcome"] | df["flag_extreme_nctr"]
    print(f"  rows with >=1 flag        : {int(any_flag.sum())}  ({100*any_flag.mean():.1f}%)")
    print(f"wrote: {args.out}")


if __name__ == "__main__":
    main()
