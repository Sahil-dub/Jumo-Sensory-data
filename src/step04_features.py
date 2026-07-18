"""
Step 04 - build the forward-model feature matrix for ONE sensor-type group.

Run:  python step04_features.py --in Outputs/by_type/PCA_raw.csv \\
            --roles Outputs/column_roles.csv --out-dir Outputs/by_type --group PCA
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse, json
import pandas as pd
from jumo_utils import load_table, clean, num
from feature_engineering import (drop_group_dead_columns, split_dense_and_sparse,
                                  derive_outcome_and_regime, build_split_index,
                                  make_training_mask, SPARSE_MAX, DENSE_MIN)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--roles", default="Outputs/column_roles.csv")
    ap.add_argument("--out-dir", default="Outputs/by_type")
    ap.add_argument("--group", required=True, help="sensor type label, e.g. PCA")
    args = ap.parse_args()

    df = load_table(args.inp)
    roles = pd.read_csv(args.roles)
    candidate = list(roles[roles.role == "feature_prelaser"].column)

    # 1) per-group column dropping
    df, kept, dropped_sparse = drop_group_dead_columns(df, candidate)
    dense, medium = split_dense_and_sparse(df, kept)

    # 2) derive outcome (target of forward model) + machine regime feature
    df = derive_outcome_and_regime(df)

    # 3) add missing-indicators ONLY for the medium-coverage features
    for c in medium:
        df[f"{c}__missing"] = clean(df[c]).isna().astype(int)

    # 4) assemble the feature matrix
    inputs = dense + medium + [f"{c}__missing" for c in medium] + \
             ["regime", "sensor_group", "target_nctr"]
    target = "final_pct_dev"
    bookkeeping = ["fa_fa", "sub_substrat_id", "laser_process_date",
                   "is_test_order", "flag_impossible_outcome", "flag_extreme_nctr"]
    df["train_eligible"] = make_training_mask(df)

    keep_cols = bookkeeping + ["train_eligible"] + inputs + [target]
    keep_cols = [c for c in keep_cols if c in df.columns]
    features = df[keep_cols].copy()

    # 5) locked train/test split (by FA and by time)
    split_idx = build_split_index(df)

    # 6) write outputs
    os.makedirs(args.out_dir, exist_ok=True)
    feat_path  = f"{args.out_dir}/{args.group}_features.csv"
    split_path = f"{args.out_dir}/{args.group}_split_index.csv"
    audit_path = f"{args.out_dir}/{args.group}_feature_audit.json"
    features.to_csv(feat_path, index=False)
    split_idx.to_csv(split_path, index=False)

    # 7) audit log - the Transparency artifact for this group
    audit = {
        "group": args.group, "input_rows": int(len(df)),
        "train_eligible_rows": int(df["train_eligible"].sum()),
        "dense_features (used as-is, >={:.0%} pop)".format(DENSE_MIN): dense,
        "medium_features (impute+missing-indicator)": medium,
        "dropped_within_group (<={:.0%} pop)".format(SPARSE_MAX): dropped_sparse,
        "target": target, "n_inputs_total": len([c for c in inputs if c in features.columns]),
        "split_counts": split_idx["split"].value_counts().to_dict(),
    }
    with open(audit_path, "w") as f: json.dump(audit, f, indent=2)

    print(f"{args.group}: rows={len(df)}  train-eligible={int(df['train_eligible'].sum())}")
    print(f"  dense features ({len(dense)}): kept as-is")
    print(f"  medium features ({len(medium)}): kept with missing-indicator")
    print(f"  dropped within group ({len(dropped_sparse)}): {list(dropped_sparse.keys())}")
    print(f"  inputs total: {audit['n_inputs_total']}  target: {target}")
    print(f"  split counts: {audit['split_counts']}")
    print(f"  wrote: {feat_path}\n         {split_path}\n         {audit_path}")


if __name__ == "__main__":
    main()
