"""
feature_engineering.py - pure transformation functions for the forward-model matrix.

"""
import numpy as np
import pandas as pd
from jumo_utils import clean, num

# Population thresholds (within a group). Documented values, easy to tune.
DENSE_MIN = 0.80   # >=80% populated -> use directly
SPARSE_MAX = 0.05  # <=5% populated  -> drop entirely; the rest sit in the middle band


def drop_group_dead_columns(df: pd.DataFrame, candidate_cols, min_pop=SPARSE_MAX):
    """Drop columns that are below SPARSE_MAX populated WITHIN THIS GROUP.

    Returns (df, dropped_columns_with_population)."""
    dropped = {}
    keep = []
    for c in candidate_cols:
        pop = clean(df[c]).notna().mean() if c in df.columns else 0.0
        if pop <= min_pop:
            dropped[c] = round(pop, 4)
        else:
            keep.append(c)
    return df, keep, dropped


def split_dense_and_sparse(df: pd.DataFrame, cols, dense_min=DENSE_MIN):
    """Partition the surviving feature columns by population: dense vs medium-sparse.
    Dense = use as-is (impute later with median, no indicator).
    Medium = impute with median PLUS a was-missing 0/1 indicator (lets the model
    learn 'missingness itself carries information')."""
    dense, medium = [], []
    for c in cols:
        pop = clean(df[c]).notna().mean()
        (dense if pop >= dense_min else medium).append(c)
    return dense, medium


def derive_outcome_and_regime(df: pd.DataFrame, nominal_col="tn_rptc",
                              outcome_col="outcome_r0_selektion") -> pd.DataFrame:
    """Add `final_pct_dev` (deviation from nominal, %) and `regime`.

    final_pct_dev is the FORWARD-MODEL TARGET: how far the final resistance lands
    from its nominal value, on a comparable scale across PT100/500/1000.
    regime is the machine: Senvac (time-based) vs FHR (cycle-based)."""
    out = df.copy()
    nominal = num(out[nominal_col])
    final = num(out[outcome_col])
    out["final_pct_dev"] = (final - nominal) / nominal * 100.0
    # regime from documented mechanism: sputtertime -> Senvac ; zyklen -> FHR
    zy = num(out["zyklen"]).notna() if "zyklen" in out.columns else pd.Series(False, index=out.index)
    st = num(out["sputtertime"]).notna() if "sputtertime" in out.columns else pd.Series(False, index=out.index)
    out["regime"] = np.where(zy, "FHR", np.where(st, "Senvac", "unknown"))
    return out


def build_split_index(df: pd.DataFrame, fa_col="fa_fa",
                      date_col="laser_process_date",
                      cutoff="2018-10-01") -> pd.DataFrame:
    """Locked train/test split: by FA (order) AND by time.

    Each FA goes entirely to one side - never split a multi-substrate order
    across train/test (would leak through the shared per-order outcome).
    Time cutoff = late-2018, doubles as the Senvac->FHR out-of-distribution test."""
    d = num(pd.to_datetime(clean(df[date_col]), errors="coerce", dayfirst=True)
              .astype("int64", errors="ignore")  # safe to coerce; only used for ordering
            ) if False else pd.to_datetime(clean(df[date_col]), errors="coerce", dayfirst=True)
    fa = clean(df[fa_col])
    # one row per (FA, earliest date) so the split is order-level
    per_fa = (pd.DataFrame({"fa": fa, "date": d})
                .dropna(subset=["fa"])
                .groupby("fa", as_index=False)["date"].min())
    cutoff_ts = pd.Timestamp(cutoff)
    per_fa["split"] = np.where(per_fa["date"] <= cutoff_ts, "train", "test")
    per_fa.loc[per_fa["date"].isna(), "split"] = "train"  # undated -> train (conservative)
    return per_fa


def make_training_mask(df: pd.DataFrame) -> pd.Series:
    """Rows eligible for training: not flagged, has a target, has an outcome."""
    flagged = (df["is_test_order"].astype(str) == "True") \
              | (df["flag_impossible_outcome"].astype(str) == "True") \
              | (df["flag_extreme_nctr"].astype(str) == "True")
    target_ok = num(df["target_nctr"]).notna()
    outcome_ok = num(df["final_pct_dev"]).notna()
    return (~flagged) & target_ok & outcome_ok
