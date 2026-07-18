"""
Split logic for the canonical (flagged) modeling table into one dataset per sensor type.

Pure functions: no file I/O here. Splitting is on `sensor_type` (= tn_typtc, the
authoritative part-number identity). Nothing is dropped -- column cleaning is
type-specific and happens later, per group, in feature engineering.
"""
import pandas as pd
from jumo_utils import clean, num

SENSOR_TYPES = ["PCA", "PCS", "PCKL", "PCF"]


def split_by_type(df: pd.DataFrame):
    """Return {sensor_type: sub-DataFrame} for each known type present in the data."""
    st = clean(df["sensor_type"])
    return {t: df[st == t].copy() for t in SENSOR_TYPES if (st == t).any()}


def group_landscape(sub: pd.DataFrame) -> dict:
    """
    Report-only summary for one type's slice (no decisions taken here):
    rows, configurations, and how many configurations have enough USABLE orders
    (usable = both a target and an outcome present, excluding flagged rows).
    """
    flagged = (sub["is_test_order"] == "True") \
        | (sub["flag_impossible_outcome"] == "True") \
        | (sub["flag_extreme_nctr"] == "True")
    g = sub[~flagged]
    has_tgt = num(g["target_nctr"]).notna()
    has_out = num(g["outcome_r0_selektion"]).notna()
    usable = g[has_tgt & has_out].dropna(subset=["fa_fa"])
    orders_per_cfg = usable.groupby(clean(usable["sensor_group"]))["fa_fa"].nunique()
    return {
        "rows": len(sub),
        "configurations": int(clean(sub["sensor_group"]).nunique()),
        "usable_orders_total": int(usable["fa_fa"].nunique()),
        "configs_ge_25_orders": int((orders_per_cfg >= 25).sum()),
        "configs_lt_10_orders": int((orders_per_cfg < 10).sum()),
        "modelable": len(usable) > 0,
    }
