"""
Row-quality flags for the canonical modeling table.

Each function is pure: it takes a DataFrame and returns it with one or more new
columns added. No file I/O, no side effects -- so they are easy to unit-test and
to re-use in other steps. Rows are FLAGGED, never dropped (per 'don't disregard
data too easily'); the modeling step decides what to do with the flags.
"""
import pandas as pd
from jumo_utils import clean, num


def add_test_order_flag(df: pd.DataFrame, ea_col: str = "fa_ea_code") -> pd.DataFrame:
    """
    Mark test/special orders. Confirmed from the data: orders whose EA_CODE starts
    with 'V' are test orders (FA_TYPE blank, and they carry the placeholder
    description). This is an order-level test flag, independent of the
    substrate-level fa_id == -1 filter already applied upstream.
    """
    out = df.copy()
    ea = clean(out[ea_col]).astype("string").str.strip().str.upper()
    out["is_test_order"] = ea.str.startswith("V").fillna(False)
    return out


def add_outlier_flags(
    df: pd.DataFrame,
    nominal_col: str = "tn_rptc",
    outcome_col: str = "outcome_r0_selektion",
    nctr_col: str = "target_nctr",
    pct_dev_thresh: float = 5.0,
    nctr_abs_thresh: float = 1.0,
) -> pd.DataFrame:
    """
    Flag physically implausible rows surfaced in EDA:
      - final_pct_dev : (final resistance - nominal) / nominal * 100
      - flag_impossible_outcome : |final_pct_dev| > pct_dev_thresh  (e.g. 2000 ohm on a PT100)
      - flag_extreme_nctr       : |target_nctr|    > nctr_abs_thresh
    Thresholds are explicit arguments so the choice is documented and tunable.
    """
    out = df.copy()
    nominal = num(out[nominal_col])
    outcome = num(out[outcome_col])
    nctr = num(out[nctr_col])

    out["final_pct_dev"] = (outcome - nominal) / nominal * 100.0
    out["flag_impossible_outcome"] = out["final_pct_dev"].abs() > pct_dev_thresh
    out["flag_extreme_nctr"] = nctr.abs() > nctr_abs_thresh
    # NaN comparisons -> False (a missing value is not an outlier, it's just missing)
    out["flag_impossible_outcome"] = out["flag_impossible_outcome"].fillna(False)
    out["flag_extreme_nctr"] = out["flag_extreme_nctr"].fillna(False)
    return out
