"""STEP 05 - NC* and the yield table:  "what NC should be set, and what yield does it give?"
"""
import argparse, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import norm
from r0_common import TOL_DEVPCT


def yield_of(mu, sd):
    sd = np.where((sd <= 0) | ~np.isfinite(sd), np.nan, sd)
    return norm.cdf((TOL_DEVPCT - mu) / sd) - norm.cdf((-TOL_DEVPCT - mu) / sd)


def causal_estimate(cell, how):
    """E[shift] for each order using ONLY earlier orders of the same cell."""
    s = cell["shift"]
    if how == "persistence":
        return s.shift(1)
    if how == "rolling-3":
        return s.shift(1).rolling(3, min_periods=1).mean()
    return s.shift(1).expanding().mean()          # 'group mean', causal version


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="Outputs/r0")
    ap.add_argument("--out-dir", default="Outputs/r0")
    ap.add_argument("--min-orders", type=int, default=15)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    met = pd.read_csv(f"{a.in_dir}/shift_model_metrics.csv")
    # step 04 renamed 'best_estimator' -> 'model' (selected on the validation split)
    col = "model" if "model" in met.columns else "best_estimator"
    best = {(r.family, r.nominal, r.rule): getattr(r, col)
            for r in met.itertuples() if isinstance(getattr(r, col, None), str)}
    recs, summ = [], []
    for fam in ["PCA", "PCS", "PCKL", "PCF"]:
        p = f"{a.in_dir}/shift_{fam}.csv"
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p, parse_dates=["fin"])
        for (nom, rule), cell in d.groupby(["nominal", "rule"]):
            cell = cell.sort_values("fin").copy()
            slope = 1.007
            if len(cell) < a.min_orders:
                # too little data -> fixed value + MLOps trigger (per project guidance)
                fx = -cell["shift"].median() / slope
                summ.append(dict(family=fam, nominal=nom, rule=rule, orders=len(cell),
                                 method="fixed value + MLOps trigger (insufficient data)",
                                 estimator="median", nc_star=round(float(fx), 4),
                                 nc_operator_mean=round(float(cell.nc.mean()), 4),
                                 training_trigger="train when >= 15 orders reach Selektion"))
                continue
            how = best.get((fam, nom, rule), "group mean")
            how = how if how in ("persistence", "rolling-3") else "group mean"
            cell["shift_pred"] = causal_estimate(cell, how)
            cell["nc_star"] = -cell.shift_pred / slope
            ok = cell.shift_pred.notna() & cell.sel_sd_devpct.notna() & (cell.sel_sd_devpct > 0)
            c = cell[ok].copy()
            if len(c) == 0:
                continue
            c["yield_nc_star"] = yield_of(slope * c.nc_star + c["shift"], c.sel_sd_devpct)
            c["yield_operator"] = yield_of(slope * c.nc + c["shift"], c.sel_sd_devpct)
            c["yield_nc0"] = yield_of(0 * slope + c["shift"], c.sel_sd_devpct)
            # Dynamically find the correct order ID column name from the data
            order_col = next((col for col in c.columns if col.lower() in ["fa", "fa_fa", "fa_id"]), "FA")
            
            # Standardize the output name to 'fa_fa' so downstream scripts don't break
            c_out = c[[order_col, "family", "config", "nominal", "rule", "nc", "nc_star",
                       "shift", "shift_pred", "sel_dev", "sel_sd_devpct",
                       "yield_nc_star", "yield_operator", "yield_nc0"]].copy()
            c_out.rename(columns={order_col: "fa_fa"}, inplace=True)
            recs.append(c_out)
            summ.append(dict(family=fam, nominal=nom, rule=rule, orders=len(c),
                             method="NC* = -E[shift]/slope", estimator=how,
                             nc_star_mean=round(float(c.nc_star.mean()), 4),
                             nc_operator_mean=round(float(c.nc.mean()), 4),
                             yield_nc_star=round(float(c.yield_nc_star.mean()), 4),
                             yield_operator=round(float(c.yield_operator.mean()), 4),
                             yield_nc0=round(float(c.yield_nc0.mean()), 4),
                             gain_vs_operator_pp=round(float((c.yield_nc_star - c.yield_operator).mean() * 100), 2),
                             gain_vs_nc0_pp=round(float((c.yield_nc_star - c.yield_nc0).mean() * 100), 2)))
    R = pd.concat(recs, ignore_index=True) if recs else pd.DataFrame()
    S = pd.DataFrame(summ)
    R.to_csv(f"{a.out_dir}/nc_star_recommendations.csv", index=False)
    S.to_csv(f"{a.out_dir}/nc_star_summary.csv", index=False)
    print("STEP 05 - NC* and expected F0.1 yield per cell (yields are EXPECTED values, Gaussian):")
    print(S.to_string(index=False))
    print(f"\nper-order recommendations: {len(R)} rows -> nc_star_recommendations.csv")


if __name__ == "__main__":
    main()