"""STEP 07 - emit the lookup the demo UI needs to answer:
    "if I set NC = x, what R0 yield do I get?"
"""
import argparse, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import norm

SLOPE = 1.007
TOL = 0.1          # F0.1 tolerance = +-0.1 % of nominal


def expected_yield(nc, e_shift, sd, slope=SLOPE, tol=TOL):
    """P(|sel_dev%| <= tol) under sel_dev ~ Normal(slope*nc + E[shift], sd)."""
    if not np.isfinite(sd) or sd <= 0:
        return np.nan
    mu = slope * nc + e_shift
    return float(norm.cdf((tol - mu) / sd) - norm.cdf((-tol - mu) / sd))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="Outputs/r0")
    ap.add_argument("--out-dir", default="Outputs/r0")
    ap.add_argument("--min-orders", type=int, default=15)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rows = []
    for fam in ["PCA", "PCS", "PCKL", "PCF"]:
        p = f"{a.in_dir}/shift_{fam}.csv"
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        # per cell AND per config (the UI lets the operator pick their config)
        for keys, c in d.groupby(["nominal", "rule", "config"], dropna=False):
            nom, rule, cfg = keys
            sh = c["shift"].dropna()
            sd = c.sel_sd_devpct.replace(0, np.nan).dropna()
            if len(sh) == 0 or len(sd) == 0:
                continue
            sh_sd = float(sh.std()) if len(sh) > 1 else np.nan
            cell = d[(d.nominal == nom) & (d.rule == rule)]
            if not np.isfinite(sh_sd):      # single order -> borrow the cell's variability
                sh_sd = float(d[(d.nominal == nom) & (d.rule == rule)]["shift"].std())
            n_cell = len(cell)
            method = "model" if n_cell >= a.min_orders else "fixed value + MLOps trigger"
            e_shift = float(sh.mean()) if method == "model" else float(sh.median())
            rows.append(dict(
                family=fam, nominal=float(nom), rule=rule, config=cfg,
                orders_config=len(c), orders_cell=n_cell,
                slope=SLOPE, expected_shift=round(e_shift, 5),
                sd_within=round(float(sd.median()), 5),
                shift_sd=round(sh_sd, 5) if np.isfinite(sh_sd) else np.nan,
                sd_predictive=round(float(np.sqrt(sd.median() ** 2 + (sh_sd ** 2 if np.isfinite(sh_sd) else 0))), 5),
                nc_star=round(-e_shift / SLOPE, 4),
                yield_at_nc_star_predictive_pct=round(expected_yield(
                    -e_shift / SLOPE, e_shift, float(np.sqrt(sd.median() ** 2 + (sh_sd ** 2 if np.isfinite(sh_sd) else 0)))) * 100, 2),
                yield_at_nc_star_ideal_pct=round(expected_yield(-e_shift / SLOPE, e_shift,
                                                                float(sd.median())) * 100, 2),
                nc_operator_mean=round(float(c.nc.mean()), 4),
                yield_at_operator_nc_predictive_pct=round(expected_yield(
                    float(c.nc.mean()), e_shift, float(np.sqrt(sd.median() ** 2 + (sh_sd ** 2 if np.isfinite(sh_sd) else 0)))) * 100, 2),
                yield_at_nc0_predictive_pct=round(expected_yield(
                    0.0, e_shift, float(np.sqrt(sd.median() ** 2 + (sh_sd ** 2 if np.isfinite(sh_sd) else 0)))) * 100, 2),
                nc_observed_min=round(float(c.nc.min()), 4),
                nc_observed_max=round(float(c.nc.max()), 4),
                method=method,
                training_trigger=("" if method == "model"
                                  else "train when >= 15 orders reach Selektion")))
    L = pd.DataFrame(rows).sort_values(["family", "nominal", "rule", "config"])
    L.to_csv(f"{a.out_dir}/nc_yield_lookup.csv", index=False)
    print(f"STEP 07 - {len(L)} (family x nominal x rule x config) cells -> nc_yield_lookup.csv")
    print(L.head(12).to_string(index=False))
    print(f"\nby family: {L.groupby('family').size().to_dict()}")
    print(f"model cells: {(L.method=='model').sum()} | fixed-value cells: {(L.method!='model').sum()}")


if __name__ == "__main__":
    main()