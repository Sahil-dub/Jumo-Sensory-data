"""
nc_optimizer.py  —  Prescriptive NC OPTIMIZATION 
Run:
  python src/nc_optimizer.py --data-dir Datasets --out-dir Outputs/models --min-yield 0.90
"""
import argparse, os
import numpy as np
import pandas as pd
from scipy import stats


def _load_orders(data_dir):
    las = pd.read_excel(os.path.join(data_dir, "Laser.xlsx"), engine="openpyxl",
                        usecols=["SUBSTRAT_ID", "NOMINALVALUECORRECTION"])
    sub = pd.read_excel(os.path.join(data_dir, "Substrate.xls"), engine="xlrd",
                        usecols=["SUBSTRAT_ID", "FA_ID"])
    fa = pd.read_excel(os.path.join(data_dir, "Fertigungsauftrag.xls"), engine="xlrd",
                       usecols=["FA_ID", "FA", "FA_TEILENUMMER"])
    sel = pd.read_excel(os.path.join(data_dir, "Selektion.xls"), engine="xlrd",
                        usecols=["FA", "R0_N_AVG", "R0_N_STD", "R0_KEL_S_AVG", "R0_KEL_S_STD",
                                 "R0_KEL_N_AVG", "R0_KEL_N_STD"])
    tn = pd.read_excel(os.path.join(data_dir, "Teilenummer.xls"), engine="xlrd",
                       usecols=["TEILENUMMER", "TYPTCA", "SENSORTYP"])
    las["sid"] = las.SUBSTRAT_ID.astype(str).str.strip()
    sub["sid"] = sub.SUBSTRAT_ID.astype(str).str.strip()
    las["nc"] = pd.to_numeric(las.NOMINALVALUECORRECTION, errors="coerce")
    m = las.merge(sub, on="sid").merge(fa, on="FA_ID")
    tn["TEILENUMMER"] = pd.to_numeric(tn.TEILENUMMER, errors="coerce")
    m = m.merge(tn, left_on="FA_TEILENUMMER", right_on="TEILENUMMER", how="left")
    m["fam"] = m.SENSORTYP.astype(str).str.split().str[0]
    for c in ["R0_N_AVG", "R0_N_STD", "R0_KEL_S_AVG", "R0_KEL_S_STD",
              "R0_KEL_N_AVG", "R0_KEL_N_STD"]:
        sel[c] = pd.to_numeric(sel[c], errors="coerce")
    m["FA"] = m.FA.astype(str).str.strip()
    sel["FA"] = sel.FA.astype(str).str.strip()
    m = m.merge(sel, on="FA")
    return m.groupby("FA").agg(
        nc=("nc", "mean"), config=("FA_TEILENUMMER", "first"), code=("TYPTCA", "first"),
        fam=("fam", "first"), r0_n=("R0_N_AVG", "first"), r0_n_std=("R0_N_STD", "first"),
        kel=("R0_KEL_S_AVG", "first"), kel_std=("R0_KEL_S_STD", "first"),
        kel_n=("R0_KEL_N_AVG", "first"), kel_n_std=("R0_KEL_N_STD", "first")).reset_index()


def pcf_fixed_value(orders):
    """PCF: too few orders for any model (only a handful reach the Laser->Selektion chain).
    Per the professor's guidance, use a FIXED NC until enough data exists, with an explicit
    MLOps trigger to train a model later. Fixed NC = median NC of the observed orders;
    outcome column = R0_KEL_N (the populated KEL variant for PCF)."""
    d = orders[(orders.fam == "PCF") & orders.nc.notna() & orders.kel_n.notna()].copy()
    rows = []
    for cfg, grp in d.groupby("config"):
        std = grp.kel_n_std.median()
        kel_c = grp.kel_n.median()
        yld = _yield_at(kel_c, std) if pd.notna(std) and std > 0 else np.nan
        rows.append({"config": int(cfg), "config_code": grp.code.iloc[0],
                     "n_orders": len(grp), "fixed_nc": round(grp.nc.median(), 4),
                     "expected_r0_kel": round(kel_c, 4),
                     "expected_F0.1_yield": round(yld, 4) if pd.notna(yld) else None,
                     "method": "fixed_value (insufficient data for a model)",
                     "training_trigger": "train per-config model when >= 15 orders reach Selektion"})
    return pd.DataFrame(rows).sort_values("config") if rows else pd.DataFrame(rows)


def _nominal(r):
    for x in (100, 500, 1000, 2000):
        if pd.notna(r) and x * 0.8 < r < x * 1.2:
            return x
    return np.nan


def _yield_at(dev_mean, std, tol=0.1):
    """Expected fraction within +/- tol of target, under Gaussian(dev_mean, std)."""
    if not (pd.notna(std) and std > 0):
        return np.nan
    return float(stats.norm.cdf(tol, dev_mean, std) - stats.norm.cdf(-tol, dev_mean, std))


def optimise(orders, fam, min_yield=0.90):
    rows = []
    d = orders[orders.fam == fam].copy()
    is_pca = fam in ("PCA", "PCKL")
    for cfg, grp in d.groupby("config"):
        grp = grp[grp.nc.notna()].copy()
        if is_pca:
            grp["nom"] = grp.r0_n.apply(_nominal)
            grp = grp[grp.nom.notna() & grp.r0_n.notna()]
            if len(grp) < 3:
                continue
            nom = grp.nom.mode().iloc[0]
            grp = grp[grp.nom == nom]
            grp["dev"] = (grp.r0_n - nom) / nom * 100          # R0 deviation % (target 0)
            typ_std = (grp.r0_n_std / nom * 100).median()
            code = grp.code.iloc[0]
        else:
            grp = grp[grp.kel.notna() & (grp.kel.abs() <= 1)]
            if len(grp) < 3:
                continue
            nom = 0
            grp["dev"] = grp.kel                               # R0_KEL (target 0)
            typ_std = grp.kel_std.median()
            code = grp.code.iloc[0]
        if not (pd.notna(typ_std) and typ_std > 0):
            continue

        # candidate NC values: observed for this config, plus 0
        cands = sorted(set(np.round(grp.nc.values, 3)) | {0.0})
        # for each candidate NC, estimate resulting R0 deviation:
        #   use the mean deviation of the orders whose NC is nearest that candidate
        results = []
        for nc_c in cands:
            near = grp.iloc[(grp.nc - nc_c).abs().argsort()[:max(3, len(grp) // 3)]]
            dev_at = near.dev.median()
            y = _yield_at(dev_at, typ_std)
            results.append((nc_c, dev_at, y))
        res = pd.DataFrame(results, columns=["nc", "dev", "yield"]).dropna()
        if res.empty:
            continue
        # (A) best yield
        best = res.loc[res["yield"].idxmax()]
        # (B) smallest |NC| achieving >= min_yield (fallback: best yield)
        ok = res[res["yield"] >= min_yield]
        small = ok.loc[ok.nc.abs().idxmin()] if len(ok) else best
        # NC = 0 baseline
        zero = res.loc[res.nc.abs().idxmin()] if (res.nc == 0).any() else res.iloc[(res.nc).abs().argsort()[:1]].iloc[0]
        rows.append({
            "config": int(cfg), "config_code": code, "nominal": (int(nom) if is_pca else 0),
            "n_orders": len(grp),
            "best_yield_nc": round(float(best.nc), 4), "best_yield": round(float(best["yield"]), 4),
            "smallest_nc": round(float(small.nc), 4), "smallest_nc_yield": round(float(small["yield"]), 4),
            "nc0_yield": round(float(zero["yield"]), 4),
        })
    return pd.DataFrame(rows).sort_values("config")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="Datasets")
    ap.add_argument("--out-dir", default="Outputs/models")
    ap.add_argument("--min-yield", type=float, default=0.90)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    orders = _load_orders(args.data_dir)
    for fam, name in [("PCA", "nc_optimized_PCA.csv"), ("PCS", "nc_optimized_PCS.csv"),
                      ("PCKL", "nc_optimized_PCKL.csv")]:
        r = optimise(orders, fam, args.min_yield)
        r.to_csv(os.path.join(args.out_dir, name), index=False)
        if len(r):
            print(f"{fam}: {len(r)} configs -> {name} | mean best-yield {r.best_yield.mean():.3f} "
                  f"| mean NC=0 yield {r.nc0_yield.mean():.3f} "
                  f"| mean smallest-NC yield {r.smallest_nc_yield.mean():.3f}")
        else:
            print(f"{fam}: no configs with enough data")
    pcf = pcf_fixed_value(orders)
    pcf.to_csv(os.path.join(args.out_dir, "nc_fixed_PCF.csv"), index=False)
    if len(pcf):
        print(f"PCF: {len(pcf)} configs -> nc_fixed_PCF.csv (fixed value + MLOps trigger; "
              f"only {int(pcf.n_orders.sum())} orders reach the chain — insufficient for a model)")
    else:
        print("PCF: no orders reach the chain")


if __name__ == "__main__":
    main()