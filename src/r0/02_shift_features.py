"""STEP 02 - from each per-sensor dataset, engineer the shift and the operator lag.
This is the ONLY step that selects columns. It aggregates substrate rows to production orders.
"""
import argparse, os
import numpy as np, pandas as pd
from r0_common import num, dt, clean, KEL_PER_DEVPCT, NOMINALS

FEATURES = {
 "PCA":  ["nc","prev_shift","prev_nc","prev_sel_dev","roll3_shift","days_since_prev",
          "pt_headroom","sw","is_fhr","ds1_visk","ds1_temp","ds1_lf"],
 "PCKL": ["nc","prev_shift","prev_nc","prev_sel_dev","roll3_shift","days_since_prev",
          "pt_headroom","sw","is_fhr","ds1_visk","ds1_temp","ds1_lf"],
 "PCS":  ["nc","prev_shift","prev_nc","prev_sel_dev","roll3_shift","days_since_prev",
          "pt_headroom","sw","is_fhr"],
 "PCF":  ["nc","prev_shift","prev_nc"],
}

def order_table(d, fam):
    d = d.copy()
    nt = clean(d["tn_laser_nachtrimmern"]).astype(str).eq("NT/NM")
    d["nc_eff"] = np.where(nt, num(d["laser_nt_nominalvaluecorrection"]),
                               num(d["laser_nominalvaluecorrection"]))
    d["ft_eff"] = np.where(nt, num(d["laser_nt_r0_ft_median"]),
                               num(d["laser_r0_ft_median"]))
    d["fin_eff"] = pd.to_datetime(np.where(nt, dt(d["laser_nt_process_finished"]),
                                               dt(d["laser_process_finished"])))
    d["pt_first"] = num(d["laser_r0_pt_median"])
    d["sw_sub"]   = num(d.get("sput_schichtwiderstand"))
    d["fhr"]      = num(d.get("sput_zyklen")).notna().astype(float)
    for c,src in [("ds1_visk","sd_ds1_visk"),("ds1_temp","sd_ds1_temp"),("ds1_lf","sd_ds1_lf")]:
        d[c] = num(d[src]) if src in d.columns else np.nan
    d["nominal"] = num(d["tn_rptc"])
    d["rule"]    = clean(d["tn_laser_nachtrimmern"]).astype(str)
    d["config"]  = clean(d["tn_typtca"]).astype(str)
    d["fa"]      = clean(d["fa_fa"]).astype(str)
    d["r0_n_avg"]     = num(d.get("sel_r0_n_avg"))
    d["r0_n_std"]     = num(d.get("sel_r0_n_std"))
    d["r0_kel_n_avg"] = num(d.get("sel_r0_kel_n_avg"))
    d["r0_kel_n_std"] = num(d.get("sel_r0_kel_n_std"))
    g = d.groupby("fa").agg(
        family=("family","first"), config=("config","first"), rule=("rule","first"),
        nominal=("nominal","first"), nc=("nc_eff","mean"), ft=("ft_eff","mean"),
        pt=("pt_first","mean"), sw=("sw_sub","mean"), is_fhr=("fhr","mean"),
        fin=("fin_eff","max"), n_sub=("nc_eff","size"),
        ds1_visk=("ds1_visk","mean"), ds1_temp=("ds1_temp","mean"), ds1_lf=("ds1_lf","mean"),
        r0_n_avg=("r0_n_avg","mean"), r0_n_std=("r0_n_std","mean"),
        r0_kel_n_avg=("r0_kel_n_avg","mean"), r0_kel_n_std=("r0_kel_n_std","mean"),
    ).reset_index()
    return g

def add_shift(g, fam):
    g = g[g.nominal.isin(NOMINALS)].copy()
    g["ft_dev"] = (g.ft - g.nominal) / g.nominal * 100
    if fam in ("PCA","PCKL"):
        g["sel_dev"] = (g.r0_n_avg - g.nominal) / g.nominal * 100
        g["sel_sd_devpct"] = g.r0_n_std / g.nominal * 100
    else:
        g["sel_dev"] = g.r0_kel_n_avg / KEL_PER_DEVPCT
        g["sel_sd_devpct"] = g.r0_kel_n_std / KEL_PER_DEVPCT
    g["shift"] = g.sel_dev - g.ft_dev
    g["pt_headroom"] = g.pt / g.nominal
    return g[g["shift"].notna() & (g["shift"].abs() < 1.0)]

def add_lag(g):
    out = []
    for _, grp in g.groupby(["nominal","rule","config"], dropna=False):
        grp = grp.sort_values("fin").copy()
        grp["prev_shift"]   = grp["shift"].shift(1)
        grp["prev_nc"]      = grp["nc"].shift(1)
        grp["prev_sel_dev"] = grp["sel_dev"].shift(1)
        grp["roll3_shift"]  = grp["shift"].shift(1).rolling(3, min_periods=1).mean()
        grp["days_since_prev"] = (pd.to_datetime(grp.fin) - pd.to_datetime(grp.fin).shift(1)).dt.days
        out.append(grp)
    return pd.concat(out, ignore_index=True) if out else g

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="Outputs/r0")
    ap.add_argument("--out-dir", default="Outputs/r0")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    print("STEP 02 - shift features per sensor (built from the per-sensor splits)")
    cov = []
    for fam in ["PCA","PCS","PCKL","PCF"]:
        p = f"{a.in_dir}/sensor_{fam}.csv"
        if not os.path.exists(p): continue
        d = pd.read_csv(p, dtype=str, keep_default_na=False, low_memory=False)
        d["family"] = fam
        g = order_table(d, fam)
        n_all = g.fa.nunique()
        g = add_shift(g, fam)
        g = add_lag(g)
        g["feature_spec"] = ",".join(FEATURES[fam])
        g.to_csv(f"{a.out_dir}/shift_{fam}.csv", index=False)
        cov.append(dict(family=fam, orders_total=n_all, orders_in_scope=len(g),
                        with_lag=int(g.prev_shift.notna().sum())))
        print(f"  {fam:5s}: {len(g):4d}/{n_all} orders in scope (nominal in 100/500/1000) "
              f"| {int(g.prev_shift.notna().sum()):4d} with a predecessor | {len(FEATURES[fam])} features")
    pd.DataFrame(cov).to_csv(f"{a.out_dir}/coverage_report.csv", index=False)

if __name__ == "__main__":
    main()