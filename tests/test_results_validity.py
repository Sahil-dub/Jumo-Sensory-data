"""
test_results_validity.py - integrity unit tests + statistical noise tests for the
project's results.

Run from the repo root (venv active):
  python src/test_results_validity.py
  python src/test_results_validity.py --nperm 19 --nboot 500
"""
import sys, os
_HERE = os.path.dirname(os.path.abspath(__file__))
# works from src/ (modules alongside) or from tests/ (modules in ../src)
for _p in (_HERE, os.path.join(os.path.dirname(_HERE), "src"), os.path.join(_HERE, "..", "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import argparse, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from jumo_utils import num
from modeling import (NUMERIC_FEATURES, MISSING_INDICATORS, CATEGORICAL_FEATURES,
                      filter_to_available, build_preprocessor, build_pipeline)
from step05c_nctr_model import load_type

warnings.filterwarnings("ignore")
TYPES = ["PCA", "PCS", "PCKL"]
ALPHA_A = {"PCA": 10.0, "PCS": 100.0}   # alphas selected by step05c group-CV


def part_a(feat_dir, models_dir, roles_path, cutoff):
    print("=========== PART A: INTEGRITY TESTS ===========")
    fails = 0
    roles = pd.read_csv(roles_path)
    leak = set(roles[roles.role == "exclude_leakage"].iloc[:, 0])
    pii = set(roles[roles.role == "exclude_pii"].iloc[:, 0])
    for T in TYPES:
        p = os.path.join(feat_dir, f"{T}_features.csv")
        if not os.path.exists(p):
            continue
        cols = set(pd.read_csv(p, nrows=1).columns)
        bad = (cols & leak) | (cols & pii)
        print(f"A1 {T}: leakage/PII columns in features: {len(bad)}  [{'PASS' if not bad else 'FAIL ' + str(bad)}]")
        fails += bool(bad)

    cut = pd.Timestamp(cutoff)
    for T in TYPES:
        p = os.path.join(feat_dir, f"{T}_features.csv")
        if not os.path.exists(p):
            continue
        f = pd.read_csv(p, dtype=str, keep_default_na=False,
                        usecols=lambda c: c in {"fa_fa", "laser_process_date", "target_nctr"})
        s = pd.read_csv(os.path.join(feat_dir, f"{T}_split_index.csv"), dtype=str, keep_default_na=False)
        f = f.merge(s.rename(columns={"fa": "fa_fa"})[["fa_fa", "split"]], on="fa_fa", how="left")
        trf = set(f[f.split == "train"].fa_fa); tef = set(f[f.split == "test"].fa_fa)
        ov = len(trf & tef)
        print(f"A2 {T}: train/test FA overlap = {ov}  [{'PASS' if ov == 0 else 'FAIL'}]")
        fails += ov > 0
        d = pd.to_datetime(f.laser_process_date, errors="coerce", format="mixed")
        fam = f.assign(d=d).dropna(subset=["d"]).groupby(["fa_fa", "split"]).d.min().reset_index()
        tr, te = fam[fam.split == "train"], fam[fam.split == "test"]
        if len(tr) and len(te):
            tr_late = int((tr.d >= cut).sum()); te_early = int((te.d < cut).sum())
            print(f"A3 {T}: split temporality vs {cutoff}: medians train {tr.d.median().date()} / test {te.d.median().date()}; "
                  f"boundary crossers: {tr_late}/{len(tr)} train late, {te_early}/{len(te)} test early "
                  f"[INFO - predominantly temporal, not a clean cutoff]")
        n = pd.to_numeric(f.target_nctr, errors="coerce")
        v = f.assign(n=n).dropna(subset=["n"]).groupby("fa_fa").n.nunique()
        print(f"A4 {T}: orders with >1 NCTr value: {(v > 1).sum()}/{len(v)}  [INFO]")

    for T in ["PCA", "PCS"]:
        p = os.path.join(models_dir, f"{T}_optionA_recommendations_banded.csv")
        if not os.path.exists(p):
            continue
        b = pd.read_csv(p)
        ok = bool((b.band_halfwidth > 0).all()
                  and ((b.band_low <= b.nctr_recommended) & (b.nctr_recommended <= b.band_high)).all())
        print(f"A5 {T}: bands well-formed  [{'PASS' if ok else 'FAIL'}]  "
              f"(file coverage {b.actual_in_band.mean()*100:.1f}% is by construction; honest coverage = the CV figure)")
        fails += not ok

    p = os.path.join(feat_dir, "PCKL_features.csv")
    if os.path.exists(p):
        f = pd.read_csv(p, dtype=str, keep_default_na=False)
        s = pd.read_csv(os.path.join(feat_dir, "PCKL_split_index.csv"), dtype=str, keep_default_na=False)
        f = f.merge(s.rename(columns={"fa": "fa_fa"})[["fa_fa", "split"]], on="fa_fa", how="left")
        f["n"] = pd.to_numeric(f.target_nctr, errors="coerce")
        e = f[(f.train_eligible.astype(str) == "True") & f.n.notna() & (f.split == "train")]
        med = e.groupby("sensor_group").n.median().round(4)
        fx = os.path.join(models_dir, "PCKL_fixed_nctr.csv")
        if os.path.exists(fx):
            fixed = pd.read_csv(fx).set_index("sensor_group")["fixed_nctr"].round(4)
            match = bool(all(abs(med.get(g, np.nan) - v) < 1e-6 for g, v in fixed.items()))
            print(f"A6 PCKL: fixed values equal train medians  [{'PASS' if match else 'FAIL'}]")
            fails += not match
    return fails


def part_b(feat_dir, nperm, nboot):
    print("\n=========== PART B: NOISE TESTS ===========")
    for T in ["PCA", "PCS"]:
        if not os.path.exists(os.path.join(feat_dir, f"{T}_features.csv")):
            continue
        tr, te, n, m, c = load_type(feat_dir, T)
        feat = n + m + c
        ytr, yte = tr["_y"].values, te["_y"].values
        base = float(np.mean(np.abs(yte - ytr.mean())))
        pipe = build_pipeline(build_preprocessor(n, m, c), Ridge(alpha=ALPHA_A[T]))
        pipe.fit(tr[feat], ytr)
        pred = pipe.predict(te[feat])
        obs = (1 - np.mean(np.abs(yte - pred)) / base) * 100

        fa_y = tr.groupby("fa_fa")["_y"].mean()
        perm = []
        for i in range(nperm):
            pr = np.random.RandomState(100 + i)
            shuf = pd.Series(pr.permutation(fa_y.values), index=fa_y.index)
            p2 = build_pipeline(build_preprocessor(n, m, c), Ridge(alpha=ALPHA_A[T]))
            p2.fit(tr[feat], tr["fa_fa"].map(shuf).values)
            perm.append((1 - np.mean(np.abs(yte - p2.predict(te[feat]))) / base) * 100)
        pval = (sum(x >= obs for x in perm) + 1) / (nperm + 1)

        rng = np.random.RandomState(42)
        te2 = te.assign(_p=pred)
        fas = te2.fa_fa.unique()
        boots = []
        for _ in range(nboot):
            cnt = pd.Series(rng.choice(fas, len(fas), replace=True)).value_counts()
            w = te2.fa_fa.map(cnt).fillna(0).values
            mb = np.average(np.abs(te2["_y"] - te2["_p"]), weights=w)
            bb = np.average(np.abs(te2["_y"] - ytr.mean()), weights=w)
            boots.append((1 - mb / bb) * 100)
        lo, hi = np.percentile(boots, [2.5, 97.5])

        print(f"\n{T}: observed Option A skill = {obs:+.1f}%")
        print(f"  B1 permutation x{nperm}: max shuffled skill = {max(perm):+.1f}%, p <= {pval:.3f}  "
              f"[{'REAL SIGNAL' if obs > max(perm) else 'NOT DISTINGUISHABLE FROM NOISE'}]")
        print(f"  B2 bootstrap 95% CI: [{lo:+.1f}%, {hi:+.1f}%]  "
              f"[{'significantly > 0' if lo > 0 else 'includes 0 - NOT significant'}]")

        # B3: forward model (Option B) still fails to beat naive - negative result reproduces
        df = pd.read_csv(os.path.join(feat_dir, f"{T}_features.csv"), dtype=str, keep_default_na=False)
        s = pd.read_csv(os.path.join(feat_dir, f"{T}_split_index.csv"), dtype=str, keep_default_na=False)
        df = df.merge(s.rename(columns={"fa": "fa_fa"})[["fa_fa", "split"]], on="fa_fa", how="left")
        df["sensor_type"] = T
        df["_t"] = num(df["final_pct_dev"])
        av = set(df.columns)
        nb = filter_to_available(NUMERIC_FEATURES, av)
        mb_ = filter_to_available(MISSING_INDICATORS, av)
        cb = filter_to_available([x for x in CATEGORICAL_FEATURES if x != "sensor_type"], av)
        for col in nb + mb_:
            df[col] = num(df[col])
        e = df[(df.train_eligible.astype(str) == "True") & df._t.notna()]
        trB, teB = e[e.split == "train"], e[e.split == "test"]
        baseB = float(np.mean(np.abs(teB._t.values - trB._t.mean())))
        pB = build_pipeline(build_preprocessor(nb, mb_, cb), Ridge(alpha=10))
        pB.fit(trB[nb + mb_ + cb], trB._t.values)
        maeB = float(np.mean(np.abs(teB._t.values - pB.predict(teB[nb + mb_ + cb]))))
        if T == "PCA":
            verdict = "negative result REPRODUCES" if maeB >= baseB else "PCA model beats naive - INVESTIGATE, contradicts documented finding!"
        else:
            verdict = "modest signal - consistent with documented PCS finding" if maeB < baseB else "no signal - consistent with documented findings"
        print(f"  B3 forward model check: naive {baseB:.5f} vs model {maeB:.5f}  [{verdict}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", default="Outputs/by_type")
    ap.add_argument("--models-dir", default="Outputs/models")
    ap.add_argument("--roles", default="Outputs/column_roles.csv")
    ap.add_argument("--cutoff", default="2018-10-01")
    ap.add_argument("--nperm", type=int, default=19)
    ap.add_argument("--nboot", type=int, default=500)
    args = ap.parse_args()
    fails = part_a(args.feat_dir, args.models_dir, args.roles, args.cutoff)
    part_b(args.feat_dir, args.nperm, args.nboot)
    print(f"\n=========== DONE. Hard failures in Part A: {fails} ===========")


if __name__ == "__main__":
    main()