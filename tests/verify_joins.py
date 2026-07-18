"""
verify_join.py  --  Reproducible integrity check for the JUMO laser-trimming join.

Run:  python verify_join.py
"""
import sys
import pandas as pd

# ---------------------------------------------------------------------------
# CONFIG: point this at your source files. Two layouts are supported:
#   - Excel (your real files):  set USE_EXCEL = True, DATA_DIR = "Datasets"
#   - CSV (if you exported):     set USE_EXCEL = False, DATA_DIR = "<csv dir>"
# ---------------------------------------------------------------------------
USE_EXCEL = True
DATA_DIR  = "Datasets"

EXCEL = {
    "teilenummer":       ("Teilenummer.xls",       "xlrd"),
    "fertigungsauftrag": ("Fertigungsauftrag.xls", "xlrd"),
    "substrate":         ("Substrate.xls",         "xlrd"),
    "sputtern":          ("Sputtern.xls",          "xlrd"),
    "laser":             ("Laser.xlsx",            "openpyxl"),
    "siebdruck":         ("Siebdruck.xls",         "xlrd"),
    "selektion":         ("Selektion.xls",         "xlrd"),
}

def load(name):
    if USE_EXCEL:
        fname, eng = EXCEL[name]
        df = pd.read_excel(f"{DATA_DIR}/{fname}", engine=eng, dtype=str)
    else:
        df = pd.read_csv(f"{DATA_DIR}/{name}.csv", dtype=str, keep_default_na=False)
    # normalise: lower-case columns, treat NaN/blank uniformly
    df.columns = df.columns.str.lower().str.strip()
    return df.fillna("")

def nonblank(s):
    return s.astype(str).str.strip().replace("nan", "") != ""

def is_unique(df, col):
    s = df[df[col].astype(str).str.strip() != ""][col]
    return s.nunique() == len(s), len(df), df[col].nunique()

def coverage(child, ck, parent, pk):
    c = child[nonblank(child[ck])]
    matched = c[ck].isin(set(parent[pk]))
    return len(c), int(matched.sum()), int((~matched).sum())

def main():
    t  = load("teilenummer")
    fa = load("fertigungsauftrag")
    su = load("substrate")
    sp = load("sputtern")
    la = load("laser")
    sd = load("siebdruck")
    se = load("selektion")

    line = "-" * 70
    print(line); print("1. KEY UNIQUENESS  (parent side must be unique -> no fan-out)"); print(line)
    checks = [("fertigungsauftrag", fa, "fa_id"), ("fertigungsauftrag", fa, "fa"),
              ("substrate", su, "substrat_id"), ("sputtern", sp, "substrat_id"),
              ("laser", la, "substrat_id"), ("siebdruck", sd, "fa"),
              ("selektion", se, "fa"), ("teilenummer", t, "teilenummer_id")]
    ok_all = True
    for tbl, df, col in checks:
        ok, n, u = is_unique(df, col)
        ok_all &= ok
        print(f"  {tbl:18s}.{col:14s} rows={n:6d} distinct={u:6d}  {'UNIQUE' if ok else '*** NOT UNIQUE ***'}")
    print(f"\n  => fan-out possible? {'NO (all parent keys unique)' if ok_all else 'YES - INVESTIGATE'}")

    print(line); print("2. FOREIGN-KEY COVERAGE"); print(line)
    fks = [("FA.teilenummer_id -> teilenummer", fa, "teilenummer_id", t, "teilenummer_id"),
           ("substrate.fa_id   -> FA",          su, "fa_id",          fa, "fa_id"),
           ("sputtern.substrat_id -> substrate",sp, "substrat_id",    su, "substrat_id"),
           ("laser.substrat_id -> substrate",   la, "substrat_id",    su, "substrat_id"),
           ("siebdruck.fa -> FA",               sd, "fa",             fa, "fa"),
           ("selektion.fa -> FA",               se, "fa",             fa, "fa")]
    for label, ch, ck, pa, pk in fks:
        nb, m, un = coverage(ch, ck, pa, pk)
        print(f"  {label:34s} keys={nb:6d} matched={m:6d} unmatched={un:5d}")

    print(line); print("3. TEST BATCHES & JOINED-ROW COMPOSITION"); print(line)
    n_test = (su["fa_id"].astype(str).str.strip() == "-1").sum()
    real   = su[su["fa_id"].astype(str).str.strip() != "-1"]
    fas_with_sub    = set(real["fa_id"])
    fas_without_sub = set(fa["fa_id"]) - fas_with_sub
    print(f"  substrate rows total            : {len(su)}")
    print(f"  test-batch substrates (fa_id=-1): {n_test}")
    print(f"  real substrates (linked to a FA): {len(real)}")
    print(f"  FAs with >=1 real substrate     : {len(fas_with_sub)}")
    print(f"  FAs with NO real substrate      : {len(fas_without_sub)}")
    print(f"  => FA-anchored join rows = {len(real)} + {len(fas_without_sub)} = {len(real)+len(fas_without_sub)}")

    print(line); print("4. EFFECTIVE SUPERVISED DATASET (what you can actually train on)"); print(line)
    fa_map = fa.set_index("fa_id")["fa"].to_dict()
    real = real.copy()
    real["fa"] = real["fa_id"].map(fa_map)
    has_sel = real["fa"].isin(set(se["fa"]))
    has_las = real["substrat_id"].isin(set(la["substrat_id"]))
    usable = real[has_sel & has_las]
    spo = usable.groupby("fa").size()
    print(f"  real substrates                         : {len(real)}")
    print(f"  ... whose order has a Selektion outcome : {int(has_sel.sum())}")
    print(f"  ... with BOTH laser NCTr AND Selektion  : {len(usable)}  <- supervised rows")
    print(f"  distinct production orders (FA) in those: {usable['fa'].nunique()}  <- effective N")
    if len(spo):
        print(f"  substrates per order: min={spo.min()} median={int(spo.median())} "
              f"max={spo.max()} mean={spo.mean():.1f}")
    print(line)
    print("REMINDER: split train/test by FA (order) AND by time. Never split by substrate.")
    print(line)

if __name__ == "__main__":
    main()