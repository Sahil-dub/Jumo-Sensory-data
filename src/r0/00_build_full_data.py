"""STEP 00 - build full_data.csv from the raw tables, matching the Supabase `full_data` view.
"""
import argparse, os
import pandas as pd

def pref(df, p):
    return df.rename(columns={c: f"{p}_{c.lower()}" for c in df.columns})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="Datasets")
    ap.add_argument("--out", default="full_data.csv")
    a = ap.parse_args()
    D = a.data_dir
    las = pd.read_excel(f"{D}/Laser.xlsx", engine="openpyxl")
    sub = pd.read_excel(f"{D}/Substrate.xls", engine="xlrd")
    fa  = pd.read_excel(f"{D}/Fertigungsauftrag.xls", engine="xlrd")
    sel = pd.read_excel(f"{D}/Selektion.xls", engine="xlrd")
    sie = pd.read_excel(f"{D}/Siebdruck.xls", engine="xlrd")
    spu = pd.read_excel(f"{D}/Sputtern.xls", engine="xlrd")
    tn  = pd.read_excel(f"{D}/Teilenummer.xls", engine="xlrd")

    for d in (las, sub, spu):
        d["_sid"] = d["SUBSTRAT_ID"].astype(str).str.strip()
    df = pref(las, "laser"); df["_sid"] = las["_sid"]
    s = pref(sub, "sub");    s["_sid"] = sub["_sid"]
    df = df.merge(s, on="_sid", how="left")
    df["_fa_id"] = df["sub_fa_id"].astype(str).str.strip()
    f = pref(fa, "fa");      f["_fa_id"] = fa["FA_ID"].astype(str).str.strip()
    df = df.merge(f, on="_fa_id", how="left")
    df["_tln"] = pd.to_numeric(df["fa_fa_teilenummer"], errors="coerce")
    t = pref(tn, "tn");      t["_tln"] = pd.to_numeric(tn["TEILENUMMER"], errors="coerce")
    df = df.merge(t, on="_tln", how="left")
    df["_fa"] = df["fa_fa"].astype(str).str.strip()
    se = pref(sel, "sel");   se["_fa"] = sel["FA"].astype(str).str.strip()
    df = df.merge(se, on="_fa", how="left")
    sd = pref(sie, "sd");    sd["_fa"] = sie["FA"].astype(str).str.strip()
    df = df.merge(sd, on="_fa", how="left")
    sp = pref(spu, "sput");  sp["_sid"] = spu["_sid"]
    df = df.merge(sp.drop_duplicates("_sid"), on="_sid", how="left")

    df = df.drop(columns=[c for c in df.columns if c.startswith("_")])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"STEP 00: full_data.csv = {len(df)} rows x {df.shape[1]} cols -> {a.out}")

if __name__ == "__main__":
    main()