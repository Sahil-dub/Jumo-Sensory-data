"""
build_canonical.py  --  Step 1: build the frozen, canonical modeling table.
"""
import os
import re
import argparse
import urllib.parse
import pandas as pd

MISSING = {"", "null", "NULL", "nan", "NaN", "None"}

# --- Supabase connection (host/user/port match your supabase.py pooler endpoint) ---
DB_USER = "postgres.anzztcifbeyyvfxvtfjm"
DB_HOST = "aws-0-eu-west-1.pooler.supabase.com"
DB_PORT = "6543"
DB_NAME = "postgres"
DB_VIEW = "full_data"

# ---------------------------------------------------------------------------
def clean(series):
    """Map the various 'missing' encodings to a real NaN."""
    return series.where(~series.astype(str).str.strip().isin(MISSING))

def to_num(series):
    return pd.to_numeric(clean(series), errors="coerce")

# ---------------------------------------------------------------------------
def fetch_from_supabase(out_csv, view=DB_VIEW, chunksize=50_000):
    """Stream the Supabase view to a local CSV. Password comes ONLY from .env."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        raise SystemExit("Missing dependency: pip install python-dotenv sqlalchemy psycopg2-binary")
    from sqlalchemy import create_engine, text

    load_dotenv()  # reads .env in the current working directory
    pw = os.environ.get("SUPABASE_DB_PASSWORD")
    if not pw:
        raise SystemExit("SUPABASE_DB_PASSWORD not found. Put it in a .env file (no quotes).")
    enc = urllib.parse.quote_plus(pw)
    url = f"postgresql+psycopg2://{DB_USER}:{enc}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    engine = create_engine(url)

    print(f"Connecting to Supabase and streaming view '{view}' -> {out_csv} ...")
    first, rows = True, 0
    with engine.connect().execution_options(stream_results=True) as conn:
        for chunk in pd.read_sql(text(f"SELECT * FROM {view}"), conn, chunksize=chunksize):
            chunk.to_csv(out_csv, index=False, mode="w" if first else "a", header=first)
            first = False
            rows += len(chunk)
            print(f"  wrote {rows} rows...")
    if rows == 0:
        raise SystemExit(f"View '{view}' returned 0 rows -- check the view name/connection.")
    print(f"Extracted {rows} rows.")
    if rows != 40275:
        print(f"  NOTE: expected 40275 rows; got {rows}. The Supabase view may differ "
              f"from the analyzed CSV -- run verify_join.py to check before trusting downstream.")
    return out_csv

# ---------------------------------------------------------------------------
def build(src_csv, out_dir):
    df = pd.read_csv(src_csv, dtype=str, keep_default_na=False, low_memory=False)
    n0 = len(df)

    # --- 1) rename the misleading columns (names lie: median->mean, variance->std)
    rename = {}
    for c in df.columns:
        new = c
        if "variance" in new: new = new.replace("variance", "std")
        if "median"   in new: new = new.replace("median", "mean")
        if new != c: rename[c] = new
    assert len(set(rename.values()) & set(df.columns)) == 0, "rename collision!"
    assert len(rename.values()) == len(set(rename.values())), "duplicate renamed names!"
    df = df.rename(columns=rename)

    # --- 2) canonical sensor identity from the part-number master
    df["sensor_type"]  = clean(df["tn_typtc"])
    df["sensor_group"] = clean(df["tn_typtca"])

    # --- 3) filter to real substrates (drop orphan/test rows with no substrate)
    mask = clean(df["sub_substrat_id"]).notna().to_numpy()
    df = df.loc[mask].reset_index(drop=True)
    n_real = len(df)

    # --- 4) target NCTr (apply the trim-type switch)
    base = to_num(df["laser_nominalvaluecorrection"])
    nt   = to_num(df["laser_nt_nominalvaluecorrection"])
    use_nt = df["tn_laser_nachtrimmern"].astype(str).str.strip().eq("NT/NM") & nt.notna()
    df["target_nctr"]   = base.where(~use_nt, nt)
    df["target_source"] = use_nt.map({True: "nt_nominalvaluecorrection",
                                      False: "nominalvaluecorrection"})

    # --- 5) outcome: final resistance at Selektion, type-aware
    r0_n, r0_s, r0_w = to_num(df["sel_r0_n_avg"]), to_num(df["sel_r0_s_avg"]), to_num(df["sel_r0_w_avg"])
    is_pcs = df["sensor_type"].eq("PCS")
    outcome = r0_n.copy()
    outcome = outcome.where(~is_pcs, r0_s.where(r0_s.notna(), r0_w))
    df["outcome_r0_selektion"] = outcome
    df["outcome_source"] = "r0_n_avg"
    df.loc[is_pcs & r0_s.notna(), "outcome_source"] = "r0_s_avg"
    df.loc[is_pcs & r0_s.isna() & r0_w.notna(), "outcome_source"] = "r0_w_avg(fallback)"
    df.loc[df["outcome_r0_selektion"].isna(), "outcome_source"] = "(none)"

    # --- 6) ROLE MANIFEST = feature whitelist
    cols = list(df.columns)
    role, reason = {}, {}
    def tag(c, r, why): role[c] = r; reason[c] = why

    ID_KEYS = {"sub_substrat_id","sub_fa_id","fa_fa_id","fa_fa","sd_fa","sel_fa",
               "fa_teilenummer","fa_teilenummer_id","tn_teilenummer","tn_teilenummer_id",
               "laser_id","laser_substrat_id","sputter_id","sput_substrat_id",
               "sensortyp_id","probcard_id","source_fa_id","split_fa_counter"}
    CANON   = {"sensor_type","sensor_group"}
    TARGET  = {"target_nctr","target_source","laser_nominalvaluecorrection",
               "laser_nt_nominalvaluecorrection","laser_n_nominalvaluecorrection","tn_laser_nachtrimmern"}
    OUTCOME_PAT = re.compile(r"^sel_(r0|r20|r80|tk)_(n|s|w|kel)|^tk_gemessen|selektion_zustand|^outcome_")
    PII     = {"laser_operator","nt_operator","n_operator","sputtern_operator","user_name"}
    REDUND  = {"fa_teilebezeichnung","fa_typtc","fa_typtca","sd_typtca","fa_type",
               "sensortyp","tn_typtc","tn_typtca"}
    PRE_PREFIX = ("schichtdicke","schichtwiderstand","referenz_schichtdicke","sputtertime",
                  "sputter_zeit","zyklen","tempern","o2process","pdcprocess","target_hersteller",
                  "sput_target","substratcharge","substrat_type_id","sub_tk","etchtime",
                  "litho_","sputter_anlagen_id","sputter_run","sputter_magazin",
                  "magazin_start_date","magazin_stop_date","run_start_date","run_stop_date")
    PRE_EXACT  = {"qty_substrat","selektion_anlagen_id","laser_anlagen_id",
                  "anlagen_anlagen_id","anlagen_arbeitsschritt","laser_zielwert_faktor",
                  "litho_maskennr"}
    PT_PAT = re.compile(r"^(r0|r20)_(pt_mean|std_pt_mean|yield_pt)$")
    FT_PAT = re.compile(r"^(r0|r20)_(ft_mean|std_ft_mean|ft_yield|yield_ft)$")
    POST_PREFIX = ("nt_","n_","ds1_","ds2_","gs_","sd_","planned_laser",
                   "laser_t","laser_nt","laser_nm","laser_trimmzeit","laser_nachtrimmzeit",
                   "laser_trimm_datensatz","laser_probcard","laser_input_qty",
                   "laser_magazin","trimm_","nachtrimm_","trimmen_","trimmkorrekturwert",
                   "trimmkontrolle","zorn1","zorn2","zorn3","korrekturfaktor")
    META_PREFIX = ("date_","fa_created","fa_updated","fa_finished","tn_created","tn_updated",
                   "sel_created","sel_updated","sub_created","laser_created",
                   "laser_process_date","laser_process_finished","start_auftrag",
                   "liefertermin","liefermenge","lagerfach","lagort","lagaf","status",
                   "fertigungshinweis","process_unit","bearbeitungsnummer",
                   "fehler_","bemerkung","pcs_stueckzahlen_bem","sub_bemerkung",
                   "fa_bemerkung","fa_target_start","fa_target_qty","laser_lad_version",
                   "tn_zusatz","stuckzahl_reihe","wep_count_mic")
    # sensor-count columns (both correct + 'snesor' typo); left as review to classify deliberately
    COUNT_PAT = re.compile(r"count_s[ne]+sor")

    for c in cols:
        if   c in CANON:                tag(c,"canonical","authoritative sensor identity (part number)")
        elif c in TARGET:               tag(c,"target","NCTr target / switch")
        elif OUTCOME_PAT.search(c):     tag(c,"outcome","Selektion final measurement = label, not a feature")
        elif c in PII:                  tag(c,"exclude_pii","personal data (operator/user) - GDPR")
        elif c in REDUND:               tag(c,"exclude_redundant","free-text or duplicate type column - use canonical")
        elif c in ID_KEYS:              tag(c,"id_key","identifier/join/split key - not a feature")
        elif PT_PAT.search(c):          tag(c,"feature_prelaser","laser pre-test (before trim)")
        elif FT_PAT.search(c):          tag(c,"exclude_leakage","laser final-test (after trim) - result of NC")
        elif c.startswith(POST_PREFIX): tag(c,"exclude_leakage","measured after the laser/screen-print step")
        elif COUNT_PAT.search(c):       tag(c,"review","sensor count - confirm whether known at laser time")
        elif c.startswith(PRE_PREFIX) or c in PRE_EXACT:
                                        tag(c,"feature_prelaser","known before the laser fires")
        elif c.startswith(META_PREFIX): tag(c,"meta","timestamp/admin/free-note - not a model feature")
        else:                           tag(c,"review","spec/unknown code - confirm with data dictionary before use")

    roles = pd.DataFrame({"column": cols,
                          "role": [role[c] for c in cols],
                          "reason": [reason[c] for c in cols]}).sort_values(["role","column"])

    # --- 7) write outputs
    out_dir = "Outputs"
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(f"{out_dir}/modeling_table.csv", index=False)
    roles.to_csv(f"{out_dir}/column_roles.csv", index=False)

    n_target  = df["target_nctr"].notna().sum()
    n_outcome = df["outcome_r0_selektion"].notna().sum()
    usable = df[df["target_nctr"].notna() & df["outcome_r0_selektion"].notna()]
    eff_orders = clean(usable["fa_fa"]).nunique()
    rc = roles["role"].value_counts()
    type_counts = df["sensor_type"].value_counts(dropna=False)

    md = f"""# Data Contract - JUMO Laser-Trimming (frozen modeling table)

_Generated by build_canonical.py. Re-run to regenerate._

## Grain
One row per **real substrate**. Source join had {n0} rows; after dropping orphan/test
rows with no substrate, **{n_real} rows** remain.

## Sensor identity (authoritative)
- `sensor_type`  = `tn_typtc`  (from the part number / Teilenummer master)
- `sensor_group` = `tn_typtca` (geometry+resistance+material; wire length stripped -> process group)
- Free-text `fa_teilebezeichnung` is a placeholder for many orders (one string -> 132
  part numbers / 4 types) and is NOT used. Derived columns (new_sensor_type/new_dimension)
  are rejected. *Pending professor confirmation.*

Sensor-type counts:
{type_counts.to_string()}

## Target (NCTr)
- `target_nctr` = `nominalvaluecorrection`, switched to `nt_nominalvaluecorrection`
  when `laser_nachtrimmern == 'NT/NM'`. Rows with a usable target: **{n_target}**.

## Outcome (final resistance at Selektion) - type-aware
- PCA -> `r0_n_avg`; PCS -> `r0_s_avg` (fallback `r0_w_avg`). Column: `outcome_r0_selektion`.
- "N/A is not missing": N/S/W columns are structurally empty by type - do NOT impute across them.
- Rows with a usable outcome: **{n_outcome}**.

## Effective supervised dataset
- Rows with BOTH target and outcome, nested in **{eff_orders} production orders**.
- **Split train/test by FA (order) AND by time. Never split by substrate.**

## Column renames (misleading per JUMO supplemental)
- `*_median` -> `*_mean`   |   `*_variance` -> `*_std`

## Column roles (feature whitelist) - see column_roles.csv
{rc.to_string()}

### Leakage exclusions (must NOT be model inputs)
All `*_ft_*` (post-trim), the `nt_*`/`n_*` blocks, and screen-print columns
(`ds1_/ds2_/gs_/sd_`) - the paste is unknown when NC is set. Operator/user columns excluded as PII.

### TODO before modeling
- Review the **{int(rc.get('review',0))}** `review` columns against a JUMO data dictionary.
- Confirm PCS outcome (S vs W) and the sensor-identity decision with the professor.
"""
    with open(f"{out_dir}/data_contract.md", "w") as f:
        f.write(md)

    print(f"rows: {n0} -> {n_real} (real substrates)")
    print(f"usable supervised rows (target & outcome): {len(usable)} in {eff_orders} orders")
    print("\nrole counts:\n" + rc.to_string())
    print(f"\nwrote: {out_dir}/modeling_table.csv, column_roles.csv, data_contract.md")

# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Build the canonical modeling table + data contract.")
    ap.add_argument("--source", choices=["csv","supabase"], default="csv",
                    help="Read a local CSV (default) or pull the Supabase view first.")
    ap.add_argument("--src-csv", default="full_data.csv",
                    help="Path to full_data.csv (csv mode), or output path for the extract (supabase mode).")
    ap.add_argument("--out-dir", default=".", help="Where to write the outputs.")
    args = ap.parse_args()

    if args.source == "supabase":
        fetch_from_supabase(args.src_csv)   # writes full_data.csv at --src-csv
    build(args.src_csv, args.out_dir)

if __name__ == "__main__":
    main()
