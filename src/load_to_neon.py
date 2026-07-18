"""
load_to_neon.py - load the Bucket-1 datasets (feature tables + NCTr recommendations)
into the shared Neon Postgres database so the demo and teammates can query them.

Reads the connection string from the NEON_DATABASE_URL environment variable (kept in
.env, never committed). Does NOT load reporting artifacts (config_metrics, shap_*,
summaries) - those stay DVC-tracked files.

Run from the repo root:
  python src/load_to_neon.py
  python src/load_to_neon.py --feat-dir Outputs/by_type --models-dir Outputs/models
"""
import os
import argparse
import pandas as pd

try:
    from dotenv import load_dotenv          # optional convenience; .env auto-loaded if present
    load_dotenv()
except Exception:
    pass

from sqlalchemy import create_engine, text

# table_name -> relative path (filled per --feat-dir / --models-dir at runtime)
FEATURE_TABLES = {
    "pca_features": "PCA_features.csv",
    "pcs_features": "PCS_features.csv",
    "pckl_features": "PCKL_features.csv",
}
RECO_TABLES = {
    # Option A (the deliverable): direct NCTr prediction + calibrated uncertainty bands.
    "pca_recommendations": "PCA_optionA_recommendations_banded.csv",
    "pcs_recommendations": "PCS_optionA_recommendations_banded.csv",
    # PCKL uses the fixed-value approach (too little data for a model).
    "pckl_fixed_nctr": "PCKL_fixed_nctr.csv",
}

# Demo-support tables (measured context shown alongside each recommendation).
CONTEXT_TABLES = {
    "pca_yield_by_config": "PCA_yield_by_config.csv",
    "pcs_yield_by_config": "PCS_yield_by_config.csv",
    "pckl_yield_by_config": "PCKL_yield_by_config.csv",
    "nominal_by_config": "nominal_by_config.csv",
    "pca_explanations": "PCA_explanations.csv",
    "pcs_explanations": "PCS_explanations.csv",
    "nc_optimized_pca": "nc_optimized_PCA.csv",
    "nc_optimized_pcs": "nc_optimized_PCS.csv",
    "nc_optimized_pckl": "nc_optimized_PCKL.csv",
    "nc_fixed_pcf": "nc_fixed_PCF.csv",
    # --- R0 pipeline (NC -> shift -> R0 at Selektion) ---
    "nc_yield_lookup": "nc_yield_lookup.csv",          # powers the demo's NC -> yield calculator
    "nc_star_summary": "nc_star_summary.csv",          # per-cell NC* and expected yields
    "shift_model_metrics": "shift_model_metrics.csv",  # which shift estimator wins per cell
    "shift_structure_tests": "shift_structure_tests.csv",  # autocorr / trend / paste permutation
    "r0_coverage_report": "coverage_report.csv",       # per-family scope (orders total vs in 100/500/1000)
    # per-order shift tables: the demo reads these to draw the NC -> trim scatter
    "shift_pca": "shift_PCA.csv",
    "shift_pcs": "shift_PCS.csv",
    "shift_pckl": "shift_PCKL.csv",
    "shift_pcf": "shift_PCF.csv",
}


def get_engine():
    url = os.environ.get("NEON_DATABASE_URL")
    if not url:
        raise SystemExit("NEON_DATABASE_URL is not set. Add it to your .env file "
                         "(the Neon connection string, ending in ?sslmode=require).")
    # SQLAlchemy needs the 'postgresql+psycopg2://' scheme; accept either form.
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg2://", 1)
    return create_engine(url, pool_pre_ping=True)


def load_one(engine, table, path):
    if not os.path.exists(path):
        print(f"  SKIP {table}: {path} not found")
        return 0
    # read everything as text-safe then let pandas keep native types; chunked write
    df = pd.read_csv(path)
    df.to_sql(table, engine, if_exists="replace", index=False, chunksize=2000, method="multi")
    print(f"  loaded {table:30s} <- {os.path.basename(path)}  ({len(df)} rows, {df.shape[1]} cols)")
    return len(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", default="Outputs/by_type")
    ap.add_argument("--models-dir", default="Outputs/models")
    ap.add_argument("--context-dir", default="Outputs/models",
                    help="folder holding yield_by_config + nominal_by_config CSVs")
    args = ap.parse_args()

    engine = get_engine()
    # quick connectivity check with a clear message
    with engine.connect() as c:
        c.execute(text("SELECT 1"))
    print("Connected to Neon.")

    total = 0
    print("\nFeature tables:")
    for tbl, fname in FEATURE_TABLES.items():
        total += load_one(engine, tbl, os.path.join(args.feat_dir, fname))
    print("\nRecommendation tables:")
    for tbl, fname in RECO_TABLES.items():
        total += load_one(engine, tbl, os.path.join(args.models_dir, fname))

    print("\nContext tables (demo support):")
    for tbl, fname in CONTEXT_TABLES.items():
        total += load_one(engine, tbl, os.path.join(args.context_dir, fname))

    # show what's now in the database
    with engine.connect() as c:
        rows = c.execute(text(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema='public' ORDER BY table_name")).fetchall()
    print(f"\nDone. {total} total rows loaded. Tables now in Neon (public schema):")
    for r in rows:
        print("   -", r[0])


if __name__ == "__main__":
    main()