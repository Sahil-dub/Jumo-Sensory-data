# JUMO Laser Trimming - choosing the NC so sensors land on nominal

Platinum sensors must reach Selektion within **0.1 %** of nominal (100, 500, 1000 ohm). The
operator sets the **NC**, which decides where the laser aims - but it must be set before the
screen-printing pastes move the resistance one last time. This project measures that shift per
product and picks the NC that cancels it.

```
R0 at Selektion = nominal x (1 + NC/100) + shift        ->        NC* = - E[shift] / slope
```

The laser trims to exactly what the NC asks (corr 0.996, slope 1.007, measured on 822 orders);
the shift is measured per (family, nominal, trim rule). Nothing is pooled.

**Team 5 - Hochschule Fulda - Partner: JUMO GmbH**

## Key results
- PCS @ 1000 (config 1.1302.10): **8.5 %** yield at NC=0 vs **95.8 %** at NC*.
- Operators already match NC* within 0.01-0.03 %; the system formalises their knowledge, it does
  not beat their yield.
- No ML model warranted for most cells: persistence wins 6 of 9; Lasso/ElasticNet win 2 (PCA @
  100 test R2 0.634). RandomForest and OLS tested and rejected.
- Some cells are variance-limited (PCS @ 500 caps near 58 %) - a paste-process finding.

## Reproduce

```bash
git clone <repo> && cd TeamProject-JUMO-Data
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt
```

**Credentials.** Three services are used. Keys are shared with the assessor separately and are
never committed. Only R2 is required to reproduce the pipeline; Supabase and Neon are optional.

```bash
# 1. Cloudflare R2 (REQUIRED) - pulls the raw data via DVC
dvc remote modify --local r2 access_key_id     <R2_KEY_ID>
dvc remote modify --local r2 secret_access_key <R2_SECRET>
dvc pull

# 2. Supabase (OPTIONAL) - only to rebuild full_data.csv from the source view.
#    dvc repro rebuilds it locally without this, so it is not needed to reproduce.
#    put in a git-ignored .env:  SUPABASE_DB_PASSWORD=<password>

# 3. Neon (OPTIONAL) - only to run the demo against the live database.
#    the demo falls back to local CSVs without it.
#    put in a git-ignored .env:  NEON_DATABASE_URL=postgresql://<user>:<pw>@<host>/<db>
```

The `--local` flag writes to `.dvc/config.local` (git-ignored). The `.env` file is git-ignored.

```bash
# run the pipeline (needs only R2 + dvc pull above)
dvc repro r0_06_yield_lookup                                   # runs r0_00 -> r0_06
python src/r0/05_validate.py --in-dir Outputs/r0               # integrity checks -> PASS
python src/r0/03_shift_model.py --in-dir Outputs/r0 --out-dir Outputs/r0 --min-orders 15   # MLflow
python src/r0/07_eda.py --in-dir Outputs/r0 --fig-dir Outputs/r0/figures
python src/r0/07b_heatmaps_separate.py --in-dir Outputs/r0 --fig-dir Outputs/r0/figures
```

## Run the demo

```bash
# option A - against local CSVs (no Neon needed)
set DEMO_DATA_DIR=Outputs/r0 && streamlit run app.py

# option B - against Neon (needs NEON_DATABASE_URL in .env)
python src/load_to_neon.py     # publishes the tables
streamlit run app.py
```

Three sections: NC->yield calculator, live next-batch recommendation, measured-vs-estimated.
Collects no personal data.

## Pipeline (src/r0/)
| step | does |
|---|---|
| 00_build_full_data | rebuild the Supabase full_data view locally (37118 x 327, nothing dropped) |
| 01_split_by_sensor | split by family (PCA/PCS/PCKL/PCF), nothing dropped |
| 02_shift_features  | shift = sel_dev - ft_dev; lag by previous PROCESS_FINISHED; per-family features |
| 03_shift_model     | 6-estimator comparison, temporal val/test, MLflow-tracked |
| 04_nc_star         | NC* per order, causal |
| 05_validate        | leakage / causality / mechanism assertions |
| 06_yield_lookup    | nc_yield_lookup.csv - the table the demo reads |
| 07_eda / 07b       | eight analysis figures + separate per-family correlation heat maps |

Nominal from `tn_rptc` (100 % filled, unique per config); trim rule from `tn_laser_nachtrimmern`.
Scope: nominals 100/500/1000 = 847/862 orders (98.3 %).

## Stack
Python 3.10 (pandas, scikit-learn, scipy) - DVC + Cloudflare R2 - Supabase (build) - Neon (serve)
- MLflow - Streamlit. scikit-learn pinned 1.4.1.post1.

## Data & secrets
Raw JUMO data is proprietary and DVC-tracked, not in git. All keys live only in git-ignored
`.dvc/config.local` and `.env`; never committed, and never in the report.