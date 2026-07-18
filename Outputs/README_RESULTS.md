# Results Guide — where to find what

The DVC pipeline writes everything into `Outputs/by_type/` and `Outputs/models/`.
Files must stay where they are (DVC stages reference these exact paths). This guide
tells you what each file means and the order to read them. For a browsable, foldered
copy of the headline results, run: `python src/make_results_browser.py`

---

## Start here — the 5 headline files

1. `models/optionA_nctr_summary.json` — THE final model (Option A: predict NCTr).
   Test MAE, R², and skill vs naive baseline per sensor type. PCA +35%, PCS +38%.
2. `models/optionA_uncertainty_summary.json` — how much to trust each recommendation.
   Calibrated band coverage (measured ~85–89%, honestly below the nominal 90%).
3. `models/shift_model_summary.json` — WHY Option A works and the forward model can't:
   the screen-printing shift is config-driven (PCA +76%, PCKL +84%; PCS unmodelable).
4. `models/yield_summary.json` — the production KPI. Measured Selektion yield per
   type/era; low-yield configs. Key exhibit: 1.1503.07 (flagged by our models) really
   loses ~half its sensors.
5. `data_contract.md` — the frozen data decisions everything is built on.

---

## Final model (Option A — the deliverable)

| File | What it tells you |
|---|---|
| `models/{T}_optionA_metrics.csv` | Ridge vs RF, train/test MAE/RMSE/R², skill vs naive |
| `models/{T}_optionA_per_config.csv` | per-configuration honesty: where the model wins/loses |
| `models/{T}_optionA_predictions.csv` | actual vs predicted NCTr, every test substrate |
| `models/{T}_optionA_recommendations_banded.csv` | recommendation + uncertainty band + low-confidence flag (what the demo reads) |
| `models/{T}_optionA_uncertainty.csv` | per-config band widths and flags |
| `models/{T}_optionA_shap_importance.csv` | which features drive the recommendation (SHAP) |
| `models/{T}_optionA_coef_importance.csv` | linear-coefficient cross-check |
| `models/optionA_explainability_summary.json` | top features + worked per-order examples |

## Negative result (Option B — kept as evidence, not the deliverable)

| File | What it tells you |
|---|---|
| `models/per_type_summary.json` | forward-model metrics (05a). Looks fine until baselined |
| `models/{T}_{Ridge,RandomForest}_config_metrics.csv` | per-config forward metrics |
| `models/standalone_vs_pooled.csv` | 05b: pooling beats per-config standalone models |
| `models/{T}_nctr_recommendations*.csv` | 07: inversion-based recommendations (superseded by Option A) |
| `models/{T}_*_shap_importance.csv`, `explainability_summary.json` | 06: forward-model SHAP |

Why it's "negative": no forward model beats predicting the mean for PCA (paste,
applied after the laser, dominates the outcome and is unknown at trim time).

## Professor's decision tree (the supporting investigations)

| File | Answers |
|---|---|
| `models/{T}_shift_metrics.csv`, `{T}_shift_predictions.csv` | tip (a): is the screen-printing shift modelable? |
| `models/nctr_to_sel_summary.json` | tip (b): does NCTr predict the selection outcome? |
| `models/PCKL_fixed_nctr.csv`, `PCKL_ml_trigger_status.csv`, `PCKL_fixed_value_summary.json` | point 2: PCKL fixed value + MLOps training trigger |
| `PCF_exclusion_argument.md` (repo root/docs) | point 3: why PCF is excluded, with verified numbers |
| `models/tolerance_class_summary.json` | secondary goal: tolerance-class prediction, honest limits |
| `models/{T}_yield_by_config.csv` | measured yield per configuration (overall + test era) |

## Data & features (the foundation)

| File | What it tells you |
|---|---|
| `column_roles.csv` | every column's role; the 92 leakage exclusions |
| `modeling_table.csv` / `modeling_table_flagged.csv` | canonical table (flagged = + row-quality flags) |
| `by_type/{T}_features.csv` | model-ready features per type |
| `by_type/{T}_split_index.csv` | the FA-grouped, time-based train/test split |
| `by_type/{T}_feature_audit.json` | which columns were dropped/kept in feature engineering and why |
| `by_type/{T}_raw.csv`, `by_type/PCF_raw.csv` | per-type raw slices (PCF: excluded from modeling) |

---

Naming key: `{T}` = PCA / PCS / PCKL. "optionA" = direct NCTr prediction (final model).
No "optionA" in the name and not in the tables above = Option B forward-model chain.