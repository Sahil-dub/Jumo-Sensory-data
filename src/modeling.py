"""
modeling.py - pure helper functions for building, evaluating, and reporting models.

No file I/O, no MLflow calls - just transformations and computations.
The runner (step05_baseline_model.py) orchestrates file loading, MLflow logging, and output.
"""
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor


# --- Column classification ---
# Physics measurements known before the laser fires
NUMERIC_FEATURES = [
    "schichtdicke", "schichtwiderstand", "sub_tk",
    "r0_pt_mean", "r20_pt_mean", "r0_yield_pt", "r20_yield_pt",
    "sputtertime", "zyklen", "o2process", "pdcprocess", "etchtime",
    "qty_substrat", "referenz_schichtdicke",
    "litho_temp", "litho_luftfeuchte",
    "target_nctr",           # candidate NCTr = forward-model INPUT
    "tempern",               # PCKL-only; NaN for PCA/PCS, imputed
]

# Missing indicators (already 0/1 integers)
MISSING_INDICATORS = [
    "litho_lackcharge__missing", "litho_luftfeuchte__missing",
    "litho_maskennr__missing", "litho_temp__missing",
    "referenz_schichtdicke__missing", "schichtwiderstand_gemessen__missing",
    "zyklen__missing",
    "tempern__missing",      # PCKL-only; filled with 0 for PCA/PCS
]

# Low-cardinality categoricals
CATEGORICAL_FEATURES = [
    "regime",                # Senvac / FHR / unknown
    "sensor_type",           # PCA / PCS / PCKL (added back during pooling)
    "sensor_group",          # the configuration key
    "target_hersteller",     # sputter target manufacturer (3 values)
    "sputter_anlagen_id",    # machine ID (2 values)
    "substrat_type_id",      # substrate type (12 values)
    "laser_zielwert_faktor", # trim target factor (5 values)
    "schichtdicke_gemessen", # thickness-measured flag Y/N (2 values)
]

# Columns NOT used in baseline (documented, can add in future iterations)
BASELINE_EXCLUDED = [
    "anlagen_anlagen_id",    # constant (-1), zero information
    "anlagen_arbeitsschritt",# process step indicator, not physics
    "sput_target",           # 125 values, too high cardinality for one-hot
    "litho_maskennr",        # 132 values, mask ID
    "litho_lackcharge",      # resist lot ID
    "substratcharge",        # substrate batch lot (78 values)
    "sputter_magazin",       # magazine ID
    "sputter_magazin_slot",  # slot position
    "sputter_run",           # 2241 values, too high for one-hot
    "magazin_start_date", "magazin_stop_date",   # dates, need temporal FE
    "run_start_date", "run_stop_date",           # dates, need temporal FE
]

BOOKKEEPING = [
    "fa_fa", "sub_substrat_id", "laser_process_date",
    "is_test_order", "flag_impossible_outcome", "flag_extreme_nctr",
    "train_eligible",
]

TARGET = "final_pct_dev"


def filter_to_available(columns, available):
    """Keep only columns that actually exist in the dataframe."""
    return [c for c in columns if c in available]


def build_preprocessor(numeric_cols, missing_cols, categorical_cols):
    """Build a ColumnTransformer that handles numeric and categorical features.

    Numeric: median imputation (handles NaN from pooling + sparse columns) + standard scaling.
    Missing indicators: pass through as-is (already 0/1, impute 0 for safety).
    Categorical: impute 'missing' for NaN + one-hot encode (handle_unknown='ignore'
    so unseen categories at test time don't crash)."""
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    missing_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value=0)),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric_cols),
        ("mi", missing_pipe, missing_cols),
        ("cat", categorical_pipe, categorical_cols),
    ], remainder="drop")


def build_pipeline(preprocessor, model):
    """Wrap preprocessor + model into one Pipeline (anti-leakage guarantee)."""
    return Pipeline([
        ("preprocess", preprocessor),
        ("model", model),
    ])


def get_baseline_models():
    """Return dict of model_name -> (model_object, params_to_log).
    Two interpretable baselines: Ridge (linear) and Random Forest."""
    return {
        "Ridge": (
            Ridge(alpha=1.0),
            {"model": "Ridge", "alpha": 1.0}
        ),
        "RandomForest": (
            RandomForestRegressor(
                n_estimators=200, max_depth=12, min_samples_leaf=5,
                random_state=42, n_jobs=-1
            ),
            {"model": "RandomForest", "n_estimators": 200,
             "max_depth": 12, "min_samples_leaf": 5}
        ),
    }


def tolerance_class(pct_dev):
    """Assign tolerance class from percentage deviation."""
    a = np.abs(pct_dev)
    return np.where(a <= 0.1, "F0.1",
           np.where(a <= 0.15, "F0.15",
           np.where(a <= 0.3, "F0.3", "out")))


def compute_metrics(y_true, y_pred):
    """Core regression + tolerance metrics."""
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    # tolerance class of the PREDICTED deviation
    pred_classes = tolerance_class(y_pred)
    true_classes = tolerance_class(y_true)
    f01 = np.mean(pred_classes == "F0.1") * 100
    f015 = np.mean(np.isin(pred_classes, ["F0.1", "F0.15"])) * 100
    f03 = np.mean(np.isin(pred_classes, ["F0.1", "F0.15", "F0.3"])) * 100
    # also: what % of predictions land in the SAME class as the true value
    class_accuracy = np.mean(pred_classes == true_classes) * 100
    return {
        "mae_pct": round(mae, 5),
        "rmse_pct": round(rmse, 5),
        "pred_yield_F01": round(f01, 1),
        "pred_yield_F015": round(f015, 1),
        "pred_yield_F03": round(f03, 1),
        "tol_class_accuracy": round(class_accuracy, 1),
    }


def metrics_by_group(y_true, y_pred, groups, group_col_name="group"):
    """Compute metrics sliced by a grouping column (sensor_type or sensor_group)."""
    results = []
    for g in sorted(groups.unique()):
        mask = groups == g
        if mask.sum() == 0:
            continue
        m = compute_metrics(y_true[mask], y_pred[mask])
        m[group_col_name] = g
        m["n_test"] = int(mask.sum())
        results.append(m)
    return pd.DataFrame(results)
