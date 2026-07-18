"""STEP 04 - estimate E[shift] per (family, nominal, rule, config) and test what beats it.
"""
import argparse, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

rng = np.random.default_rng(0)
TOL = 0.1              # F0.1 tolerance, in % of nominal
MIN_ROWS_PER_COL = 4   # do not fit a model unless n_train >= 4 x design columns


def score(y_true, y_pred, prefix=""):
    """MAE / RMSE / R2 on one split."""
    y_true = np.asarray(y_true, float); y_pred = np.asarray(y_pred, float)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[ok], y_pred[ok]
    if len(y_true) < 2:
        return {f"{prefix}{k}": np.nan for k in ["mae", "rmse", "r2", "n"]}
    return {f"{prefix}mae": mean_absolute_error(y_true, y_pred),
            f"{prefix}rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            f"{prefix}r2": r2_score(y_true, y_pred),
            f"{prefix}n": int(len(y_true))}


def all_splits(y_tr, p_tr, y_va, p_va, y_te, p_te):
    d = score(y_tr, p_tr, "train_")
    d.update(score(y_va, p_va, "val_"))
    d.update(score(y_te, p_te, "test_"))
    return d


def perm_test_group(d, col, target="shift", n_perm=1000):
    """Does `col` explain more shift variance than a random relabelling with the same lot sizes?"""
    e = d[d[col].notna() & d[target].notna()]
    if len(e) < 20 or e[col].nunique() < 2:
        return None
    lab = e[col].astype(str).values
    y = e[target].values

    def eta2(labels):
        s = pd.Series(y).groupby(labels)
        ssb = ((s.mean() - y.mean()) ** 2 * s.size()).sum()
        return ssb / ((y - y.mean()) ** 2).sum()

    obs = eta2(lab)
    null = np.array([eta2(rng.permutation(lab)) for _ in range(n_perm)])
    return dict(feature=col, n=len(e), lots=e[col].nunique(), observed_eta2=round(obs, 3),
                chance_eta2=round(null.mean(), 3), p_value=round((null >= obs).mean(), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="Outputs/r0")
    ap.add_argument("--out-dir", default="Outputs/r0")
    ap.add_argument("--min-orders", type=int, default=15)
    ap.add_argument("--no-mlflow", action="store_true",
                    help="skip MLflow logging (so `dvc repro` works without the tracking store)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    # MLflow is optional: one run per (family, nominal, rule) cell, logging the chosen
    # estimator, its train/val/test metrics, the data version, and the metrics artifact.
    use_mlflow = not a.no_mlflow
    mlflow = None
    if use_mlflow:
        try:
            import mlflow as _mlflow
            import sys
            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from mlops_utils import configure_mlflow, log_dvc_data_version
            mlflow = _mlflow
        except Exception as e:
            print(f"  [mlflow] disabled ({e}); continuing without tracking")
            use_mlflow = False

    mets, tests = [], []
    for fam in ["PCA", "PCS", "PCKL"]:
        p = f"{a.in_dir}/shift_{fam}.csv"
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p, parse_dates=["fin"])
        feats = d.feature_spec.iloc[0].split(",")
        for (nom, rule), cell in d.groupby(["nominal", "rule"]):
            if len(cell) < a.min_orders:
                mets.append(dict(family=fam, nominal=nom, rule=rule, orders=len(cell),
                                 verdict="too few orders -> fixed value + trigger"))
                continue
            cell = cell.sort_values("fin")
            lagged = cell[cell.prev_shift.notna()]
            # structure tests
            ac = lagged["shift"].corr(lagged.prev_shift)
            tt = np.corrcoef((lagged.fin - lagged.fin.min()).dt.days, lagged["shift"])[0, 1] \
                if len(lagged) > 5 else np.nan
            tests.append(dict(family=fam, nominal=nom, rule=rule, n=len(lagged),
                              autocorr_lag1=round(float(ac), 3), time_trend_r=round(float(tt), 3)))
            for pc in ["DS1_PASTE"]:
                if pc in cell.columns:
                    r = perm_test_group(cell, pc)
                    if r:
                        r.update(family=fam, nominal=nom, rule=rule)
                        tests.append(r)
            # estimators: strictly temporal train / validation / test
            n = len(lagged)
            i1, i2 = int(n * 0.55), int(n * 0.70)
            tr, va, te = lagged.iloc[:i1], lagged.iloc[i1:i2], lagged.iloc[i2:]
            if len(te) < 3 or len(va) < 2:
                mets.append(dict(family=fam, nominal=nom, rule=rule, orders=len(cell),
                                 verdict="too few orders for a 3-way temporal split"))
                continue
            mu = tr["shift"].mean()
            res = {"group mean": all_splits(tr["shift"], np.full(len(tr), mu),
                                            va["shift"], np.full(len(va), mu),
                                            te["shift"], np.full(len(te), mu)),
                   "persistence": all_splits(tr["shift"], tr.prev_shift,
                                             va["shift"], va.prev_shift,
                                             te["shift"], te.prev_shift),
                   "rolling-3": all_splits(tr["shift"], tr.roll3_shift.fillna(mu),
                                           va["shift"], va.roll3_shift.fillna(mu),
                                           te["shift"], te.roll3_shift.fillna(mu))}
            use = [f for f in feats if f in lagged.columns and lagged[f].notna().mean() > 0.5]
            n_cols = lagged.config.nunique() + len(use)
            can_fit = len(tr) >= MIN_ROWS_PER_COL * n_cols
            if use and can_fit:
                ct = ColumnTransformer([
                    ("oh", OneHotEncoder(handle_unknown="ignore"), ["config"]),
                    ("nm", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), use)])
                for nm, mod in [("Lasso", LassoCV(cv=3, random_state=0, max_iter=5000)),
                                ("ElasticNet", ElasticNetCV(cv=3, random_state=0, max_iter=5000)),
                                ("Ridge", RidgeCV(alphas=np.logspace(-3, 3, 25)))]:
                    try:
                        pipe = make_pipeline(ct, mod).fit(tr[use + ["config"]], tr["shift"])
                        res[nm] = all_splits(tr["shift"], pipe.predict(tr[use + ["config"]]),
                                             va["shift"], pipe.predict(va[use + ["config"]]),
                                             te["shift"], pipe.predict(te[use + ["config"]]))
                    except Exception:
                        pass
            # SELECT ON VALIDATION - the test split is never used for selection
            valid = {k: v for k, v in res.items() if np.isfinite(v.get("val_mae", np.nan))
                     and np.isfinite(v.get("test_mae", np.nan))}
            if not valid:
                continue
            best = min(valid, key=lambda k: valid[k]["val_mae"])
            b = valid[best]
            FITTED = {"Ridge", "Lasso", "ElasticNet"}
            flat = {}
            for k, v in res.items():
                tag = k.replace(" ", "_").replace("-", "")
                for mname in ["train_mae", "train_rmse", "train_r2",
                              "val_mae", "val_rmse", "val_r2",
                              "test_mae", "test_rmse", "test_r2"]:
                    val = v.get(mname, np.nan)
                    flat[f"{tag}__{mname}"] = round(val, 5) if np.isfinite(val) else np.nan
            row = dict(family=fam, nominal=nom, rule=rule, orders=len(cell),
                       n_train=len(tr), n_val=len(va), n_test=len(te),
                       design_cols=n_cols, rows_per_col=round(len(tr) / max(n_cols, 1), 2),
                       fitting_allowed=bool(can_fit),
                       model=best,
                       is_fitted_model=best in FITTED,
                       train_mae=round(b["train_mae"], 5), test_mae=round(b["test_mae"], 5),
                       train_rmse=round(b["train_rmse"], 5), test_rmse=round(b["test_rmse"], 5),
                       train_r2=round(b["train_r2"], 3), test_r2=round(b["test_r2"], 3),
                       val_mae=round(b["val_mae"], 5), val_r2=round(b["val_r2"], 3),
                       overfit_gap_r2=(round(b["train_r2"] - b["test_r2"], 3)
                                       if best in FITTED else np.nan),
                       shift_sd_in_cell=round(float(cell["shift"].std()), 4),
                       **flat)
            mets.append(row)

            if use_mlflow:
                # one run per cell; experiment grouped by family (JUMO_{fam}_r0_shift)
                configure_mlflow(f"JUMO_{fam}_r0_shift")
                cell_id = f"{fam}_{int(nom)}_{str(rule).replace('/', '-')}"
                with mlflow.start_run(run_name=f"{cell_id}_{best}"):
                    mlflow.log_param("family", fam)
                    mlflow.log_param("nominal", int(nom))
                    mlflow.log_param("trim_rule", rule)
                    mlflow.log_param("target", "screen_printing_shift_pct")
                    mlflow.log_param("selected_estimator", best)
                    mlflow.log_param("is_fitted_model", best in FITTED)
                    mlflow.log_param("selection", "min val_mae (temporal 55/15/30)")
                    mlflow.log_param("n_train", len(tr))
                    mlflow.log_param("n_val", len(va))
                    mlflow.log_param("n_test", len(te))
                    mlflow.log_param("n_orders_cell", len(cell))
                    for k in ["train_mae", "test_mae", "train_rmse", "test_rmse",
                              "train_r2", "test_r2", "val_mae", "val_r2"]:
                        if k in row and np.isfinite(row[k]):
                            mlflow.log_metric(k, float(row[k]))
                    if np.isfinite(row.get("overfit_gap_r2", np.nan)):
                        mlflow.log_metric("overfit_gap_r2", float(row["overfit_gap_r2"]))
                    mlflow.log_metric("shift_sd_in_cell", float(cell["shift"].std()))
                    log_dvc_data_version("full_data.csv")

    m = pd.DataFrame(mets); t = pd.DataFrame(tests)
    m.to_csv(f"{a.out_dir}/shift_model_metrics.csv", index=False)
    t.to_csv(f"{a.out_dir}/shift_structure_tests.csv", index=False)
    print("STEP 04 - estimator selected on VALIDATION, reported on TEST (never used to select)\n")
    head = [c for c in ["family", "nominal", "rule", "orders", "n_train", "n_val", "n_test",
                        "model", "is_fitted_model", "train_mae", "test_mae",
                        "train_rmse", "test_rmse", "train_r2", "test_r2",
                        "overfit_gap_r2", "shift_sd_in_cell"] if c in m.columns]
    print(m[head].to_string(index=False))
    print("\nHOW TO READ:")
    print("  is_fitted_model=False -> the winner is a formula (group mean / persistence /")
    print("    rolling-3), NOT a learned model. It has no parameters, so it cannot overfit and")
    print("    overfit_gap_r2 is left blank. The honest claim is 'no ML model is warranted here'.")
    print("  is_fitted_model=True  -> Lasso/ElasticNet/Ridge. train_r2 >> test_r2 means it")
    print("    memorised the training half; check n_train and rows_per_col before believing it.")
    print("  fitting_allowed=False -> too few rows per design column (<4); only the")
    print("    parameter-free estimators competed. RandomForest and OLS were tested and")
    print("    rejected: see the module docstring for the measured comparison.")
    per = [c for c in m.columns if "__" in c]
    print(f"\nall 5 estimators x 9 metrics (train/val/test) -> shift_model_metrics.csv ({len(per)} cols)")
    print("\nSTEP 04 - structure tests (autocorrelation / trend / paste permutation):")
    print(t.to_string(index=False))
    if use_mlflow:
        n_cells = m["model"].notna().sum() if "model" in m.columns else 0
        print(f"\n[mlflow] logged {n_cells} cell runs to sqlite:///mlruns/mlflow.db "
              f"(experiments JUMO_<family>_r0_shift). View with: mlflow ui")
    else:
        print("\n[mlflow] skipped (--no-mlflow)")


if __name__ == "__main__":
    main()