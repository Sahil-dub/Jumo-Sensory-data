"""
make_results_browser.py - build Outputs/results_browser/, a foldered COPY of the key
results so they are easy to browse and share. Originals stay untouched (DVC stages
reference the original paths; this script only copies).

Run from the repo root:  python src/make_results_browser.py
Re-run any time; it rebuilds the folder from the current outputs.
"""
import os
import shutil

SRC_MODELS = "Outputs/models"
SRC_ROOT = "Outputs"
DEST = "Outputs/results_browser"

TYPES = ["PCA", "PCS", "PCKL"]

GROUPS = {
    "01_final_model_optionA": (
        [f"{t}_optionA_{x}.csv" for t in TYPES for x in
         ["metrics", "per_config", "predictions", "recommendations_banded", "uncertainty"]]
        + [f"{t}_optionA_{x}_importance.csv" for t in TYPES for x in ["shap", "coef"]]
        + ["optionA_nctr_summary.json", "optionA_uncertainty_summary.json",
           "optionA_explainability_summary.json"]
    ),
    "02_shift_and_professor_branch": (
        [f"{t}_shift_{x}.csv" for t in TYPES for x in ["metrics", "predictions"]]
        + ["shift_model_summary.json", "nctr_to_sel_summary.json",
           "PCKL_fixed_nctr.csv", "PCKL_ml_trigger_status.csv",
           "PCKL_fixed_value_summary.json"]
    ),
    "03_yield_and_tolerance": (
        [f"{t}_yield_by_config.csv" for t in TYPES]
        + ["yield_summary.json", "tolerance_class_summary.json"]
    ),
    "04_optionB_negative_result": (
        ["per_type_summary.json", "standalone_vs_pooled.csv",
         "nctr_recommendation_summary.json", "explainability_summary.json"]
        + [f"{t}_{m}_config_metrics.csv" for t in TYPES for m in ["Ridge", "RandomForest"]]
        + [f"{t}_nctr_recommendations.csv" for t in TYPES]
        + [f"{t}_nctr_recommendations_by_order.csv" for t in TYPES]
        + [f"{t}_{m}_shap_importance.csv" for t in TYPES for m in ["Ridge", "RandomForest"]]
        + [f"{t}_Ridge_coef_importance.csv" for t in TYPES]
    ),
}
ROOT_FILES = {
    "00_read_me_first": ["data_contract.md", "column_roles.csv"],
}


def main():
    if os.path.exists(DEST):
        shutil.rmtree(DEST)
    copied, missing = 0, []
    for folder, names in GROUPS.items():
        d = os.path.join(DEST, folder)
        os.makedirs(d, exist_ok=True)
        for n in names:
            src = os.path.join(SRC_MODELS, n)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(d, n))
                copied += 1
            else:
                missing.append(n)
    for folder, names in ROOT_FILES.items():
        d = os.path.join(DEST, folder)
        os.makedirs(d, exist_ok=True)
        for n in names:
            src = os.path.join(SRC_ROOT, n)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(d, n))
                copied += 1
            else:
                missing.append(n)
    # drop the guide in as the entry point if present
    for guide in ["README_RESULTS.md", "docs/README_RESULTS.md"]:
        if os.path.exists(guide):
            shutil.copy2(guide, os.path.join(DEST, "README_RESULTS.md"))
            break
    print(f"built {DEST}: {copied} files copied into {len(GROUPS)+len(ROOT_FILES)} folders")
    if missing:
        print(f"not found (skipped): {len(missing)} - " + ", ".join(missing[:8])
              + (" ..." if len(missing) > 8 else ""))
    print("NOTE: these are COPIES for browsing. The pipeline's real outputs stay in "
          "Outputs/models and Outputs/by_type - do not edit files here.")


if __name__ == "__main__":
    main()