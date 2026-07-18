"""Shared MLflow helpers - all modeling scripts use these so logging stays consistent."""
import os
import mlflow

TRACKING_URI = "sqlite:///mlruns/mlflow.db"
ARTIFACT_ROOT = "./mlruns"

def configure_mlflow(experiment_name: str):
    """Point this Python session at the local tracking store and pick an experiment."""
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(experiment_name)

def log_dvc_data_version(file_path: str):
    """Record which DVC-tracked data version was used in this run, for reproducibility."""
    dvc_pointer = file_path + ".dvc"
    if os.path.exists(dvc_pointer):
        with open(dvc_pointer) as f:
            mlflow.log_text(f.read(), "data_version.dvc")