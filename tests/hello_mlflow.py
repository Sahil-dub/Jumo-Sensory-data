import sys
sys.path.insert(0, "src")
from mlops_utils import configure_mlflow
import mlflow

configure_mlflow("setup_test")
with mlflow.start_run(run_name="hello_world"):
    mlflow.log_param("test", "ok")
    mlflow.log_metric("dummy_score", 0.42)

print("Done. Refresh the MLflow UI.")