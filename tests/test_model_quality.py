# Model quality gate: the Production model must meet the thresholds in params.yaml
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
import pytest
import yaml
from dotenv import load_dotenv
from sklearn.metrics import davies_bouldin_score, silhouette_score

# The project folder is one folder above this file
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load .env so the token is found on your machine too
load_dotenv(PROJECT_ROOT / ".env", override=True)

# Read the settings from params.yaml
with open(PROJECT_ROOT / "params.yaml") as file:
    params = yaml.safe_load(file)
gate = params["quality_gate"]
model_name = params["evaluate_model"]["REGISTERED_MODEL_NAME"]
features = params["evaluate_model"]["FEATURES"]


# Skip locally when there is no token. In CI (CI=true is set by GitHub) never skip:
# a skipped quality gate must not look like a passed one.
@pytest.mark.skipif(
    not os.getenv("DAGSHUB_TOKEN") and not os.getenv("CI"),
    reason="DAGSHUB_TOKEN not set (local run)",
)
def test_production_model_meets_thresholds():
    os.environ["MLFLOW_TRACKING_USERNAME"] = os.environ["DAGSHUB_USERNAME"]
    os.environ["MLFLOW_TRACKING_PASSWORD"] = os.environ["DAGSHUB_TOKEN"]
    mlflow.set_tracking_uri(params["mlflow"]["TRACKING_URI"])

    # RFM table made by build_features.py (run dvc pull first in CI)
    rfm = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "rfm.csv")
    X = rfm[features]

    model = mlflow.sklearn.load_model(f"models:/{model_name}/Production")
    labels = model.predict(X)
    X_scaled = model.named_steps["Preprocessor"].transform(X)

    silhouette = float(silhouette_score(X_scaled, labels))
    davies_bouldin = float(davies_bouldin_score(X_scaled, labels))
    print(f"Production silhouette: {silhouette:.4f}, Davies-Bouldin: {davies_bouldin:.4f}")

    assert silhouette >= gate["MIN_SILHOUETTE"], f"Silhouette {silhouette:.4f} is below {gate['MIN_SILHOUETTE']}"
    assert davies_bouldin <= gate["MAX_DAVIES_BOULDIN"], f"Davies-Bouldin {davies_bouldin:.4f} is above {gate['MAX_DAVIES_BOULDIN']}"
