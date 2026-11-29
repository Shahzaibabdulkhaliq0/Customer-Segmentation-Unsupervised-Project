import os
os.environ["PYTHONWARNINGS"] = "ignore::UserWarning"

import json
import sys

# MLflow prints emoji run links; Windows consoles (cp1252) cannot encode them.
sys.stdout.reconfigure(errors="replace")

import joblib
import matplotlib
# "Agg" saves plots as files without opening windows
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
import yaml
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from src.logger.logger import logger

with open("params.yaml") as f:
    params = yaml.safe_load(f)
eval_params = params["evaluate_model"]
mlflow_params = params["mlflow"]

# MLflow + DagsHub setup: username plus an access token used as the password.
# override=True prevents a stale token exported in the shell from winning over .env
load_dotenv(".env", override=True)
dagshub_token = os.environ.get("DAGSHUB_TOKEN")
assert dagshub_token, "DAGSHUB_TOKEN environment variable is not set"
os.environ["MLFLOW_TRACKING_USERNAME"] = os.environ["DAGSHUB_USERNAME"]
os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token
mlflow.set_tracking_uri(mlflow_params["TRACKING_URI"])
mlflow.set_experiment(mlflow_params["EXPERIMENT_NAME"])

os.makedirs("reports/figures", exist_ok=True)

rfm = pd.read_csv("data/processed/rfm.csv")
X = rfm[eval_params["FEATURES"]]

# Load the final tuned pipeline and give every customer a segment number
model = joblib.load("models/best_model.joblib")
labels = model.predict(X)
X_scaled = model.named_steps["Preprocessor"].transform(X)

# There are no true labels, so the scores below only measure how well separated the segments are:
#   silhouette: higher is better | davies_bouldin: lower is better | calinski_harabasz: higher is better
metrics = {
    "silhouette": float(silhouette_score(X_scaled, labels)),
    "davies_bouldin": float(davies_bouldin_score(X_scaled, labels)),
    "calinski_harabasz": float(calinski_harabasz_score(X_scaled, labels)),
    "n_segments": int(len(set(labels))),
}

print(metrics)
logger.info(f"Segmentation metrics: {metrics}")

with open("reports/metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

# Segment profile: how many customers and the average RFM of each segment.
# This table is what a business reads ("segment 2 = recent, frequent, big spenders = champions").
profile = rfm.assign(Segment=labels).groupby("Segment").agg(
    Customers=("Recency", "size"),
    Avg_Recency=("Recency", "mean"),
    Avg_Frequency=("Frequency", "mean"),
    Avg_Monetary=("Monetary", "mean"),
).round(1)
print(profile)
profile.to_csv("reports/cluster_profiles.csv")

# Plot: the 3 prepared columns squeezed into 2 dimensions with PCA, coloured by segment
points = PCA(n_components=2, random_state=42).fit_transform(X_scaled)
plt.figure(figsize=(7, 5))
plt.scatter(points[:, 0], points[:, 1], c=labels, s=6, cmap="tab10")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.title("Customer segments")
plt.savefig("reports/figures/segments_pca.png", bbox_inches="tight")
plt.close()

# Log metrics and files to the SAME MLflow run that tuned the model
with open("reports/run_info.json") as f:
    run_info = json.load(f)

with mlflow.start_run(run_id=run_info["run_id"]):
    mlflow.log_metrics(metrics)
    mlflow.log_artifact("reports/cluster_profiles.csv")
    mlflow.log_artifact("reports/figures/segments_pca.png")

# Model registry: register the model and move it to Staging
model_name = eval_params["REGISTERED_MODEL_NAME"]
version = mlflow.register_model(run_info["model_uri"], model_name)
MlflowClient().transition_model_version_stage(
    name=model_name,
    version=version.version,
    stage="Staging",
)

print(f"{model_name} v{version.version} registered in Staging")
logger.info(f"{model_name} v{version.version} registered in Staging")
