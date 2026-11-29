import os
os.environ["PYTHONWARNINGS"] = "ignore::UserWarning"

import sys

# MLflow prints emoji run links; Windows consoles (cp1252) cannot encode them.
sys.stdout.reconfigure(errors="replace")

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.logger.logger import logger

with open("params.yaml") as f:
    params = yaml.safe_load(f)
train_params = params["train_model"]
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

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# There is NO target and NO test set here (unsupervised learning). We only use the 3 RFM columns.
rfm = pd.read_csv("data/processed/rfm.csv")
X = rfm[train_params["FEATURES"]]

# Recency, Frequency and Monetary are very skewed (a few customers spend a huge amount).
# log1p = log(1 + x) squeezes the big values, then the scaler puts all 3 columns on the same scale.
numerical_pipeline = Pipeline(steps=[
    ("Imputer", SimpleImputer(strategy="median")),
    ("Log", FunctionTransformer(np.log1p)),
    ("Scaler", StandardScaler()),
])

preprocessor = ColumnTransformer(transformers=[
    ("Numerical Pipeline", numerical_pipeline, train_params["FEATURES"]),
])

RANDOM_STATE = train_params["RANDOM_STATE"]
N = train_params["DEFAULT_N_CLUSTERS"]
models = {
    "KMeans": KMeans(n_clusters=N, n_init=10, random_state=RANDOM_STATE),
    "Gaussian Mixture": GaussianMixture(n_components=N, random_state=RANDOM_STATE),
}

# Compare every algorithm on the SAME prepared data.
# Silhouette score: from -1 to 1, higher = customers sit clearly inside their own group.
X_scaled = clone(preprocessor).fit_transform(X)

results = []
for name, model in models.items():
    labels = clone(model).fit_predict(X_scaled)
    results.append({
        "Model": name,
        "Silhouette": silhouette_score(X_scaled, labels),
        "Segments Found": len(set(labels)),
    })

# Highest silhouette first
comparison_df = pd.DataFrame(results).sort_values(by="Silhouette", ascending=False)
print(comparison_df.to_string(index=False))

# Automatic selection: the first row is the best algorithm
best_model_name = comparison_df["Model"].iloc[0]
print("Best model:", best_model_name)
logger.info(f"Best model by silhouette: {best_model_name}")

comparison_df.to_csv("reports/model_comparison.csv", index=False)

# Log the comparison to MLflow
with mlflow.start_run(run_name="model_comparison"):
    mlflow.log_param("DEFAULT_N_CLUSTERS", N)
    mlflow.log_param("selected_model", best_model_name)
    for row in results:
        key = row["Model"].lower().replace(" ", "_")
        mlflow.log_metric(f"{key}_silhouette", float(row["Silhouette"]))
    mlflow.log_artifact("reports/model_comparison.csv")

# Save the winner's name, and an UNTRAINED copy of its full pipeline for tune_model.py
with open("models/best_model_name.txt", "w") as f:
    f.write(best_model_name)

untrained_pipeline = Pipeline(steps=[
    ("Preprocessor", clone(preprocessor)),
    ("Model", clone(models[best_model_name])),
])
joblib.dump(untrained_pipeline, "models/untrained_pipeline.joblib")

print("Saved the best model name and untrained pipeline in: models/")
logger.info(f"Saved untrained pipeline for {best_model_name}")
