import os
os.environ["PYTHONWARNINGS"] = "ignore::UserWarning"

import json
import sys

# MLflow prints emoji run links; Windows consoles (cp1252) cannot encode them.
sys.stdout.reconfigure(errors="replace")

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from dotenv import load_dotenv
from sklearn.base import clone
from sklearn.metrics import silhouette_score

from src.logger.logger import logger

with open("params.yaml") as f:
    params = yaml.safe_load(f)
tune_params = params["tune_model"]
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

rfm = pd.read_csv("data/processed/rfm.csv")
X = rfm[tune_params["FEATURES"]]

# Which algorithm won in train_model.py. Only this one is tuned.
with open("models/best_model_name.txt") as f:
    best_model_name = f.read()
print("Tuning:", best_model_name)
logger.info(f"Tuning only the winner of train_model: {best_model_name}")

pipeline = joblib.load("models/untrained_pipeline.joblib")

# Search space of the winner (params.yaml: PARAM_GRIDS). We try each number of segments.
grid = tune_params["PARAM_GRIDS"][best_model_name]
param_name = grid["PARAM_NAME"]

# The prepared data is the same for every number of segments, so it is made once
X_scaled = clone(pipeline.named_steps["Preprocessor"]).fit_transform(X)

search_results = []
for value in grid["VALUES"]:
    model = clone(pipeline.named_steps["Model"]).set_params(**{param_name: value})
    labels = model.fit_predict(X_scaled)
    search_results.append({param_name: value, "silhouette": silhouette_score(X_scaled, labels)})

# Highest silhouette first. The first row is the best number of segments.
search_df = pd.DataFrame(search_results).sort_values(by="silhouette", ascending=False)
print(search_df.to_string(index=False))
search_df.to_csv("reports/tuning_results.csv", index=False)

best_value = int(search_df[param_name].iloc[0])
best_silhouette = float(search_df["silhouette"].iloc[0])
best_params = {f"Model__{param_name}": best_value}

print("Best Parameters:", best_params)
print("Best silhouette:", best_silhouette)
logger.info(f"Tuning done: best_silhouette={best_silhouette} {best_params}")

# Train the final pipeline with the best number of segments on all customers
best_model = clone(pipeline).set_params(**best_params)
best_model.fit(X)

# Save local files FIRST, so they exist even if MLflow fails
joblib.dump(best_model, "models/best_model.joblib")
with open("reports/best_params.json", "w") as f:
    json.dump({"model": best_model_name, "best_params": best_params, "best_silhouette": best_silhouette}, f, indent=4)

# Log to MLflow and save the run id for evaluate_model.py
with mlflow.start_run(run_name="tune_model") as run:
    mlflow.log_param("selected_model", best_model_name)
    mlflow.log_params({key: str(value) for key, value in best_params.items()})
    mlflow.log_metric("best_silhouette", best_silhouette)
    mlflow.log_artifact("reports/best_params.json")
    mlflow.log_artifact("reports/tuning_results.csv")
    model_info = mlflow.sklearn.log_model(
        best_model,
        name="model",
        serialization_format="cloudpickle",
    )
    run_id = run.info.run_id

with open("reports/run_info.json", "w") as f:
    json.dump({"run_id": run_id, "model_path": "model", "model_uri": model_info.model_uri}, f, indent=4)

print("Final pipeline saved to: models/best_model.joblib")
print("MLflow run_id:", run_id)
logger.info(f"Tuned model logged to MLflow run {run_id}")
