# FastAPI app: serves the final model from models/best_model.joblib

# This line hides only UserWarning messages (for example "unknown categories") from the logs.
# It must run BEFORE sklearn is imported.
import os
os.environ["PYTHONWARNINGS"] = "ignore::UserWarning"

# json: reads the feature order saved by build_features.py
import json

# Path builds file paths that work on any computer
from pathlib import Path

# joblib: loads the trained pipeline
import joblib

# pandas: makes the one-row table the model needs
import pandas as pd

# FastAPI: web framework. Field: adds rules to the input (for example, Recency >= 0)
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

# prometheus_client: counts predictions and measures how long they take, for Prometheus/Grafana
from prometheus_client import Counter, Histogram, make_asgi_app

from src.logger.logger import logger

# The project folder is one folder above this file
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Use the env variables if they are set (tests and Docker), otherwise the default files
MODEL_PATH = Path(os.environ.get("MODEL_PATH", PROJECT_ROOT / "models" / "best_model.joblib"))
CONFIG_PATH = Path(os.environ.get("CONFIG_PATH", PROJECT_ROOT / "models" / "feature_config.json"))

# Load the model and the feature rule ONCE when the server starts, not on every request
model = joblib.load(MODEL_PATH)
with open(CONFIG_PATH) as file:
    feature_config = json.load(file)

logger.info(f"Model loaded from {MODEL_PATH}, config={feature_config}")

# Metrics: how many customers were placed in each segment, and how long each prediction takes
PREDICTIONS_TOTAL = Counter("predictions_total", "Total predictions", ["segment"])
PREDICT_LATENCY = Histogram("predict_latency_seconds", "Time taken by one /predict request")

app = FastAPI(title="Customer segmentation API")

# Expose the metrics at /metrics (Prometheus scrapes this URL)
app.mount("/metrics", make_asgi_app())


# The input the client must send: the 3 RFM numbers of ONE customer
class Customer(BaseModel):
    # Days since the last purchase
    Recency: float = Field(ge=0)
    # Number of different invoices
    Frequency: float = Field(ge=1)
    # Total money spent (GBP)
    Monetary: float = Field(gt=0)


# Front end page: returns only api/index.html (not the other files in this folder)
@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).resolve().parent / "index.html")


# Health check: the server is up and tells which model file it loaded.
# Kubernetes and the CI smoke test use this URL.
@app.get("/health")
def health():
    return {"status": "ok", "model_file": MODEL_PATH.name}


# Prediction: which segment does this customer belong to?
@app.post("/predict")
def predict(customer: Customer):
    # Measure how long this request takes
    with PREDICT_LATENCY.time():
        # The model expects a table with the training column order, not a dictionary
        customer_df = pd.DataFrame([customer.model_dump()])[feature_config["features"]]
        segment = int(model.predict(customer_df)[0])

    PREDICTIONS_TOTAL.labels(segment=str(segment)).inc()

    logger.info(f"Prediction: segment={segment}")

    return {"segment": segment}
