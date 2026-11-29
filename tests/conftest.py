# This file runs BEFORE the tests. It builds a small fake model and feature config,
# so the API tests do not need S3, DagsHub or the real trained model.
import os
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

FEATURES = ["Recency", "Frequency", "Monetary"]

# Make 400 fake customers with the same columns the real model is trained on
rng = np.random.default_rng(42)
rows = 400
fake = pd.DataFrame({
    "Recency": rng.integers(1, 400, rows),
    "Frequency": rng.integers(1, 40, rows),
    "Monetary": rng.uniform(20, 9000, rows),
})[FEATURES]

# Same preprocessing as train_model.py
preprocessor = ColumnTransformer(transformers=[
    ("Numerical Pipeline", Pipeline(steps=[
        ("Imputer", SimpleImputer(strategy="median")),
        ("Log", FunctionTransformer(np.log1p)),
        ("Scaler", StandardScaler()),
    ]), FEATURES),
])
pipeline = Pipeline(steps=[
    ("Preprocessor", preprocessor),
    ("Model", KMeans(n_clusters=4, n_init=10, random_state=42)),
])
pipeline.fit(fake)

# Save the fake model and feature config into a temporary folder
test_dir = Path(tempfile.mkdtemp())
model_file = test_dir / "best_model.joblib"
config_file = test_dir / "feature_config.json"
joblib.dump(pipeline, model_file)
with open(config_file, "w") as file:
    json.dump({"features": FEATURES}, file)

# api/main.py reads these paths when it is imported, so set them first
os.environ["MODEL_PATH"] = str(model_file)
os.environ["CONFIG_PATH"] = str(config_file)
