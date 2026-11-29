import json
import os

import pandas as pd
import yaml

from src.logger.logger import logger

with open("params.yaml") as f:
    params = yaml.safe_load(f)["build_features"]

customer = params["CUSTOMER_COLUMN"]
date_column = params["DATETIME_COLUMN"]

df = pd.read_csv("data/interim/cleaned_data.csv", low_memory=False)
df[date_column] = pd.to_datetime(df[date_column])

# Drift baseline: the typical (median) price and quantity of the cleaned rows
baseline = {
    "price_median": float(df[params["PRICE_COLUMN"]].median()),
    "quantity_median": float(df[params["QUANTITY_COLUMN"]].median()),
}

# Money spent on each row
df["Revenue"] = df[params["QUANTITY_COLUMN"]] * df[params["PRICE_COLUMN"]]

# "Today" for the Recency calculation: the day after the last invoice in the data
snapshot_date = df[date_column].max() + pd.Timedelta(days=params["SNAPSHOT_OFFSET_DAYS"])

# One row per customer:
#   Recency   = days since the last purchase (small = bought recently)
#   Frequency = number of different invoices (how often the customer buys)
#   Monetary  = total money spent
rfm = df.groupby(customer).agg(
    LastPurchase=(date_column, "max"),
    Frequency=(params["INVOICE_COLUMN"], "nunique"),
    Monetary=("Revenue", "sum"),
).reset_index()
rfm["Recency"] = (snapshot_date - rfm["LastPurchase"]).dt.days

# Keep the customer id and the three features (no LastPurchase date)
rfm = rfm[[customer] + params["FEATURES"]]

os.makedirs("data/processed", exist_ok=True)
rfm.to_csv("data/processed/rfm.csv", index=False)

os.makedirs("reports", exist_ok=True)
with open("reports/baseline_stats.json", "w") as f:
    json.dump(baseline, f, indent=4)

# The API needs the feature names in the same order as training
os.makedirs("models", exist_ok=True)
with open("models/feature_config.json", "w") as f:
    json.dump({"features": params["FEATURES"]}, f, indent=4)

logger.info(f"RFM table: {rfm.shape}, snapshot={snapshot_date}, baseline={baseline}")
