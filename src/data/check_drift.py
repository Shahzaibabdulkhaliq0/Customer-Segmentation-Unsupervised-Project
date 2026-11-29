import json
import os

import pandas as pd
import yaml

from src.logger.logger import logger

with open("params.yaml") as f:
    params = yaml.safe_load(f)["check_drift"]

# Baseline = numbers saved by build_features.py
with open("reports/baseline_stats.json") as f:
    baseline = json.load(f)

# New data = the cleaned data from make_dataset.py
df = pd.read_csv("data/interim/cleaned_data.csv", low_memory=False)

# Check 1: change in the median price, as a fraction of the baseline
new_price_median = float(df["Price"].median())
price_change = abs(new_price_median - baseline["price_median"]) / baseline["price_median"]

# Check 2: change in the median quantity
new_quantity_median = float(df["Quantity"].median())
quantity_change = abs(new_quantity_median - baseline["quantity_median"]) / baseline["quantity_median"]

# Drift is a WARNING, not an error. The pipeline keeps running so you can read the report first.
drift_detected = bool(
    price_change > params["MAX_PRICE_MEDIAN_CHANGE"]
    or quantity_change > params["MAX_QUANTITY_MEDIAN_CHANGE"]
)

report = {
    "new_price_median": new_price_median,
    "baseline_price_median": baseline["price_median"],
    "price_median_change": float(price_change),
    "new_quantity_median": new_quantity_median,
    "baseline_quantity_median": baseline["quantity_median"],
    "quantity_median_change": float(quantity_change),
    "drift_detected": drift_detected,
}
os.makedirs("reports", exist_ok=True)
with open("reports/drift_report.json", "w") as f:
    json.dump(report, f, indent=4)

print(report)
logger.info(
    f"Drift check: drift_detected={drift_detected} "
    f"price_change={price_change:.3f} quantity_change={quantity_change:.3f}"
)
