import json
import os

import pandas as pd
import yaml

from src.logger.logger import logger

with open("params.yaml") as f:
    params = yaml.safe_load(f)["validate_data"]
make_params = yaml.safe_load(open("params.yaml"))["make_dataset"]

df = pd.read_csv("data/interim/cleaned_data.csv", low_memory=False)

# Stop early if a required column is missing, the checks below need these columns
missing = [col for col in params["REQUIRED_COLUMNS"] if col not in df.columns]
assert not missing, f"Missing columns: {missing}"

# Each check is True (passed) or False (failed)
checks = {
    "min_rows": bool(len(df) >= params["MIN_ROWS"]),
    "min_customers": bool(df[params["CUSTOMER_COLUMN"]].nunique() >= params["MIN_CUSTOMERS"]),
    "no_missing_customer_id": bool(df[params["CUSTOMER_COLUMN"]].notnull().all()),
    "no_cancelled_invoices": bool(not df[params["INVOICE_COLUMN"]].astype(str).str.startswith(params["CANCELLED_PREFIX"]).any()),
    "quantity_positive": bool((df["Quantity"] >= make_params["MIN_QUANTITY"]).all()),
    "price_positive": bool((df["Price"] >= make_params["MIN_PRICE"]).all()),
    # errors="coerce" turns an unreadable date into NaT, so any NaT means a bad date
    "dates_readable": bool(pd.to_datetime(df[params["DATETIME_COLUMN"]], errors="coerce").notnull().all()),
}
all_passed = all(checks.values())

# Save the report first, so you can read it even when a check fails
report = {"checks": checks, "all_passed": all_passed}
os.makedirs("reports", exist_ok=True)
with open("reports/data_validation.json", "w") as f:
    json.dump(report, f, indent=4)

print(report)
logger.info(f"Data validation: {report}")

# assert stops the pipeline (dvc repro, retrain.yml) when any check fails
assert all_passed, f"Data validation FAILED: {checks}"
print("Data validation passed")
