import os

import boto3
import pandas as pd
import yaml

from src.logger.logger import logger

with open("params.yaml") as f:
    params = yaml.safe_load(f)["make_dataset"]

# Download the raw Excel file from the S3 bucket
raw_path = "data/raw/online_retail_II.xlsx"
os.makedirs(os.path.dirname(raw_path), exist_ok=True)

s3 = boto3.client("s3", region_name=params["S3_REGION"])
s3.download_file(params["S3_BUCKET"], params["S3_KEY"], raw_path)
logger.info(f"Downloaded raw data from S3 to {raw_path}")

# The file has one sheet per year (2009-2010 and 2010-2011). sheet_name=None reads ALL sheets.
# Reading a big Excel file is slow, this step can take a few minutes.
sheets = pd.read_excel(raw_path, sheet_name=None)
logger.info(f"Sheets: { {name: sheet.shape for name, sheet in sheets.items()} }")

# Both sheets must have the same columns before we stack them
column_lists = [list(sheet.columns) for sheet in sheets.values()]
assert all(columns == column_lists[0] for columns in column_lists), f"Sheets have different columns: {column_lists}"

df = pd.concat(sheets.values(), ignore_index=True)
logger.info(f"Raw shape (both sheets): {df.shape}")

# Remove rows that are exact copies of another row
df = df.drop_duplicates()
logger.info(f"After removing duplicates: {len(df)}")

# Segmentation is per customer, so a row without a Customer ID is useless
df = df.dropna(subset=[params["CUSTOMER_COLUMN"]])
logger.info(f"After removing missing Customer ID: {len(df)}")

# Customer ID was read as a decimal number (13085.0), make it a whole number
df[params["CUSTOMER_COLUMN"]] = df[params["CUSTOMER_COLUMN"]].astype(int)

# Cancelled invoices start with the letter C (for example C489449). They are returns, not purchases.
df[params["INVOICE_COLUMN"]] = df[params["INVOICE_COLUMN"]].astype(str)
df = df[~df[params["INVOICE_COLUMN"]].str.startswith(params["CANCELLED_PREFIX"])]
logger.info(f"After removing cancelled invoices: {len(df)}")

# Keep only real sales: quantity and price must be above the minimums
df = df[df[params["QUANTITY_COLUMN"]] >= params["MIN_QUANTITY"]]
logger.info(f"After Quantity filter: {len(df)}")

df = df[df[params["PRICE_COLUMN"]] >= params["MIN_PRICE"]]
logger.info(f"After Price filter: {len(df)}")

# NOTE: the RFM numbers (Recency, Frequency, Monetary) are NOT made here.
# They live in build_features.py, so cleaning stays separate from feature engineering.

clean_path = "data/interim/cleaned_data.csv"
os.makedirs(os.path.dirname(clean_path), exist_ok=True)
df.to_csv(clean_path, index=False)

logger.info(f"Cleaned data saved, shape={df.shape}")
