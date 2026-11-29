# Tests for the data checks.
# validate_data.py must STOP on bad data. check_drift.py only WARNS.
# Each test copies params and src into a temp folder, makes a small fake dataset, and runs the script.
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def make_data(rows=1200):
    # Same columns the scripts expect. These values pass every check.
    return pd.DataFrame({
        "Invoice": [str(500000 + i) for i in range(rows)],
        "StockCode": ["85048"] * rows,
        "Description": ["GLASS BALL"] * rows,
        "Quantity": [1 + i % 12 for i in range(rows)],
        "InvoiceDate": ["2010-06-15 08:30:00"] * rows,
        "Price": [1.0 + (i % 9) for i in range(rows)],
        "Customer ID": [10000 + i % 600 for i in range(rows)],
        "Country": ["United Kingdom"] * rows,
    })


def make_project(tmp_path, frame):
    # Copy params and src into a temp folder that acts as the project root
    shutil.copy(REPO / "params.yaml", tmp_path / "params.yaml")
    shutil.copytree(REPO / "src", tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "data" / "interim").mkdir(parents=True)
    (tmp_path / "reports").mkdir()
    frame.to_csv(tmp_path / "data" / "interim" / "cleaned_data.csv", index=False)
    return tmp_path


def write_baseline(project, frame):
    # Same kind of baseline that build_features.py saves
    baseline = {
        "price_median": float(frame["Price"].median()),
        "quantity_median": float(frame["Quantity"].median()),
    }
    (project / "reports" / "baseline_stats.json").write_text(json.dumps(baseline))


def run_script(project, module):
    return subprocess.run(
        [sys.executable, "-m", module],
        capture_output=True, text=True, cwd=project,
    )


def read_report(project, name):
    return json.loads((project / "reports" / name).read_text())


# ---------- validate_data.py ----------

def test_validation_passes_on_good_data(tmp_path):
    project = make_project(tmp_path, make_data(rows=12000))
    result = run_script(project, "src.data.validate_data")
    assert result.returncode == 0, result.stderr
    assert read_report(project, "data_validation.json")["all_passed"] is True


def test_validation_fails_on_negative_quantity(tmp_path):
    frame = make_data(rows=12000)
    frame.loc[0, "Quantity"] = -5
    project = make_project(tmp_path, frame)
    result = run_script(project, "src.data.validate_data")
    assert result.returncode != 0
    assert read_report(project, "data_validation.json")["checks"]["quantity_positive"] is False


def test_validation_fails_on_cancelled_invoice(tmp_path):
    frame = make_data(rows=12000)
    frame.loc[0, "Invoice"] = "C489449"
    project = make_project(tmp_path, frame)
    result = run_script(project, "src.data.validate_data")
    assert result.returncode != 0
    assert read_report(project, "data_validation.json")["checks"]["no_cancelled_invoices"] is False


def test_validation_fails_on_missing_customer_id(tmp_path):
    frame = make_data(rows=12000)
    frame.loc[0, "Customer ID"] = None
    project = make_project(tmp_path, frame)
    result = run_script(project, "src.data.validate_data")
    assert result.returncode != 0
    assert read_report(project, "data_validation.json")["checks"]["no_missing_customer_id"] is False


def test_validation_fails_on_missing_column(tmp_path):
    project = make_project(tmp_path, make_data(rows=12000).drop(columns=["Price"]))
    result = run_script(project, "src.data.validate_data")
    assert result.returncode != 0
    assert "Missing columns" in result.stderr


def test_validation_fails_on_too_few_rows(tmp_path):
    project = make_project(tmp_path, make_data(rows=100))
    result = run_script(project, "src.data.validate_data")
    assert result.returncode != 0
    assert read_report(project, "data_validation.json")["checks"]["min_rows"] is False


# ---------- check_drift.py ----------

def test_drift_not_detected_on_same_data(tmp_path):
    frame = make_data()
    project = make_project(tmp_path, frame)
    write_baseline(project, frame)
    result = run_script(project, "src.data.check_drift")
    assert result.returncode == 0, result.stderr
    assert read_report(project, "drift_report.json")["drift_detected"] is False


def test_drift_detected_but_pipeline_keeps_running(tmp_path):
    base = make_data()
    project = make_project(tmp_path, base)
    write_baseline(project, base)
    # New data with prices doubled: big drift
    shifted = make_data()
    shifted["Price"] = shifted["Price"] * 2
    shifted.to_csv(project / "data" / "interim" / "cleaned_data.csv", index=False)
    result = run_script(project, "src.data.check_drift")
    # Warning only: the script must still exit with 0
    assert result.returncode == 0, result.stderr
    assert read_report(project, "drift_report.json")["drift_detected"] is True
