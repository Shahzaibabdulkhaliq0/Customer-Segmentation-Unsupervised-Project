# Customer Segmentation (Unsupervised Learning, MLOps)

Demo video: [VIDEO LINK - add later]

Groups the customers of the UCI **Online Retail II** dataset into segments with **RFM + clustering**:
- **Recency**: days since the last purchase
- **Frequency**: number of different invoices
- **Monetary**: total money spent

Same structure as the Airbnb, Telco Churn and Green Taxi MLOps projects: DVC pipeline + S3, MLflow on DagsHub, Model Registry (Staging -> Production), FastAPI, Docker, GitHub Actions, Kubernetes.

## Pipeline (`dvc.yaml`)
1. `make_dataset` - download `online_retail_II.xlsx` from S3, stack both sheets, remove duplicates, missing Customer ID, cancelled invoices (start with `C`), non-positive quantity and price
2. `validate_data` - checks on the cleaned data (stops on failure)
3. `build_features` - one row per customer with Recency, Frequency, Monetary (`data/processed/rfm.csv`)
4. `train_model` - KMeans vs Gaussian Mixture by silhouette score (log + standard scaling first)
5. `tune_model` - tries 2 to 8 segments for the winner, picks the best silhouette, logs to MLflow
6. `evaluate_model` - silhouette, Davies-Bouldin, Calinski-Harabasz, segment profile table and PCA plot; registers the model in **Staging**
7. `check_drift` - warning-only drift report

There is no target and no train/test split (unsupervised), so the scores measure how well separated the segments are.

Quality gate (`params.yaml`): silhouette >= 0.25 and Davies-Bouldin <= 1.5. Promoted to Production only if it passes the gate and has a strictly higher silhouette than the current Production model.

## Results

Latest run (`reports/metrics.json`):

| Metric | Value |
|---|---|
| Silhouette | 0.439 |
| Davies-Bouldin | 0.873 |
| Calinski-Harabasz | 6188.0 |
| Segments | 2 |

## Setup
```bash
pip install -r requirements-dev.txt   # API + tests
pip install -r requirements.txt       # full pipeline
```
Upload the dataset once: `aws s3 cp online_retail_II.xlsx s3://unsuppervised-s3-bucket/online_retail_II.xlsx --region eu-north-1`

Create `.env` (never commit it):
```
DAGSHUB_USERNAME=your_username
DAGSHUB_TOKEN=your_token
```

## Run
```bash
dvc repro                                   # whole pipeline (reading the Excel file takes a few minutes)
python scripts/promote_model.py             # Staging -> Production (with gate)
python scripts/export_production_model.py   # models/best_model.joblib for Docker
dvc push
uvicorn api.main:app --reload               # http://127.0.0.1:8000
pytest
```
Commit `dvc.lock` and `reports/metrics.json` after the first `dvc repro`.

## API
`POST /predict` with `{"Recency": 30, "Frequency": 5, "Monetary": 1200}` returns `{"segment": 1}`.
Other routes: `/`, `/health`, `/metrics`. Read `reports/cluster_profiles.csv` to see what each segment number means.

## Deployment and Monitoring

- **Docker:** `Dockerfile` builds the API image. CI builds it and checks `/health` before pushing to ECR.
- **EKS:** `deployment.yaml` runs 2 replicas behind a LoadBalancer service (port 80 to 8000), with readiness and liveness probes on `/health`.
- **Prometheus:** the pods have scrape annotations for `/metrics/`. `servicemonitor.yaml` is for kube-prometheus-stack (label `release: monitoring`).
- **CI:** the EKS deploy job in `ci.yml` is commented out, so CI does not deploy to EKS yet.

## CI/CD
`.github/workflows/ci.yml` (test, quality gate, build, smoke test, ECR push `unsuppervised-ecr-api`) and `retrain.yml` (manual retrain).
GitHub secrets needed: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `DAGSHUB_USERNAME`, `DAGSHUB_TOKEN`.
