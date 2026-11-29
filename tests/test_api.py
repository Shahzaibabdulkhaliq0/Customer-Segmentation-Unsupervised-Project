# API tests: run with "pytest" from the project folder
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

# One valid customer, same format the frontend sends
valid_customer = {"Recency": 30, "Frequency": 5, "Monetary": 1200.0}


# The server is up and reports the model file
def test_health_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


# The home page is the HTML frontend
def test_home_page_is_html():
    response = client.get("/")
    assert response.status_code == 200
    assert "Segment" in response.text


# A valid customer gets a segment number between 0 and 3 (the fake model has 4 segments)
def test_predict_returns_valid_answer():
    response = client.post("/predict", json=valid_customer)
    assert response.status_code == 200
    assert response.json()["segment"] in {0, 1, 2, 3}


# The same customer always gets the same segment
def test_same_customer_same_segment():
    first = client.post("/predict", json=valid_customer).json()["segment"]
    second = client.post("/predict", json=valid_customer).json()["segment"]
    assert first == second


# Negative recency is rejected
def test_negative_recency_rejected():
    response = client.post("/predict", json=dict(valid_customer, Recency=-1))
    assert response.status_code == 422


# A customer must have at least one invoice
def test_zero_frequency_rejected():
    response = client.post("/predict", json=dict(valid_customer, Frequency=0))
    assert response.status_code == 422


# Monetary must be above 0
def test_zero_monetary_rejected():
    response = client.post("/predict", json=dict(valid_customer, Monetary=0))
    assert response.status_code == 422


# A missing column is rejected
def test_missing_column_rejected():
    response = client.post("/predict", json={"Recency": 30, "Frequency": 5})
    assert response.status_code == 422


# Metrics endpoint: Prometheus can read it and it contains our custom counter
def test_metrics_endpoint():
    client.post("/predict", json=valid_customer)
    response = client.get("/metrics/")
    assert response.status_code == 200
    assert "predictions_total" in response.text
