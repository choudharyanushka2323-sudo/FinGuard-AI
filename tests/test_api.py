
import pytest
from fastapi.testclient import TestClient

import src.api as api

client = TestClient(api.app)


def fake_predict_transaction(**kwargs):
    return {
        "prediction": "FRAUD",
        "fraud_probability": 0.7395,
        "fraud_probability_percent": 73.95,
        "threshold": 0.0094,
        "transaction_type": kwargs["transaction_type"]
    }


@pytest.fixture
def mock_prediction(monkeypatch):
    monkeypatch.setattr(
        api,
        "predict_transaction",
        fake_predict_transaction
    )


def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "API is running"


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_valid_prediction(mock_prediction):
    payload = {
        "step": 100,
        "amount": 5000,
        "oldbalance_org": 10000,
        "oldbalance_dest": 2000,
        "transaction_type": "TRANSFER"
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json()["prediction"] == "FRAUD"
    assert response.json()["fraud_probability_percent"] == 73.95


def test_negative_step():
    payload = {
        "step": -1,
        "amount": 5000,
        "oldbalance_org": 10000,
        "oldbalance_dest": 2000,
        "transaction_type": "TRANSFER"
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_negative_amount():
    payload = {
        "step": 100,
        "amount": -500,
        "oldbalance_org": 10000,
        "oldbalance_dest": 2000,
        "transaction_type": "TRANSFER"
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_invalid_transaction_type():
    payload = {
        "step": 100,
        "amount": 5000,
        "oldbalance_org": 10000,
        "oldbalance_dest": 2000,
        "transaction_type": "UNKNOWN"
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_negative_origin_balance():
    payload = {
        "step": 100,
        "amount": 5000,
        "oldbalance_org": -100,
        "oldbalance_dest": 2000,
        "transaction_type": "TRANSFER"
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_negative_destination_balance():
    payload = {
        "step": 100,
        "amount": 5000,
        "oldbalance_org": 10000,
        "oldbalance_dest": -200,
        "transaction_type": "TRANSFER"
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
