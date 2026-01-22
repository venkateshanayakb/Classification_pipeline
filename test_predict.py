from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert "model_loaded" in data


def test_predict_valid_input():
    payload = {
        "age": 35,
        "bmi": 24.8,
        "bp": 122,
        "smoker": "no",
        "activity": "medium"
    }

    res = client.post("/predict", json=payload)
    assert res.status_code == 200

    data = res.json()

    # Check keys exist
    assert "predicted_class" in data
    assert "probabilities" in data

    # predicted_class must be non-empty string
    assert isinstance(data["predicted_class"], str)
    assert len(data["predicted_class"]) > 0

    # probabilities must be a dict with floats
    probs = data["probabilities"]
    assert isinstance(probs, dict)
    assert len(probs) > 0

    for k, v in probs.items():
        assert isinstance(k, str)
        assert isinstance(v, float)
        assert 0.0 <= v <= 1.0

    # probabilities sum should be ~ 1
    total = sum(probs.values())
    assert 0.99 <= total <= 1.01


def test_predict_invalid_literal_value():
    # smoker must be "yes" or "no"
    payload = {
        "age": 35,
        "bmi": 24.8,
        "bp": 122,
        "smoker": "sometimes",
        "activity": "medium"
    }

    res = client.post("/predict", json=payload)
    assert res.status_code == 422


def test_predict_missing_field():
    # missing activity
    payload = {
        "age": 35,
        "bmi": 24.8,
        "bp": 122,
        "smoker": "no"
    }

    res = client.post("/predict", json=payload)
    assert res.status_code == 422


def test_predict_wrong_type():
    # age must be int, not string
    payload = {
        "age": "thirty five",
        "bmi": 24.8,
        "bp": 122,
        "smoker": "no",
        "activity": "medium"
    }

    res = client.post("/predict", json=payload)
    assert res.status_code == 422


def test_predict_extra_field_not_allowed():
    # extra fields should be rejected because extra="forbid"
    payload = {
        "age": 35,
        "bmi": 24.8,
        "bp": 122,
        "smoker": "no",
        "activity": "medium",
        "extra_field": "not allowed"
    }

    res = client.post("/predict", json=payload)
    assert res.status_code == 422
