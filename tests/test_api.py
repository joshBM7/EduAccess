import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(workspace):
    from eduaccess.api import app
    return TestClient(app)


def test_health(client):
    assert client.get("/health").json()["model_available"] is True


def test_predict_ok_and_ordering(client):
    good = {"total_clicks": 900, "active_days": 40, "avg_score": 85, "n_assessments": 3}
    bad = {"total_clicks": 5, "active_days": 1, "n_assessments": 0, "num_of_prev_attempts": 2}
    pg, pb = (client.post("/predict", json=x).json() for x in (good, bad))
    assert 0 <= pg["at_risk_probability"] <= 1
    assert pb["at_risk_probability"] > pg["at_risk_probability"]
    assert "décision automatique" in pg["disclaimer"]


def test_predict_validation_error(client):
    assert client.post("/predict", json={"avg_score": 250}).status_code == 422


def test_metrics(client):
    assert "selected_model" in client.get("/metrics").json()
