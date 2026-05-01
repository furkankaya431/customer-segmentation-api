import pytest

from app import create_app


@pytest.fixture()
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "ok"
    assert payload["artifacts_ready"] is True


def test_predict(client):
    response = client.post(
        "/predict",
        json={"annual_income": 88, "spending_score": 82},
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert "segment" in payload
    assert "segment_name" in payload
    assert "cluster_center" in payload


def test_predict_batch(client):
    response = client.post(
        "/predict/batch",
        json={
            "customers": [
                {"annual_income": 22, "spending_score": 25},
                {"annual_income": 75, "spending_score": 78},
            ]
        },
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["count"] == 2
    assert len(payload["predictions"]) == 2


def test_segments(client):
    response = client.get("/segments")
    assert response.status_code == 200
    payload = response.get_json()
    assert "segments" in payload
    assert isinstance(payload["segments"], list)


def test_customers(client):
    response = client.get("/customers?segment=1&min_income=20&max_income=120")
    assert response.status_code == 200
    payload = response.get_json()
    assert "count" in payload
    assert "customers" in payload


def test_model_info(client):
    response = client.get("/model/info")
    assert response.status_code == 200
    payload = response.get_json()
    assert "active_version" in payload
    assert "trained_at" in payload
    assert "metrics" in payload
    assert "inertia" in payload["metrics"]
    assert "silhouette_score" in payload["metrics"]


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({}, "annual_income and spending_score are required."),
        (
            {"annual_income": "abc", "spending_score": 50},
            "annual_income and spending_score must be numeric.",
        ),
        (
            {"annual_income": 50, "spending_score": 150},
            "spending_score must be between 0 and 100.",
        ),
    ],
)
def test_predict_invalid_input(client, payload, message):
    response = client.post("/predict", json=payload)

    assert response.status_code == 400
    assert response.get_json()["error"] == message