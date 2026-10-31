import pytest
from fastapi.testclient import TestClient

from main import app

CLASS_0_SAMPLE = {
    "alcohol": 13.2, "malic_acid": 1.78, "ash": 2.14, "alcalinity_of_ash": 11.2,
    "magnesium": 100.0, "total_phenols": 2.65, "flavanoids": 2.76,
    "nonflavanoid_phenols": 0.26, "proanthocyanins": 1.28, "color_intensity": 4.38,
    "hue": 1.05, "od280_od315_of_diluted_wines": 3.4, "proline": 1050.0,
}


@pytest.fixture(scope="module")
def client():
    # Using the client as a context manager runs the lifespan, which loads the model
    with TestClient(app) as c:
        yield c


def test_health(client):
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["model_version"] >= 1
    assert "x-process-time-ms" in response.headers


def test_predict_single(client):
    response = client.post("/predict", json=CLASS_0_SAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert body["response"] == 0
    assert body["cultivar"] == "cultivar_0"
    assert 0 <= body["confidence"] <= 1
    assert sum(body["probabilities"].values()) == pytest.approx(1, abs=1e-3)
    assert body["warnings"] == []
    assert body["model_version"] >= 1


@pytest.mark.parametrize("class_id", [0, 1, 2])
def test_example_round_trip(client, class_id):
    sample = client.get(f"/example/{class_id}").json()
    assert client.post("/predict", json=sample).json()["response"] == class_id


def test_predict_batch(client):
    samples = [client.get(f"/example/{i}").json() for i in range(3)]
    response = client.post("/predict/batch", json={"samples": samples})
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 3
    assert [p["response"] for p in body["predictions"]] == [0, 1, 2]


def test_batch_rejects_empty(client):
    assert client.post("/predict/batch", json={"samples": []}).status_code == 422


def test_missing_field_returns_422(client):
    sample = {k: v for k, v in CLASS_0_SAMPLE.items() if k != "proline"}
    assert client.post("/predict", json=sample).status_code == 422


def test_negative_value_returns_422(client):
    assert client.post("/predict", json={**CLASS_0_SAMPLE, "hue": -1}).status_code == 422


def test_out_of_range_warning(client):
    body = client.post("/predict", json={**CLASS_0_SAMPLE, "proline": 5000}).json()
    assert len(body["warnings"]) == 1
    assert body["warnings"][0].startswith("proline=5000")


def test_model_info(client):
    body = client.get("/model/info").json()
    assert body["model_type"] == "RandomForestClassifier"
    assert body["metrics"]["cv_accuracy"] >= 0.9
    assert body["quality_gate"]["passed"] is True
    assert "feature_ranges" not in body


def test_example_unknown_class_returns_404(client):
    response = client.get("/example/7")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"]


def test_stats_count_predictions(client):
    before = client.get("/stats").json()
    client.post("/predict", json=CLASS_0_SAMPLE)
    client.post("/predict", json={**CLASS_0_SAMPLE, "proline": 5000})
    after = client.get("/stats").json()
    assert after["total_predictions"] == before["total_predictions"] + 2
    assert after["predictions_per_class"]["cultivar_0"] == before["predictions_per_class"]["cultivar_0"] + 2
    assert after["predictions_with_range_warnings"] == before["predictions_with_range_warnings"] + 1
    assert 0 < after["average_confidence"] <= 1


def test_reload_disabled_without_api_key(client, monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    assert client.post("/model/reload").status_code == 403


def test_reload_rejects_wrong_key(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    assert client.post("/model/reload").status_code == 401
    assert client.post("/model/reload", headers={"X-API-Key": "wrong"}).status_code == 401


def test_reload_with_valid_key(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    response = client.post("/model/reload", headers={"X-API-Key": "secret"})
    assert response.status_code == 200
    body = response.json()
    assert body["reloaded"] is True
    assert body["current_version"] == body["previous_version"]
