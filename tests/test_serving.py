"""Pruebas de integración: paquete real, contrato HTTP y persistencia SQLite."""

import json
import sqlite3

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from api.main import create_app
from api.schemas import DEMO_PATIENT, PatientInput
from api.service import predict_patient
from src.inference import BundlePredictor, ModelLoadError, save_bundle
from src.train import make_splits, train_baseline
from test_train import make_frame


@pytest.fixture
def bundle(tmp_path):
    train, validation, _ = make_splits(make_frame())
    model, preprocessor, _ = train_baseline(train, validation)
    path = save_bundle(model, preprocessor, tmp_path / "bundle", kind="sklearn", name="test",
                       threshold=0.25, dataset_hash="test-fixture")
    return path, model, preprocessor


def test_roundtrip_matches_original_probabilities_and_threshold(bundle):
    path, model, preprocessor = bundle
    patient = PatientInput(**DEMO_PATIENT)
    predictor = BundlePredictor(path)
    result = predictor.predict_record(patient.model_dump())
    frame = pd.DataFrame([patient.model_dump()])
    expected = model.predict_proba(preprocessor.transform(frame).astype("float32"))[0, 1]
    assert result["probability"] == pytest.approx(expected)
    assert result["prediction"] == int(expected >= 0.25)
    assert result["threshold"] == 0.25


def test_integrity_failure_rejected_before_loading(bundle):
    path, _, _ = bundle
    (path / "model.joblib").write_bytes(b"corrupt")
    with pytest.raises(ModelLoadError, match="Integridad"):
        BundlePredictor(path)


def test_missing_or_invalid_config_is_clear(tmp_path, bundle):
    with pytest.raises(ModelLoadError, match="No se puede cargar"):
        BundlePredictor(tmp_path / "missing")
    path, _, _ = bundle
    config = json.loads((path / "config.json").read_text())
    config["threshold"] = 2
    (path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ModelLoadError, match="Umbral"):
        BundlePredictor(path)


@pytest.mark.parametrize("override", [{"age": -1}, {"age": "65"}, {"bmi": -1}, {"age": float("nan")},
                                      {"avg_glucose_level": float("inf")}, {"hypertension": True},
                                      {"hypertension": 2}, {"gender": "invalid"}, {"name": "not accepted"}])
def test_input_rejects_invalid_values(override):
    with pytest.raises(ValidationError):
        PatientInput(**{**DEMO_PATIENT, **override})


def test_http_and_demo_service_use_same_prediction_and_persist(bundle, tmp_path):
    path, _, _ = bundle
    database = tmp_path / "requests.sqlite"
    patient = PatientInput(**{**DEMO_PATIENT, "bmi": None})
    direct = predict_patient(BundlePredictor(path), patient)
    with TestClient(create_app(path, str(database))) as client:
        assert client.get("/health").status_code == 200
        response = client.post("/predict", json=patient.model_dump())
        assert response.status_code == 200
        assert response.json() == direct.model_dump()
        assert client.post("/predict", json={"age": 65}).status_code == 422
        assert client.get("/openapi.json").status_code == 200
    with sqlite3.connect(database) as connection:
        rows = connection.execute("SELECT input_json, prediction, probability, model_version FROM predictions").fetchall()
    assert len(rows) == 1
    assert json.loads(rows[0][0]) == patient.model_dump()
    assert rows[0][1] == direct.prediction
    assert rows[0][2] == direct.probability
    assert rows[0][3] == direct.model_version


def test_unavailable_model_returns_503(tmp_path):
    with TestClient(create_app(tmp_path / "missing", "")) as client:
        assert client.get("/health").status_code == 503
        assert client.post("/predict", json=DEMO_PATIENT).status_code == 503


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), -1])
def test_http_rejects_invalid_age_without_echoing_input(bundle, tmp_path, value):
    database = tmp_path / "requests.sqlite"
    with TestClient(create_app(bundle[0], str(database))) as client:
        response = client.post("/predict", content=json.dumps({**DEMO_PATIENT, "age": value}),
                               headers={"Content-Type": "application/json"})
        assert response.status_code == 422
        error = response.json()["detail"][0]
        assert error["loc"] == ["body", "age"]
        assert "input" not in error
    assert not database.exists()


def test_root_opens_docs_with_a_valid_example(bundle):
    with TestClient(create_app(bundle[0], "")) as client:
        response = client.get("/")
        assert response.status_code == 200 and response.url.path == "/docs"
        schema = client.get("/openapi.json").json()["components"]["schemas"]["PatientInput"]
        assert client.post("/predict", json=schema["examples"][0]).status_code == 200


def test_persistence_can_be_disabled(bundle, tmp_path):
    path, _, _ = bundle
    with TestClient(create_app(path, "")) as client:
        assert client.post("/predict", json=DEMO_PATIENT).status_code == 200
    assert not list(tmp_path.rglob("*.sqlite"))


def test_database_failure_does_not_report_success(bundle, tmp_path):
    path, _, _ = bundle
    with TestClient(create_app(path, str(tmp_path))) as client:
        assert client.post("/predict", json=DEMO_PATIENT).status_code == 503
