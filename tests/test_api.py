"""Tests de la API FastAPI de la tarea #16."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.app import app, get_service
from api.model_service import ModelService
from src.train import make_splits, save_artifacts, train_baseline

PACIENTE = {
    "gender": "Male",
    "age": 67,
    "hypertension": 0,
    "heart_disease": 1,
    "ever_married": "Yes",
    "work_type": "Private",
    "Residence_type": "Urban",
    "avg_glucose_level": 228.69,
    "bmi": 36.6,
    "smoking_status": "formerly smoked",
}


def make_frame(rows: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(16)
    target = np.zeros(rows, dtype=int)
    target[: max(1, rows // 10)] = 1
    frame = pd.DataFrame(
        {
            "id": range(rows),
            "gender": rng.choice(["Male", "Female"], rows),
            "age": rng.normal(55, 15, rows).round(1),
            "hypertension": rng.integers(0, 2, rows),
            "heart_disease": rng.integers(0, 2, rows),
            "ever_married": rng.choice(["Yes", "No"], rows),
            "work_type": rng.choice(["Private", "Self-employed"], rows),
            "Residence_type": rng.choice(["Urban", "Rural"], rows),
            "avg_glucose_level": rng.normal(110, 40, rows).round(1),
            "bmi": rng.normal(28, 6, rows).round(1),
            "smoking_status": rng.choice(["never smoked", "smokes", "Unknown"], rows),
            "stroke": target,
        }
    )
    return frame


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    train, validation, _ = make_splits(make_frame())
    model, preprocessor, metrics = train_baseline(train, validation)
    output = tmp_path / "model"
    save_artifacts(model, preprocessor, metrics, output, extra={"modelo": "test"})
    return output


@pytest.fixture
def client(model_dir: Path):
    app.dependency_overrides[get_service] = lambda: ModelService(model_dir)
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_health_con_modelo(client):
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["model_loaded"] is True
    assert body["status"] == "ok"
    assert body["variables"] > 0


def test_predict_devuelve_clase_y_probabilidad(client):
    response = client.post("/predict", json=PACIENTE)

    assert response.status_code == 200
    body = response.json()
    assert body["prediccion"] in (0, 1)
    assert body["etiqueta"] in ("ictus", "no_ictus")
    assert 0.0 <= body["probabilidad"] <= 1.0
    assert body["umbral"] == 0.5
    assert body["modelo"] == "test"


def test_predict_admite_bmi_nulo(client):
    paciente = dict(PACIENTE, bmi=None)

    response = client.post("/predict", json=paciente)

    assert response.status_code == 200


def test_predict_rechaza_datos_invalidos(client):
    response = client.post("/predict", json=dict(PACIENTE, hypertension=2))

    assert response.status_code == 422


def test_predict_rechaza_campos_extra(client):
    response = client.post("/predict", json=dict(PACIENTE, stroke=1))

    assert response.status_code == 422


def test_sin_modelo_devuelve_503(tmp_path: Path):
    app.dependency_overrides[get_service] = lambda: ModelService(tmp_path / "no_existe")
    try:
        with TestClient(app) as client:
            assert client.get("/health").status_code == 503
            assert client.post("/predict", json=PACIENTE).status_code == 503
    finally:
        app.dependency_overrides.clear()


def test_documentacion_automatica(client):
    response = client.get("/docs")

    assert response.status_code == 200
