"""Flujo real del formulario y transferencia verificable del paquete seleccionado."""

import json
from pathlib import Path
import sqlite3

import pytest
from streamlit.testing.v1 import AppTest

from api.schemas import DEMO_PATIENT
from scripts.install_bundle import install_bundle
from scripts.package_model import package_model
from src.inference import BundlePredictor
from test_serving import bundle


def test_release_matches_frozen_model_and_serves_demo_profile(tmp_path):
    root = Path(__file__).parents[1]
    plan = json.loads((root / "docs/final_evaluation_plan.json").read_text())
    selected = plan["selected_before_test"]
    expected = plan["models"][selected]
    digest = (root / "deploy/model-bundle.sha256").read_text().split()[0]
    install_bundle((root / "deploy/model-bundle.zip").read_bytes(), digest, tmp_path)
    predictor = BundlePredictor(tmp_path)
    result = predictor.predict_record(DEMO_PATIENT)
    assert result["model"] == selected
    assert result["model_version"] == expected["config_sha256"][:16]
    assert result["threshold"] == expected["threshold"]
    assert result["prediction"] == int(result["probability"] >= expected["threshold"])


def test_streamlit_submit_and_missing_bmi(bundle, tmp_path, monkeypatch):
    path, _, _ = bundle
    database = tmp_path / "demo.sqlite"
    monkeypatch.setenv("MODEL_DIR", str(path))
    monkeypatch.setenv("PREDICTIONS_DB", str(database))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "demo/app.py"), default_timeout=60).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert len(app.metric) == 1
    assert "%" in app.metric[0].value
    next(box for box in app.checkbox if box.label == "IMC desconocido").check()
    app.button[0].click().run()
    assert not app.exception
    with sqlite3.connect(database) as connection:
        records = connection.execute("SELECT input_json FROM predictions ORDER BY id").fetchall()
    assert len(records) == 2
    assert json.loads(records[-1][0])["bmi"] is None


def test_package_roundtrip_and_hash_rejection(bundle, tmp_path):
    source, _, _ = bundle
    archive = tmp_path / "model.zip"
    digest = package_model(source, archive)
    destination = tmp_path / "restored"
    with pytest.raises(ValueError, match="SHA-256"):
        install_bundle(archive.read_bytes(), "0" * 64, destination)
    assert not destination.exists()
    install_bundle(archive.read_bytes(), digest, destination)
    assert BundlePredictor(destination).config == BundlePredictor(source).config
