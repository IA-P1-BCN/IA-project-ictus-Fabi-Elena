"""Tests del baseline de regresión logística de la tarea #7."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.train import (
    TrainingError,
    load_data,
    main,
    make_splits,
    save_artifacts,
    train_baseline,
)

FEATURES = {
    "gender": ["Male", "Female"],
    "ever_married": ["Yes", "No"],
    "work_type": ["Private", "Self-employed", "Govt job"],
    "Residence_type": ["Urban", "Rural"],
    "smoking_status": ["never smoked", "formerly smoked", "smokes", "Unknown"],
}


def make_frame(rows: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    target = np.zeros(rows, dtype=int)
    target[: rows // 10] = 1
    frame = pd.DataFrame(
        {
            "id": range(rows),
            "age": rng.normal(50, 15, rows).round(1),
            "hypertension": rng.integers(0, 2, rows),
            "heart_disease": rng.integers(0, 2, rows),
            "avg_glucose_level": rng.normal(110, 40, rows).round(1),
            "bmi": rng.normal(28, 6, rows).round(1),
            "stroke": target,
        }
    )
    for column, values in FEATURES.items():
        frame[column] = rng.choice(values, rows)
    frame.loc[frame.index % 10 == 0, "bmi"] = np.nan
    return frame


def test_make_splits_estratificado_y_sin_solapes():
    frame = make_frame()
    train, validation, test = make_splits(frame)

    assert len(train) + len(validation) + len(test) == len(frame)
    assert set(train.id).isdisjoint(validation.id)
    assert set(train.id).isdisjoint(test.id)
    assert set(validation.id).isdisjoint(test.id)
    assert 0 < train.stroke.sum() < len(train)
    assert 0 < validation.stroke.sum() < len(validation)
    assert 0 < test.stroke.sum() < len(test)


def test_train_baseline_devuelve_metricas_completas():
    train, validation, _ = make_splits(make_frame())
    model, preprocessor, metrics = train_baseline(train, validation)

    assert model.coef_.shape[0] == 1
    assert metrics["n"] == len(validation)
    assert 0 <= metrics["recall"] <= 1
    assert 0 <= metrics["precision"] <= 1
    assert 0 <= metrics["f1"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1
    assert np.array(metrics["matriz_confusion"]).shape == (2, 2)
    assert len(preprocessor.get_feature_names_out()) > 0


def test_save_artifacts_es_reproducible(tmp_path: Path):
    train, validation, _ = make_splits(make_frame())
    model, preprocessor, metrics = train_baseline(train, validation)
    extra = {"modelo": "RegresionLogistica", "random_state": 42}

    payload = save_artifacts(model, preprocessor, metrics, tmp_path, extra)

    assert (tmp_path / "model.joblib").exists()
    assert (tmp_path / "preprocessor.joblib").exists()
    assert (tmp_path / "metrics.json").exists()
    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert saved["modelo"] == "RegresionLogistica"
    assert saved["random_state"] == 42
    assert saved["recall"] == payload["recall"]
    assert len(saved["variables"]) == len(preprocessor.get_feature_names_out())

    loaded_model = joblib.load(tmp_path / "model.joblib")
    loaded_pre = joblib.load(tmp_path / "preprocessor.joblib")
    X = loaded_pre.transform(
        validation.loc[:, [c for c in validation.columns if c not in ("id", "stroke")]]
    )
    assert loaded_model.predict_proba(X).shape == (len(validation), 2)


def test_load_data_avisa_si_falta_el_csv(tmp_path: Path):
    with pytest.raises(TrainingError, match="download_data.py"):
        load_data(tmp_path / "no_existe.csv")


def test_cli_entrena_y_guarda(tmp_path: Path):
    data = tmp_path / "stroke.csv"
    make_frame().to_csv(data, index=False)
    output = tmp_path / "modelos"

    code = main(["--data", str(data), "--output", str(output)])

    assert code == 0
    assert (output / "model.joblib").exists()
    assert (output / "preprocessor.joblib").exists()
    assert (output / "metrics.json").exists()
    comparison = json.loads((output / "comparison.json").read_text())
    assert set(comparison) == {"Dummy (siempre no)", "Regresión logística"}
