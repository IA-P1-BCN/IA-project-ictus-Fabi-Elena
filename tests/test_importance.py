"""Tests del cálculo de importancias de la tarea #20."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.importance import compute_importances, main
from src.preprocesado import FEATURE_COLUMNS
from src.train import make_splits, save_artifacts, sha256, train_baseline


def make_frame(rows: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(20)
    target = np.zeros(rows, dtype=int)
    target[: max(1, rows // 10)] = 1
    return pd.DataFrame(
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


@pytest.fixture
def synthetic(tmp_path: Path) -> dict:
    frame = make_frame()
    data = tmp_path / "stroke.csv"
    frame.to_csv(data, index=False)
    train, validation, test = make_splits(frame)
    model, preprocessor, metrics = train_baseline(train, validation)
    model_dir = tmp_path / "model"
    extra = {
        "dataset_sha256": sha256(data),
        "filas_train": len(train),
        "filas_validacion": len(validation),
        "filas_test": len(test),
    }
    save_artifacts(model, preprocessor, metrics, model_dir, extra)
    return {
        "data": data,
        "model_dir": model_dir,
        "experiments": tmp_path / "no_experiments.json",
        "output": tmp_path / "importance.json",
    }


def test_importancias_sinteticas_sin_usar_test(synthetic: dict):
    payload = compute_importances(
        data=synthetic["data"],
        model_dir=synthetic["model_dir"],
        experiments_path=synthetic["experiments"],
        output=synthetic["output"],
        n_repeats=2,
    )

    assert len(payload["importancias"]) == len(FEATURE_COLUMNS)
    medias = [row["importancia_auc_media"] for row in payload["importancias"]]
    assert medias == sorted(medias, reverse=True)
    assert payload["validacion"]["n"] > 0
    assert "test_metrics" not in payload
    assert "test" not in payload


def test_cli_guarda_importancias(synthetic: dict):
    code = main(
        [
            "--data", str(synthetic["data"]),
            "--model-dir", str(synthetic["model_dir"]),
            "--experiments", str(synthetic["experiments"]),
            "--output", str(synthetic["output"]),
            "--n-repeats", "2",
        ]
    )

    assert code == 0
    saved = json.loads(synthetic["output"].read_text())
    assert len(saved["importancias"]) == len(FEATURE_COLUMNS)
