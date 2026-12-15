"""Tests de la validación cruzada del baseline de la tarea #24."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.cross_validation import cross_validate_baseline, main
from src.evaluation import METRIC_COLUMNS


def make_frame(rows: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(24)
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


def test_cross_validate_devuelve_folds_y_resumen():
    frame = make_frame()

    result = cross_validate_baseline(
        frame, n_splits=3, class_weight="balanced", threshold=0.5, random_state=42
    )

    assert result["n_splits"] == 3
    assert len(result["folds"]) == 3
    assert sum(fold["validation_n"] for fold in result["folds"]) == len(frame)
    assert all(fold["train_n"] + fold["validation_n"] == len(frame) for fold in result["folds"])
    for fold in result["folds"]:
        assert set(METRIC_COLUMNS) <= set(fold)
        assert "matriz_confusion" in fold
        assert fold["validation_positivos"] > 0
    for metric in METRIC_COLUMNS:
        assert result["summary"][metric]["mean"] is not None
        assert result["summary"][metric]["std"] is not None


def test_cli_guarda_validacion_cruzada(tmp_path: Path):
    data = tmp_path / "stroke.csv"
    make_frame().to_csv(data, index=False)
    output = tmp_path / "cross_validation.json"

    code = main(
        [
            "--data", str(data),
            "--output", str(output),
            "--experiments", str(tmp_path / "no_experiments.json"),
            "--n-splits", "3",
        ]
    )

    assert code == 0
    payload = json.loads(output.read_text())
    assert payload["n_splits"] == 3
    assert set(payload["models"]) == {"logistic_baseline", "logistic_balanced"}
    assert payload["split"]["train"] > payload["split"]["validation"] > 0
    assert payload["models"]["logistic_balanced"]["class_weight"] == "balanced"
    assert len(payload["models"]["logistic_balanced"]["folds"]) == 3
