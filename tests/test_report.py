"""Tests del informe de test de la tarea #20."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocesado import FEATURE_COLUMNS
from src.test_report import compute_gaps, main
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


def test_compute_gaps_en_puntos():
    train = {"recall": 0.80, "precision": 0.20, "f1": 0.32, "roc_auc": 0.90}
    test = {"recall": 0.75, "precision": 0.18, "f1": 0.29, "roc_auc": 0.87}

    gaps = compute_gaps(train, test)

    assert gaps["recall_gap_points"] == pytest.approx(5.0)
    assert gaps["roc_auc_gap_points"] == pytest.approx(3.0)
    assert gaps["recall_gap"] == pytest.approx(0.05)


def test_guardia_no_reevalua_si_existe_el_informe(tmp_path: Path):
    output = tmp_path / "test_metrics.json"
    original = json.dumps({"modelo": "x", "test_metrics": {"recall": 0.0}})
    output.write_text(original, encoding="utf-8")

    code = main(["--output", str(output)])

    assert code == 0
    assert output.read_text(encoding="utf-8") == original


def test_cli_genera_informe_sintetico(tmp_path: Path):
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
    output = tmp_path / "test_metrics.json"

    code = main(
        [
            "--data", str(data),
            "--model-dir", str(model_dir),
            "--output", str(output),
            "--experiments", str(tmp_path / "no_experiments.json"),
            "--n-repeats", "2",
        ]
    )

    assert code == 0
    report = json.loads(output.read_text())
    assert report["test_evaluado"] is True
    assert report["split"] == {"train": len(train), "validation": len(validation), "test": len(test)}
    assert len(report["importancias"]) == len(FEATURE_COLUMNS)
    medias = [row["importancia_auc_media"] for row in report["importancias"]]
    assert medias == sorted(medias, reverse=True)
    assert "recall" in report["test_metrics"]
    assert "matriz_confusion" in report["test_metrics"]
