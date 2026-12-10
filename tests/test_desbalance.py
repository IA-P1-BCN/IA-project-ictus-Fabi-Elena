"""Tests del tratamiento del desbalance de la tarea #11."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.desbalance import (
    choose_recall_threshold,
    compare_strategies,
    main,
    train_weighted,
)
from src.preprocesado import split_features_target
from src.train import make_splits


def make_frame(rows: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(11)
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


def test_choose_recall_threshold_respeta_el_minimo():
    target = [0, 0, 0, 1, 1]
    probabilities = [0.1, 0.2, 0.6, 0.55, 0.9]

    chosen = choose_recall_threshold(probabilities, target, min_recall=0.8)

    assert chosen["recall"] == 1.0
    assert chosen["precision"] == 2 / 3
    assert 0.5 <= chosen["umbral"] <= 0.55


def test_train_weighted_usa_class_weight_balanced():
    train, validation, _ = make_splits(make_frame())

    model, preprocessor = train_weighted(train, validation)
    features, _ = split_features_target(validation)

    assert model.class_weight == "balanced"
    assert model.predict_proba(preprocessor.transform(features)).shape == (len(validation), 2)


def test_compare_strategies_incluye_cuatro_escenarios():
    train, validation, _ = make_splits(make_frame())

    _, _, chosen, results, table = compare_strategies(train, validation)

    assert set(results) == {
        "Sin tratar @0,5",
        "Balanceado @0,5",
        "Balanceado + umbral F1",
        "Balanceado + umbral recall≥0,80",
    }
    assert len(table) == 4
    assert chosen["n"] == len(validation)
    assert "umbral" in chosen


def test_cli_guarda_modelo_y_comparacion(tmp_path: Path):
    data = tmp_path / "stroke.csv"
    make_frame().to_csv(data, index=False)
    output = tmp_path / "desbalance"

    code = main(["--data", str(data), "--output", str(output)])

    assert code == 0
    for name in ("model.joblib", "preprocessor.joblib", "metrics.json", "comparison.json"):
        assert (output / name).exists()
    metrics = json.loads((output / "metrics.json").read_text())
    comparison = json.loads((output / "comparison.json").read_text())
    assert metrics["estrategia"] == "class_weight=balanced"
    assert "umbral" in metrics
    assert len(comparison) == 4
