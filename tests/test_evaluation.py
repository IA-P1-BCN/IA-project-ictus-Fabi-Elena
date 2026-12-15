"""Tests de métricas y comparación inicial de la tarea #8."""

import numpy as np
import pandas as pd

from src.evaluation import evaluate_dummy, evaluate_predictions, metrics_table
from src.train import make_splits


def make_frame(rows: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    target = np.zeros(rows, dtype=int)
    target[: rows // 10] = 1
    frame = pd.DataFrame(
        {
            "id": range(rows),
            "gender": rng.choice(["Male", "Female"], rows),
            "age": rng.normal(50, 15, rows).round(1),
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


def test_evaluate_predictions_con_predicciones_perfectas():
    metrics = evaluate_predictions([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])

    assert metrics["recall"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["accuracy"] == 1.0
    assert metrics["matriz_confusion"] == [[2, 0], [0, 2]]


def test_dummy_tiene_accuracy_alta_y_recall_cero():
    frame = make_frame()
    train, validation, _ = make_splits(frame)

    metrics = evaluate_dummy(train, validation)

    assert metrics["recall"] == 0.0
    assert metrics["precision"] == 0.0
    assert metrics["f1"] == 0.0
    assert metrics["roc_auc"] == 0.5
    assert metrics["accuracy"] > 0.8


def test_metrics_table_tiene_las_mismas_metricas_por_modelo():
    results = {
        "Dummy (siempre no)": {"recall": 0.0, "precision": 0.0, "f1": 0.0, "roc_auc": 0.5, "accuracy": 0.95},
        "Regresión logística": {"recall": 0.2, "precision": 0.3, "f1": 0.24, "roc_auc": 0.84, "accuracy": 0.9},
    }

    table = metrics_table(results)

    assert list(table["modelo"]) == ["Dummy (siempre no)", "Regresión logística"]
    assert list(table.columns) == [
        "modelo", "recall", "precision", "f1", "roc_auc", "accuracy", "umbral", "n", "positivos",
    ]
    assert table.loc[1, "roc_auc"] == 0.84
