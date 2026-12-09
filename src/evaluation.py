"""Métricas y tablas de comparación de modelos."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.preprocesado import split_features_target

METRIC_COLUMNS = ("recall", "precision", "f1", "roc_auc", "accuracy")


def evaluate_predictions(target, probabilities, threshold: float = 0.5) -> dict:
    """Calcula las métricas a partir de probabilidades y un umbral."""
    target = pd.Series(target)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= threshold).astype(int)

    has_two_classes = target.nunique() == 2
    return {
        "n": int(len(target)),
        "positivos": int(target.sum()),
        "umbral": float(threshold),
        "accuracy": float(accuracy_score(target, predictions)),
        "recall": float(recall_score(target, predictions, pos_label=1, zero_division=0)),
        "precision": float(precision_score(target, predictions, pos_label=1, zero_division=0)),
        "f1": float(f1_score(target, predictions, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(target, probabilities)) if has_two_classes else None,
        "matriz_confusion": confusion_matrix(target, predictions, labels=[0, 1]).tolist(),
    }


def evaluate_dummy(train_frame: pd.DataFrame, validation_frame: pd.DataFrame, threshold: float = 0.5) -> dict:
    """Evalúa el modelo trivial que predice siempre la clase mayoritaria."""
    features_train, target_train = split_features_target(train_frame)
    features_validation, target_validation = split_features_target(validation_frame)
    if target_train is None or target_validation is None:
        raise ValueError("El modelo dummy necesita la columna target 'stroke'.")

    model = DummyClassifier(strategy="most_frequent")
    model.fit(features_train, target_train)
    probabilities = model.predict_proba(features_validation)

    if probabilities.shape[1] == 1:
        positive = 1.0 if int(model.classes_[0]) == 1 else 0.0
        probabilities = np.full(len(features_validation), positive)
    else:
        positive_column = list(model.classes_).index(1)
        probabilities = probabilities[:, positive_column]

    return evaluate_predictions(target_validation, probabilities, threshold)


def metrics_table(results: dict[str, dict]) -> pd.DataFrame:
    """Tabla comparativa con las mismas métricas para cada modelo."""
    rows = []
    for name, metrics in results.items():
        row = {"modelo": name}
        for column in METRIC_COLUMNS:
            row[column] = metrics.get(column)
        row["umbral"] = metrics.get("umbral")
        row["n"] = metrics.get("n")
        row["positivos"] = metrics.get("positivos")
        rows.append(row)
    columns = ["modelo", *METRIC_COLUMNS, "umbral", "n", "positivos"]
    return pd.DataFrame(rows, columns=columns)
