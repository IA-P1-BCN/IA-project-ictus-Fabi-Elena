"""Baseline de regresión logística con el preprocesado común."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.preprocesado import (
    PreprocessingError,
    TARGET,
    fit_preprocessor,
    split_features_target,
    transform_features,
)

RANDOM_STATE = 42
DEFAULT_DATA = Path("data/stroke.csv")
DEFAULT_OUTPUT = Path("modelos/baseline")


class TrainingError(RuntimeError):
    """No se pudo entrenar o evaluar el modelo con los datos disponibles."""


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_data(path: Path = DEFAULT_DATA) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise TrainingError(
            f"No existe {path}. Descarga el dataset con 'python scripts/download_data.py'."
        )
    frame = pd.read_csv(path)
    if TARGET not in frame.columns:
        raise TrainingError(f"El CSV no contiene la columna target '{TARGET}'.")
    return frame


def make_splits(
    frame: pd.DataFrame,
    val_size: float = 0.2,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
):
    """Divide en train/validación/test manteniendo la proporción de clases."""
    if not 0 < val_size < 1 or not 0 < test_size < 1 or val_size + test_size >= 1:
        raise TrainingError("Los tamaños de validación y test deben sumar menos de 1.")

    train_val, test = train_test_split(
        frame, test_size=test_size, stratify=frame[TARGET], random_state=random_state
    )
    relative_val = val_size / (1 - test_size)
    train, validation = train_test_split(
        train_val, test_size=relative_val, stratify=train_val[TARGET], random_state=random_state
    )
    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def evaluate_model(model, preprocessor, frame: pd.DataFrame, threshold: float = 0.5) -> dict:
    """Calcula las métricas del modelo sobre un DataFrame con target."""
    features, target = split_features_target(frame)
    if target is None:
        raise TrainingError("La evaluación necesita la columna target 'stroke'.")

    transformed = preprocessor.transform(features)
    probabilities = model.predict_proba(transformed)[:, 1]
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


def train_baseline(train_frame: pd.DataFrame, validation_frame: pd.DataFrame):
    """Ajusta preprocesado y regresión logística solo con entrenamiento."""
    features, target = split_features_target(train_frame)
    if target is None:
        raise TrainingError("El entrenamiento necesita la columna target 'stroke'.")

    preprocessor = fit_preprocessor(train_frame)
    transformed = preprocessor.transform(features)
    model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    model.fit(transformed, target)
    metrics = evaluate_model(model, preprocessor, validation_frame)
    return model, preprocessor, metrics


def save_artifacts(
    model,
    preprocessor,
    metrics: dict,
    output_dir: Path = DEFAULT_OUTPUT,
    extra: dict | None = None,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, output_dir / "model.joblib")
    joblib.dump(preprocessor, output_dir / "preprocessor.joblib")

    payload = dict(metrics)
    payload["variables"] = list(preprocessor.get_feature_names_out())
    if extra:
        payload.update(extra)
    (output_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args(argv)

    try:
        frame = load_data(args.data)
        train_frame, validation_frame, test_frame = make_splits(
            frame, val_size=args.val_size, test_size=args.test_size
        )
        model, preprocessor, metrics = train_baseline(train_frame, validation_frame)
        extra = {
            "modelo": "RegresionLogistica",
            "random_state": RANDOM_STATE,
            "dataset": str(args.data),
            "dataset_sha256": sha256(args.data),
            "filas_train": len(train_frame),
            "filas_validacion": len(validation_frame),
            "filas_test": len(test_frame),
        }
        payload = save_artifacts(model, preprocessor, metrics, args.output, extra)
    except (TrainingError, PreprocessingError, OSError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1

    print("Baseline de regresión logística")
    print(f"  validación: {payload['n']} filas, {payload['positivos']} positivos")
    print(f"  recall:    {payload['recall']:.4f}")
    print(f"  precisión: {payload['precision']:.4f}")
    print(f"  F1:        {payload['f1']:.4f}")
    print(f"  AUC-ROC:   {payload['roc_auc'] if payload['roc_auc'] is not None else '—'}")
    print(f"  matriz de confusión: {payload['matriz_confusion']}")
    print(f"  guardado en {args.output}")
    print(f"  test reservado: {len(test_frame)} filas (no evaluado todavía)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
