"""Tratamiento del desbalance para la regresión logística (#11)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.evaluation import evaluate_predictions, metrics_table
from src.preprocesado import fit_preprocessor, split_features_target
from src.train import (
    DEFAULT_DATA,
    RANDOM_STATE,
    TrainingError,
    load_data,
    make_splits,
    save_artifacts,
    sha256,
    train_baseline,
)

DEFAULT_OUTPUT = Path("modelos/desbalance")
MIN_RECALL = 0.80
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.01), 2)


def train_weighted(train_frame, validation_frame):
    """Entrena la regresión logística con class_weight='balanced'."""
    features, target = split_features_target(train_frame)
    if target is None:
        raise TrainingError("El entrenamiento necesita la columna target 'stroke'.")

    preprocessor = fit_preprocessor(train_frame)
    model = LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
    )
    model.fit(preprocessor.transform(features), target)
    return model, preprocessor


def validation_probabilities(model, preprocessor, frame):
    """Probabilidades de la clase positiva sobre un conjunto con target."""
    features, target = split_features_target(frame)
    if target is None:
        raise TrainingError("La evaluación necesita la columna target 'stroke'.")
    probabilities = model.predict_proba(preprocessor.transform(features))[:, 1]
    return probabilities, target


def threshold_metrics(probabilities, target, threshold: float) -> dict:
    return evaluate_predictions(target, probabilities, threshold)


def choose_f1_threshold(probabilities, target) -> dict:
    """Umbral que maximiza F1 en validación (desempate: mayor recall)."""
    candidates = [threshold_metrics(probabilities, target, t) for t in THRESHOLDS]
    return max(candidates, key=lambda metrics: (metrics["f1"], metrics["recall"]))


def choose_recall_threshold(probabilities, target, min_recall: float = MIN_RECALL) -> dict:
    """Mayor precisión entre los umbrales que alcanzan el recall mínimo."""
    candidates = [threshold_metrics(probabilities, target, t) for t in THRESHOLDS]
    valid = [metrics for metrics in candidates if metrics["recall"] >= min_recall]
    if not valid:
        return max(candidates, key=lambda metrics: (metrics["recall"], metrics["precision"]))
    return max(valid, key=lambda metrics: (metrics["precision"], metrics["f1"], metrics["umbral"]))


def compare_strategies(train_frame, validation_frame):
    """Compara sin tratar, balanceado y balanceado con dos umbrales."""
    _, _, baseline_metrics = train_baseline(train_frame, validation_frame)
    model, preprocessor = train_weighted(train_frame, validation_frame)
    probabilities, target = validation_probabilities(model, preprocessor, validation_frame)

    results = {
        "Sin tratar @0,5": baseline_metrics,
        "Balanceado @0,5": threshold_metrics(probabilities, target, 0.5),
        "Balanceado + umbral F1": choose_f1_threshold(probabilities, target),
        "Balanceado + umbral recall≥0,80": choose_recall_threshold(probabilities, target),
    }
    chosen = results["Balanceado + umbral recall≥0,80"]
    return model, preprocessor, chosen, results, metrics_table(results)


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
        model, preprocessor, chosen, results, table = compare_strategies(
            train_frame, validation_frame
        )
        extra = {
            "modelo": "RegresionLogisticaBalanceada",
            "estrategia": "class_weight=balanced",
            "min_recall": MIN_RECALL,
            "random_state": RANDOM_STATE,
            "dataset": str(args.data),
            "dataset_sha256": sha256(args.data),
            "filas_train": len(train_frame),
            "filas_validacion": len(validation_frame),
            "filas_test": len(test_frame),
        }
        save_artifacts(model, preprocessor, chosen, args.output, extra)
        (args.output / "comparison.json").write_text(
            json.dumps(results, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except (TrainingError, OSError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1

    print("Tratamiento del desbalance · comparación en validación")
    print(table.to_string(index=False))
    print(f"\n  estrategia elegida: class_weight=balanced + umbral {chosen['umbral']:.2f}")
    print(f"  recall: {chosen['recall']:.4f} | precisión: {chosen['precision']:.4f} | F1: {chosen['f1']:.4f}")
    print(f"  guardado en {args.output}")
    print(f"  test reservado: {len(test_frame)} filas (no evaluado por este comando)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
