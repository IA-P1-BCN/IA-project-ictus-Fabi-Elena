"""Evaluación única en test e informe del modelo seleccionado (#20)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.evaluation import evaluate_predictions
from src.preprocesado import FEATURE_COLUMNS, split_features_target
from src.train import TrainingError, load_data, make_splits, sha256

DEFAULT_DATA = Path("data/stroke.csv")
DEFAULT_MODEL_DIR = Path("modelos/desbalance")
DEFAULT_OUTPUT = Path("docs/test_metrics.json")
DEFAULT_EXPERIMENTS = Path("docs/experiments.json")
TOLERANCE = 1e-6
METRIC_KEYS = ("recall", "precision", "f1", "roc_auc", "accuracy", "umbral")


class ReportError(RuntimeError):
    """No se puede generar el informe con los artefactos o datos actuales."""


def load_artifacts(model_dir: Path):
    model_dir = Path(model_dir)
    try:
        model = joblib.load(model_dir / "model.joblib")
        preprocessor = joblib.load(model_dir / "preprocessor.joblib")
        metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReportError(f"No se pudieron cargar los artefactos en {model_dir}: {exc}") from exc
    return model, preprocessor, metrics


def evaluate_split(model, preprocessor, frame: pd.DataFrame, threshold: float) -> dict:
    features, target = split_features_target(frame)
    if target is None:
        raise ReportError("La evaluación necesita la columna target 'stroke'.")
    probabilities = model.predict_proba(preprocessor.transform(features))[:, 1]
    return evaluate_predictions(target, probabilities, threshold)


def compute_gaps(train_metrics: dict, test_metrics: dict) -> dict:
    gaps = {}
    for key in ("recall", "precision", "f1", "roc_auc"):
        difference = float(train_metrics[key]) - float(test_metrics[key])
        gaps[f"{key}_gap"] = difference
        gaps[f"{key}_gap_points"] = round(difference * 100, 4)
    return gaps


def permutation_importance(
    validation_frame: pd.DataFrame,
    preprocessor,
    model,
    n_repeats: int = 10,
    random_state: int = 42,
) -> list[dict]:
    features, target = split_features_target(validation_frame)
    if target is None:
        raise ReportError("La importancia necesita la columna target 'stroke'.")

    y = target.to_numpy()
    baseline = model.predict_proba(preprocessor.transform(features))[:, 1]
    baseline_auc = float(roc_auc_score(y, baseline))

    rows = []
    for index, column in enumerate(FEATURE_COLUMNS):
        values = features[column].to_numpy()
        drops = []
        for repeat in range(n_repeats):
            rng = np.random.default_rng(random_state + index * 100 + repeat)
            shuffled = features.copy()
            shuffled[column] = rng.permutation(values)
            probabilities = model.predict_proba(preprocessor.transform(shuffled))[:, 1]
            drops.append(baseline_auc - float(roc_auc_score(y, probabilities)))
        rows.append(
            {
                "variable": column,
                "importancia_auc_media": float(np.mean(drops)),
                "importancia_auc_std": float(np.std(drops)),
            }
        )
    return sorted(rows, key=lambda row: row["importancia_auc_media"], reverse=True)


def _close(left: float, right: float, tolerance: float = TOLERANCE) -> bool:
    return abs(float(left) - float(right)) <= tolerance


def validate_consistency(
    stored_metrics: dict,
    validation_metrics: dict,
    data_hash: str,
    train_size: int,
    validation_size: int,
    test_size: int,
    experiments_path: Path | None,
) -> dict:
    if stored_metrics.get("dataset_sha256") and stored_metrics["dataset_sha256"] != data_hash:
        raise ReportError("El hash del dataset no coincide con el de los artefactos.")
    expected_sizes = {
        "filas_train": train_size,
        "filas_validacion": validation_size,
        "filas_test": test_size,
    }
    for key, expected in expected_sizes.items():
        if key in stored_metrics and int(stored_metrics[key]) != expected:
            raise ReportError(f"El tamaño {key} no coincide con el split esperado.")
    for key in METRIC_KEYS:
        if key in stored_metrics and key in validation_metrics:
            if key == "umbral":
                if not _close(stored_metrics[key], validation_metrics[key]):
                    raise ReportError("El umbral guardado no coincide con la validación.")
            elif not _close(stored_metrics[key], validation_metrics[key]):
                raise ReportError(f"La métrica de validación '{key}' no coincide con la guardada.")

    experiments = {}
    if experiments_path is not None and Path(experiments_path).exists():
        try:
            experiments = json.loads(Path(experiments_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ReportError(f"No se pudo leer {experiments_path}: {exc}") from exc
        if experiments.get("test_evaluated") is True:
            raise ReportError("El test ya consta como evaluado en los experimentos.")
        selected = experiments.get("selected")
        reference = experiments.get("results", {}).get(selected)
        if reference:
            for key in ("recall", "precision", "f1", "roc_auc", "umbral"):
                if key in reference and not _close(reference[key], validation_metrics[key]):
                    raise ReportError(
                        f"El modelo no coincide con el experimento seleccionado '{selected}' ({key})."
                    )
        if experiments.get("dataset_sha256") and experiments["dataset_sha256"] != data_hash:
            raise ReportError("El hash del dataset no coincide con el de los experimentos.")
    return experiments


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--experiments", type=Path, default=DEFAULT_EXPERIMENTS)
    parser.add_argument("--n-repeats", type=int, default=10)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Sobrescribe un informe existente (el test debería evaluarse una sola vez).",
    )
    args = parser.parse_args(argv)

    if args.output.exists() and not args.force:
        stored = json.loads(args.output.read_text(encoding="utf-8"))
        print(f"Ya existe {args.output}; no se vuelve a evaluar el test.")
        print(f"Modelo: {stored.get('modelo')} | test: {stored.get('test_metrics')}")
        return 0

    try:
        frame = load_data(args.data)
        data_hash = sha256(args.data)
        model, preprocessor, stored_metrics = load_artifacts(args.model_dir)
        train_frame, validation_frame, test_frame = make_splits(frame)
        threshold = float(stored_metrics.get("umbral", 0.5))

        validation_metrics = evaluate_split(model, preprocessor, validation_frame, threshold)
        experiments = validate_consistency(
            stored_metrics,
            validation_metrics,
            data_hash,
            len(train_frame),
            len(validation_frame),
            len(test_frame),
            args.experiments,
        )
        train_metrics = evaluate_split(model, preprocessor, train_frame, threshold)
        test_metrics = evaluate_split(model, preprocessor, test_frame, threshold)
        gaps = compute_gaps(train_metrics, test_metrics)
        importances = permutation_importance(
            validation_frame, preprocessor, model, n_repeats=args.n_repeats
        )
    except (ReportError, TrainingError, OSError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1

    payload = {
        "modelo": experiments.get("selected", stored_metrics.get("modelo", "modelo")),
        "modelo_artefacto": stored_metrics.get("modelo"),
        "estrategia": stored_metrics.get("estrategia"),
        "umbral": threshold,
        "dataset_sha256": data_hash,
        "split": {
            "train": len(train_frame),
            "validation": len(validation_frame),
            "test": len(test_frame),
        },
        "train_metrics": train_metrics,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "gaps": gaps,
        "importancias": importances,
        "test_evaluado": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("Evaluación única en test")
    print(f"  modelo: {payload['modelo']} | umbral: {threshold:.2f}")
    print(f"  test: {len(test_frame)} filas | {test_metrics['positivos']} positivos")
    print(f"  recall: {test_metrics['recall']:.4f} | precisión: {test_metrics['precision']:.4f} | "
          f"F1: {test_metrics['f1']:.4f} | AUC-ROC: {test_metrics['roc_auc']:.4f}")
    print(f"  matriz de confusión: {test_metrics['matriz_confusion']}")
    print(f"  brecha train-test: recall {gaps['recall_gap_points']:.2f} pts | "
          f"AUC {gaps['roc_auc_gap_points']:.2f} pts")
    print("  variables con más peso (AUC, validación):")
    for row in importances[:10]:
        print(f"    {row['variable']:<20} {row['importancia_auc_media']:.4f}")
    print(f"  informe guardado en {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
