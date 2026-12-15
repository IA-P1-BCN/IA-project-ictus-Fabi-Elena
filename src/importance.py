"""Importancias por permutación del modelo seleccionado (#20)."""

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
from src.train import load_data, make_splits, sha256

DEFAULT_DATA = Path("data/stroke.csv")
DEFAULT_MODEL_DIR = Path("modelos/desbalance")
DEFAULT_EXPERIMENTS = Path("docs/experiments.json")
DEFAULT_OUTPUT = Path("docs/importance.json")
TOLERANCE = 1e-6


class ImportanceError(RuntimeError):
    """No se pueden calcular las importancias del modelo seleccionado."""


def load_artifacts(model_dir: Path):
    model_dir = Path(model_dir)
    try:
        model = joblib.load(model_dir / "model.joblib")
        preprocessor = joblib.load(model_dir / "preprocessor.joblib")
        metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ImportanceError(f"No se pudieron cargar los artefactos en {model_dir}: {exc}") from exc
    return model, preprocessor, metrics


def permutation_importance(
    validation_frame: pd.DataFrame,
    preprocessor,
    model,
    n_repeats: int = 10,
    random_state: int = 42,
) -> list[dict]:
    features, target = split_features_target(validation_frame)
    if target is None:
        raise ImportanceError("La importancia necesita la columna target 'stroke'.")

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


def _close(left: float, right: float) -> bool:
    return abs(float(left) - float(right)) <= TOLERANCE


def _validate(
    stored_metrics: dict,
    validation_metrics: dict,
    data_hash: str,
    train_size: int,
    validation_size: int,
    test_size: int,
    experiments_path: Path | None,
) -> tuple[str, dict]:
    if stored_metrics.get("dataset_sha256") and stored_metrics["dataset_sha256"] != data_hash:
        raise ImportanceError("El hash del dataset no coincide con el de los artefactos.")
    for key, expected in {
        "filas_train": train_size,
        "filas_validacion": validation_size,
        "filas_test": test_size,
    }.items():
        if key in stored_metrics and int(stored_metrics[key]) != expected:
            raise ImportanceError(f"El tamaño {key} no coincide con el split esperado.")
    for key in ("recall", "precision", "f1", "roc_auc", "umbral"):
        if key in stored_metrics and not _close(stored_metrics[key], validation_metrics[key]):
            raise ImportanceError(f"La métrica de validación '{key}' no coincide con la guardada.")

    experiments: dict = {}
    if experiments_path is not None and Path(experiments_path).exists():
        try:
            experiments = json.loads(Path(experiments_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ImportanceError(f"No se pudo leer {experiments_path}: {exc}") from exc
        if experiments.get("dataset_sha256") and experiments["dataset_sha256"] != data_hash:
            raise ImportanceError("El hash del dataset no coincide con el de los experimentos.")
        selected = experiments.get("selected", "")
        reference = experiments.get("results", {}).get(selected)
        if reference:
            for key in ("recall", "precision", "f1", "roc_auc", "umbral"):
                if key in reference and not _close(reference[key], validation_metrics[key]):
                    raise ImportanceError(
                        f"El modelo no coincide con el experimento seleccionado '{selected}' ({key})."
                    )
        return selected or stored_metrics.get("modelo", "modelo"), experiments

    return stored_metrics.get("modelo", "modelo"), experiments


def compute_importances(
    data: Path = DEFAULT_DATA,
    model_dir: Path = DEFAULT_MODEL_DIR,
    experiments_path: Path | None = DEFAULT_EXPERIMENTS,
    output: Path = DEFAULT_OUTPUT,
    n_repeats: int = 10,
) -> dict:
    try:
        frame = load_data(data)
        data_hash = sha256(data)
        model, preprocessor, stored_metrics = load_artifacts(model_dir)
        train_frame, validation_frame, test_frame = make_splits(frame)
        features, target = split_features_target(validation_frame)
        if target is None:
            raise ImportanceError("La validación necesita la columna target 'stroke'.")
        threshold = float(stored_metrics.get("umbral", 0.5))
        probabilities = model.predict_proba(preprocessor.transform(features))[:, 1]
        validation_metrics = evaluate_predictions(target, probabilities, threshold)
        selected, experiments = _validate(
            stored_metrics,
            validation_metrics,
            data_hash,
            len(train_frame),
            len(validation_frame),
            len(test_frame),
            experiments_path,
        )
        importances = permutation_importance(
            validation_frame, preprocessor, model, n_repeats=n_repeats
        )
    except (ImportanceError, OSError, ValueError) as exc:
        raise ImportanceError(str(exc)) from exc

    payload = {
        "modelo": selected,
        "modelo_artefacto": stored_metrics.get("modelo"),
        "umbral": threshold,
        "dataset_sha256": data_hash,
        "metodo": "Permutación sobre validación (caída de AUC); el test no se usa.",
        "repeticiones": n_repeats,
        "validacion": {
            "n": len(validation_frame),
            "positivos": int(validation_frame["stroke"].sum()),
        },
        "importancias": importances,
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--experiments", type=Path, default=DEFAULT_EXPERIMENTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n-repeats", type=int, default=10)
    args = parser.parse_args(argv)

    try:
        payload = compute_importances(
            data=args.data,
            model_dir=args.model_dir,
            experiments_path=args.experiments,
            output=args.output,
            n_repeats=args.n_repeats,
        )
    except ImportanceError as exc:
        print(f"Error: {exc}")
        return 1

    print(f"Importancias de {payload['modelo']} (validación, caída de AUC)")
    for row in payload["importancias"]:
        print(f"  {row['variable']:<20} {row['importancia_auc_media']:.4f} ± {row['importancia_auc_std']:.4f}")
    print(f"Guardado en {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
