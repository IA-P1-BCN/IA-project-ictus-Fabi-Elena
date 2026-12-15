"""Validación cruzada estratificada del baseline (#24)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from src.evaluation import METRIC_COLUMNS, evaluate_predictions
from src.preprocesado import fit_preprocessor, split_features_target
from src.train import RANDOM_STATE, TrainingError, load_data, make_splits, sha256

DEFAULT_DATA = Path("data/stroke.csv")
DEFAULT_OUTPUT = Path("docs/cross_validation.json")
DEFAULT_EXPERIMENTS = Path("docs/experiments.json")
MODEL_CONFIGS = {
    "logistic_baseline": None,
    "logistic_balanced": "balanced",
}
FALLBACK_THRESHOLDS = {"logistic_baseline": 0.5, "logistic_balanced": 0.52}


class CrossValidationError(RuntimeError):
    """No se puede ejecutar la validación cruzada."""


def _summary(folds: list[dict]) -> dict:
    summary = {}
    for metric in METRIC_COLUMNS:
        values = [float(fold[metric]) for fold in folds if fold.get(metric) is not None]
        if not values:
            summary[metric] = {"mean": None, "std": None, "min": None, "max": None}
            continue
        summary[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }
    return summary


def cross_validate_baseline(
    train_frame: pd.DataFrame,
    n_splits: int = 5,
    class_weight: str | None = None,
    threshold: float = 0.5,
    random_state: int = RANDOM_STATE,
) -> dict:
    """StratifiedKFold sobre train; el preprocesado se ajusta dentro de cada fold."""
    features, target = split_features_target(train_frame)
    if target is None:
        raise CrossValidationError("El entrenamiento necesita la columna target 'stroke'.")
    if n_splits < 2:
        raise CrossValidationError("n_splits debe ser al menos 2.")

    y = target.to_numpy()
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = []

    for fold, (train_index, validation_index) in enumerate(splitter.split(features, y), start=1):
        fold_train = train_frame.iloc[train_index]
        fold_validation = train_frame.iloc[validation_index]

        preprocessor = fit_preprocessor(fold_train)
        train_features, train_target = split_features_target(fold_train)
        validation_features, validation_target = split_features_target(fold_validation)
        if train_target is None or validation_target is None:
            raise CrossValidationError("Faltan targets en un fold.")

        model = LogisticRegression(
            max_iter=1000, class_weight=class_weight, random_state=random_state
        )
        model.fit(preprocessor.transform(train_features), train_target)
        probabilities = model.predict_proba(preprocessor.transform(validation_features))[:, 1]
        metrics = evaluate_predictions(validation_target, probabilities, threshold)
        folds.append(
            {
                "fold": fold,
                "train_n": int(len(fold_train)),
                "validation_n": int(len(fold_validation)),
                "validation_positivos": int(validation_target.sum()),
                **metrics,
            }
        )

    return {
        "n_splits": n_splits,
        "class_weight": class_weight,
        "threshold": float(threshold),
        "random_state": random_state,
        "folds": folds,
        "summary": _summary(folds),
    }


def run_cross_validation(
    data: Path = DEFAULT_DATA,
    output: Path = DEFAULT_OUTPUT,
    experiments_path: Path = DEFAULT_EXPERIMENTS,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> dict:
    try:
        frame = load_data(data)
        data_hash = sha256(data)
        train_frame, validation_frame, test_frame = make_splits(frame, random_state=random_state)
    except (TrainingError, OSError, ValueError) as exc:
        raise CrossValidationError(str(exc)) from exc

    experiments = {}
    if experiments_path is not None and Path(experiments_path).exists():
        try:
            experiments = json.loads(Path(experiments_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CrossValidationError(f"No se pudo leer {experiments_path}: {exc}") from exc
        if experiments.get("dataset_sha256") and experiments["dataset_sha256"] != data_hash:
            raise CrossValidationError("El hash del dataset no coincide con el de los experimentos.")

    models = {}
    for name, class_weight in MODEL_CONFIGS.items():
        reference = experiments.get("results", {}).get(name, {})
        threshold = float(reference.get("umbral", FALLBACK_THRESHOLDS[name]))
        cv = cross_validate_baseline(
            train_frame,
            n_splits=n_splits,
            class_weight=class_weight,
            threshold=threshold,
            random_state=random_state,
        )
        cv["simple_validation"] = reference or None
        models[name] = cv

    payload = {
        "dataset_sha256": data_hash,
        "random_state": random_state,
        "n_splits": n_splits,
        "cv_scope": "Solo el split de entrenamiento; validación usada para comparar; test no usado.",
        "split": {
            "train": len(train_frame),
            "validation": len(validation_frame),
            "test_reserved": len(test_frame),
        },
        "models": models,
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return payload


def _format_summary(model: dict) -> pd.DataFrame:
    summary = model["summary"]
    rows = []
    for key, label in [
        ("recall", "Recall"),
        ("precision", "Precisión"),
        ("f1", "F1"),
        ("roc_auc", "AUC-ROC"),
        ("accuracy", "Accuracy"),
    ]:
        stats = summary[key]
        rows.append(
            {
                "métrica": label,
                "media": stats["mean"],
                "std": stats["std"],
                "min": stats["min"],
                "max": stats["max"],
            }
        )
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--experiments", type=Path, default=DEFAULT_EXPERIMENTS)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args(argv)

    try:
        payload = run_cross_validation(
            data=args.data,
            output=args.output,
            experiments_path=args.experiments,
            n_splits=args.n_splits,
            random_state=args.seed,
        )
    except CrossValidationError as exc:
        print(f"Error: {exc}")
        return 1

    for name, model in payload["models"].items():
        print(f"\n{name} (umbral {model['threshold']:.2f}, class_weight={model['class_weight']})")
        print(_format_summary(model).to_string(index=False))
    print(f"\nGuardado en {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
