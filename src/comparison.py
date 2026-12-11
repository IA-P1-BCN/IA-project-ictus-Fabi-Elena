"""Comparación baseline vs Keras sobre validación (#12)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.selection import SelectionError, rank_models, select_model

DEFAULT_EXPERIMENTS = Path("docs/experiments.json")


class ComparisonError(ValueError):
    """Los experimentos no son comparables o faltan datos."""


def load_experiments(path: Path = DEFAULT_EXPERIMENTS) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ComparisonError(f"No se pudo leer {path}: {exc}") from exc


def family(name: str) -> str:
    if name.startswith("keras"):
        return "Keras"
    if name.startswith("logistic"):
        return "Regresión logística"
    return "Otro"


def same_validation(experiments: dict) -> bool:
    results = experiments.get("results", {})
    pairs = {(metrics.get("n"), metrics.get("positivos")) for metrics in results.values()}
    return len(pairs) == 1


def comparison_table(experiments: dict) -> pd.DataFrame:
    results = experiments.get("results")
    if not results:
        raise ComparisonError("No hay resultados de experimentos.")
    table = rank_models(results)
    table["familia"] = table["modelo"].map(family)
    table["n"] = table["modelo"].map(lambda name: results[name].get("n"))
    table["positivos"] = table["modelo"].map(lambda name: results[name].get("positivos"))
    columns = [
        "posicion", "modelo", "familia", "recall", "precision", "f1",
        "roc_auc", "umbral", "n", "positivos", "alcanza_recall_minimo",
    ]
    return table[columns]


def best_keras(experiments: dict) -> str:
    keras = {
        name: metrics
        for name, metrics in experiments.get("results", {}).items()
        if family(name) == "Keras"
    }
    if not keras:
        raise ComparisonError("No hay modelos Keras para comparar.")
    return select_model(keras)["modelo"]


def compare(experiments: dict) -> dict:
    results = experiments.get("results", {})
    if not results:
        raise ComparisonError("No hay resultados de experimentos.")
    if experiments.get("test_evaluated") is True:
        raise ComparisonError("El test ya fue evaluado; la comparación #12 exige test reservado.")
    if not same_validation(experiments):
        raise ComparisonError("Los modelos no comparten la misma validación (n y positivos).")

    selection = select_model(results)
    keras_best = best_keras(experiments)
    documented = experiments.get("best_keras")
    if documented and documented != keras_best:
        raise ComparisonError(
            f"best_keras documentado ({documented}) no coincide con la regla ({keras_best})."
        )

    return {
        "table": comparison_table(experiments),
        "selected": selection,
        "best_keras": keras_best,
        "baseline": results.get("logistic_baseline"),
        "balanced": results.get("logistic_balanced"),
        "keras": results.get(keras_best),
        "split": experiments.get("split"),
        "dataset_sha256": experiments.get("dataset_sha256"),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", type=Path, default=DEFAULT_EXPERIMENTS)
    args = parser.parse_args(argv)

    try:
        data = compare(load_experiments(args.experiments))
    except (ComparisonError, SelectionError) as exc:
        print(f"Error: {exc}")
        return 1

    print(data["table"].to_string(index=False))
    print(f"\nMejor Keras: {data['best_keras']}")
    print(f"Modelo elegido: {data['selected']['modelo']}")
    print(f"Motivo: {data['selected']['motivo']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
