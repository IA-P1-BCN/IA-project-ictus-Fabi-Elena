"""Tests de la comparación baseline vs Keras de la tarea #12."""

import pytest

from src.comparison import (
    DEFAULT_EXPERIMENTS,
    ComparisonError,
    compare,
    load_experiments,
    main,
    same_validation,
)


def test_comparacion_real_usa_la_misma_validacion_y_la_regla():
    experiments = load_experiments(DEFAULT_EXPERIMENTS)
    data = compare(experiments)

    assert same_validation(experiments)
    assert len(data["table"]) == len(experiments["results"])
    assert data["table"].iloc[0]["modelo"] == data["selected"]["modelo"]
    assert data["selected"]["modelo"] == experiments["selected"]
    assert data["best_keras"] == experiments["best_keras"]
    assert set(data["table"]["familia"]) == {"Regresión logística", "Keras"}
    assert data["table"]["n"].nunique() == 1
    assert data["table"]["positivos"].nunique() == 1


def test_detecta_validacion_distinta():
    experiments = load_experiments(DEFAULT_EXPERIMENTS)
    first = next(iter(experiments["results"]))
    experiments["results"][first]["n"] += 1

    with pytest.raises(ComparisonError, match="misma validación"):
        compare(experiments)


def test_detecta_test_ya_evaluado():
    experiments = load_experiments(DEFAULT_EXPERIMENTS)
    experiments["test_evaluated"] = True

    with pytest.raises(ComparisonError, match="test"):
        compare(experiments)


def test_detecta_best_keras_documentado_inconsistente():
    experiments = load_experiments(DEFAULT_EXPERIMENTS)
    experiments["best_keras"] = "keras_inventado"

    with pytest.raises(ComparisonError, match="best_keras"):
        compare(experiments)


def test_cli_compara_los_experimentos_reales():
    assert main(["--experiments", str(DEFAULT_EXPERIMENTS)]) == 0
