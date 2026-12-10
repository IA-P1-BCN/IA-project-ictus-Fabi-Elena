"""Tests de la regla de elección del modelo final de la tarea #15."""

import json
from pathlib import Path

import pytest

from src.selection import MIN_RECALL, SelectionError, main, rank_models, select_model


def test_prioriza_recall_minimo_aunque_la_precision_sea_menor():
    results = {
        "Alta precisión": {"recall": 0.60, "precision": 0.40, "f1": 0.48, "roc_auc": 0.90, "umbral": 0.50},
        "Recall alto": {"recall": 0.82, "precision": 0.15, "f1": 0.25, "roc_auc": 0.84, "umbral": 0.52},
    }

    selection = select_model(results)

    assert selection["modelo"] == "Recall alto"
    assert selection["alcanza_recall_minimo"] is True
    assert selection["metricas"]["recall"] >= MIN_RECALL


def test_entre_candidatos_elige_mayor_precision():
    results = {
        "Precisión 0,15": {"recall": 0.85, "precision": 0.15, "f1": 0.26, "roc_auc": 0.84},
        "Precisión 0,20": {"recall": 0.82, "precision": 0.20, "f1": 0.32, "roc_auc": 0.83},
    }

    selection = select_model(results)

    assert selection["modelo"] == "Precisión 0,20"


def test_si_ninguno_alcanza_el_minimo_elige_mayor_recall():
    results = {
        "Recall 0,50": {"recall": 0.50, "precision": 0.30, "f1": 0.38, "roc_auc": 0.80},
        "Recall 0,70": {"recall": 0.70, "precision": 0.10, "f1": 0.18, "roc_auc": 0.75},
    }

    selection = select_model(results)

    assert selection["modelo"] == "Recall 0,70"
    assert selection["alcanza_recall_minimo"] is False


def test_tabla_ordenada_y_con_la_columna_de_la_regla():
    results = {
        "A": {"recall": 0.90, "precision": 0.10, "f1": 0.18, "roc_auc": 0.80},
        "B": {"recall": 0.85, "precision": 0.20, "f1": 0.32, "roc_auc": 0.79},
        "C": {"recall": 0.40, "precision": 0.90, "f1": 0.55, "roc_auc": 0.95},
    }

    table = rank_models(results)

    assert list(table["modelo"]) == ["B", "A", "C"]
    assert list(table["posicion"]) == [1, 2, 3]
    assert list(table["alcanza_recall_minimo"]) == [True, True, False]


def test_error_sin_modelos():
    with pytest.raises(SelectionError, match="No hay modelos"):
        rank_models({})


def test_error_si_faltan_metricas():
    with pytest.raises(SelectionError, match="Faltan métricas"):
        rank_models({"A": {"recall": 0.8, "precision": 0.2}})


def test_cli_lee_resultados_y_elige(tmp_path: Path):
    results = {
        "base": {"recall": 0.00, "precision": 0.00, "f1": 0.00, "roc_auc": 0.84, "umbral": 0.50},
        "balanceado": {"recall": 0.82, "precision": 0.15, "f1": 0.25, "roc_auc": 0.83, "umbral": 0.52},
    }
    path = tmp_path / "results.json"
    path.write_text(json.dumps(results), encoding="utf-8")

    code = main(["--results", str(path)])

    assert code == 0
