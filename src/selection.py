"""Regla de elección del modelo final (#15)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

MIN_RECALL = 0.80
DEFAULT_RESULTS = Path("modelos/desbalance/comparison.json")

SELECTION_RULE = (
    "Se elige con métricas de validación, nunca con test. "
    f"Se descartan los modelos con recall < {MIN_RECALL:.2f}; si ninguno lo alcanza, "
    "se elige el de mayor recall. Entre los candidatos, se elige el de mayor precisión; "
    "desempate por F1 y después por AUC-ROC. El test se evalúa una sola vez al final."
)


class SelectionError(ValueError):
    """No hay datos suficientes para aplicar la regla de selección."""


def rank_models(results: dict[str, dict]) -> pd.DataFrame:
    """Ordena los modelos según la regla de selección."""
    if not results:
        raise SelectionError("No hay modelos para comparar.")

    rows = []
    required = ("recall", "precision", "f1", "roc_auc")
    for name, metrics in results.items():
        missing = [metric for metric in required if metric not in metrics]
        if missing:
            raise SelectionError(f"Faltan métricas en '{name}': {', '.join(missing)}")
        rows.append(
            {
                "modelo": name,
                "recall": float(metrics["recall"]),
                "precision": float(metrics["precision"]),
                "f1": float(metrics["f1"]),
                "roc_auc": float(metrics["roc_auc"]) if metrics["roc_auc"] is not None else float("-inf"),
                "umbral": metrics.get("umbral"),
            }
        )

    table = pd.DataFrame(rows)
    table["alcanza_recall_minimo"] = table["recall"] >= MIN_RECALL

    candidates = table[table["alcanza_recall_minimo"]]
    if not candidates.empty:
        ordered = candidates.sort_values(
            ["precision", "f1", "roc_auc"], ascending=False, kind="stable"
        )
        rest = table[~table["alcanza_recall_minimo"]].sort_values(
            ["recall", "precision", "f1", "roc_auc"], ascending=False, kind="stable"
        )
        table = pd.concat([ordered, rest], ignore_index=True)
    else:
        table = table.sort_values(
            ["recall", "precision", "f1", "roc_auc"], ascending=False, kind="stable"
        ).reset_index(drop=True)

    table["posicion"] = range(1, len(table) + 1)
    return table


def select_model(results: dict[str, dict]) -> dict:
    """Devuelve el modelo elegido, el motivo y la tabla ordenada."""
    table = rank_models(results)
    best = table.iloc[0]
    return {
        "modelo": str(best["modelo"]),
        "motivo": SELECTION_RULE,
        "alcanza_recall_minimo": bool(best["alcanza_recall_minimo"]),
        "metricas": {
            "recall": float(best["recall"]),
            "precision": float(best["precision"]),
            "f1": float(best["f1"]),
            "roc_auc": None if best["roc_auc"] == float("-inf") else float(best["roc_auc"]),
            "umbral": None if pd.isna(best["umbral"]) else float(best["umbral"]),
        },
        "tabla": table,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args(argv)

    try:
        results = json.loads(args.results.read_text(encoding="utf-8"))
        selection = select_model(results)
    except (OSError, json.JSONDecodeError, SelectionError) as exc:
        print(f"Error: {exc}")
        return 1

    print(selection["tabla"].to_string(index=False))
    print(f"\nModelo elegido: {selection['modelo']}")
    print(f"Motivo: {selection['motivo']}")
    print(f"Métricas: {selection['metricas']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
