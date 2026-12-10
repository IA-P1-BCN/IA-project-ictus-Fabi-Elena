"""Informe EDA reproducible; las relaciones se exploran solo en entrenamiento."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.train import DEFAULT_DATA, load_data, make_splits, sha256

DESCRIPTIONS = {
    "id": "Identificador; se excluye del modelo.",
    "gender": "Categoría de género registrada (Female, Male, Other).",
    "age": "Edad en años; incluye edades fraccionarias.",
    "hypertension": "Hipertensión registrada: 0/1.",
    "heart_disease": "Enfermedad cardiaca registrada: 0/1.",
    "ever_married": "Matrimonio registrado: Yes/No.",
    "work_type": "Private, Self-employed, Govt_job, children o Never_worked.",
    "Residence_type": "Residencia: Urban/Rural.",
    "avg_glucose_level": "Nivel medio de glucosa registrado.",
    "bmi": "Índice de masa corporal; tiene valores ausentes.",
    "smoking_status": "never smoked, formerly smoked, smokes o Unknown.",
    "stroke": "Target: 1 indica ictus registrado, 0 ausencia registrada.",
}


def generate_report(data: Path, output: Path = Path("docs")) -> dict:
    frame = load_data(data)
    train, validation, test = make_splits(frame)
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    counts = frame.stroke.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    bars = ax.bar(["Sin ictus (0)", "Ictus (1)"], counts, color=["#276678", "#c65050"])
    ax.bar_label(bars, labels=[f"{n:,} ({n / len(frame):.1%})" for n in counts], padding=5)
    ax.set(title="Target · dataset completo (control de integridad)", ylabel="Registros", ylim=(0, 5600))
    fig.savefig(figures / "eda_target.png", dpi=140)
    plt.close(fig)
    missing = frame.isna().sum()
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.barh(missing.index, missing.values, color="#276678")
    ax.set(title="Valores ausentes · dataset completo", xlabel="Registros sin valor")
    fig.savefig(figures / "eda_nulos.png", dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, column, label in zip(axes, ["age", "avg_glucose_level", "bmi"], ["Edad", "Glucosa", "IMC"]):
        groups = [train.loc[train.stroke == target, column].dropna() for target in [0, 1]]
        ax.boxplot(groups, tick_labels=["Sin ictus", "Ictus"], showfliers=False)
        ax.set(title=label)
    fig.suptitle("Relaciones exploratorias · solo entrenamiento (sin outliers en el gráfico)")
    fig.savefig(figures / "eda_relaciones.png", dpi=140)
    plt.close(fig)
    medians = train.groupby("stroke")[["age", "avg_glucose_level", "bmi"]].median()
    rates = {column: train.groupby(column).stroke.agg(["count", "mean"]) for column in ["hypertension", "heart_disease"]}
    summary = {"dataset_sha256": sha256(data), "rows": len(frame), "columns": len(frame.columns),
               "positive": int(frame.stroke.sum()), "missing": {k: int(v) for k, v in missing.items()},
               "split": {"train": len(train), "validation": len(validation), "test_reserved": len(test)}}
    (output / "eda_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = ["# EDA · Stroke", "", "Fuente: [Stroke Prediction Dataset, fedesoriano](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset).",
             "", f"Comprobado: **{len(frame):,} filas, 12 columnas y {int(frame.stroke.sum())} positivos ({frame.stroke.mean():.2%})**.",
             f"SHA-256 del CSV: `{summary['dataset_sha256']}`.", "",
             "Reproducción: `python scripts/download_data.py` y `python -m src.eda`. El CSV, caché y modelos están excluidos de Git.", "",
             "Se inspeccionan forma, target y nulos globales para validar la descarga. Las relaciones y conclusiones de modelado se calculan **solo con entrenamiento**: split estratificado 60/20/20, semilla 42. Validación elige modelos y umbrales; test queda reservado.", "",
             "## Diccionario y nulos", "", "| Columna | Descripción | Nulos |", "| --- | --- | ---: |"]
    lines += [f"| `{name}` | {DESCRIPTIONS[name]} | {int(missing[name])} |" for name in frame.columns]
    lines += ["", "![Distribución del target](figures/eda_target.png)", "", "![Valores ausentes](figures/eda_nulos.png)", "",
              "## Relaciones en entrenamiento", "", "| Variable | Mediana sin ictus | Mediana con ictus |", "| --- | ---: | ---: |"]
    lines += [f"| {column} | {medians.loc[0, column]:.2f} | {medians.loc[1, column]:.2f} |" for column in medians.columns]
    lines += ["", "| Indicador | Valor | Registros de train | Proporción con ictus |", "| --- | ---: | ---: | ---: |"]
    lines += [f"| {column} | {value} | {int(row['count'])} | {row['mean']:.2%} |" for column, table in rates.items() for value, row in table.iterrows()]
    lines += ["", "![Relaciones en entrenamiento](figures/eda_relaciones.png)", "", "## Decisiones", "",
              "- La clase positiva es minoritaria: accuracy por sí sola resulta engañosa. Comparar con el dummy y priorizar recall, acompañándolo de precisión, F1 y AUC-ROC.",
              "- Imputar IMC con la mediana aprendida en train. Escalar numéricas y codificar categorías con el preprocesador común; ajustar todos sus parámetros exclusivamente en train.",
              "- Edad y glucosa presentan diferencias entre grupos en train. Hipertensión y enfermedad cardiaca son asociaciones exploratorias; no prueban causalidad ni rendimiento individual.",
              "- Conservar `Unknown` como categoría de tabaquismo; no equivale a no fumar. `Other` y `Never_worked` tienen pocos ejemplos: evitar conclusiones fuertes sobre esos grupos.",
              "- Excluir `id`. Los registros son históricos, no contienen seguimiento prospectivo y no permiten estimar riesgo futuro. No usar el prototipo para decisiones clínicas.", ""]
    (output / "eda.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=Path("docs"))
    args = parser.parse_args(argv)
    print(json.dumps(generate_report(args.data, args.output), indent=2))


if __name__ == "__main__":
    main()
