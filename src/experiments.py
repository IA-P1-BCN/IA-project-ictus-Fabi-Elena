"""Comparación reproducible: dos baselines y cinco configuraciones Keras en MLflow."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import shutil
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.desbalance import choose_recall_threshold, train_weighted, validation_probabilities
from src.inference import save_bundle
from src.keras_model import NetworkConfig, train_network
from src.selection import select_model
from src.tracking import MODEL_PACKAGES, configure_tracking, log_experiment
from src.train import DEFAULT_DATA, make_splits, load_data, sha256, train_baseline

CONFIGS = [NetworkConfig(), NetworkConfig(name="keras_64_32", units=(64, 32), dropout=0.3),
           NetworkConfig(name="keras_32", units=(32,), dropout=0.2),
           NetworkConfig(name="keras_64_32_lr_low", units=(64, 32), dropout=0.3, learning_rate=0.0003),
           NetworkConfig(name="keras_64_32_dropout", units=(64, 32), dropout=0.5)]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def plot_curves(curves, destination, title):
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.plot(range(1, len(curves["loss"]) + 1), curves["loss"], label="Train (ponderado)")
    ax.plot(range(1, len(curves["val_loss"]) + 1), curves["val_loss"], label="Validación (mismos pesos de clase)")
    ax.set(title=title, xlabel="Época", ylabel="Entropía cruzada binaria ponderada")
    ax.legend()
    fig.savefig(destination, dpi=140)
    plt.close(fig)


def run_experiments(data=DEFAULT_DATA, output=Path("modelos/experiments"), report=Path("docs"),
                    tracking_uri=None, epochs=80):
    frame = load_data(data)
    train, validation, test = make_splits(frame)
    output, report = Path(output), Path(report)
    output.mkdir(parents=True, exist_ok=True)
    (report / "figures").mkdir(parents=True, exist_ok=True)
    dataset_hash = sha256(data)
    versions = {name: importlib.metadata.version(name) for name in MODEL_PACKAGES}
    versions["python"] = platform.python_version()
    configure_tracking(tracking_uri)
    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    results, runs, details, bundles = {}, {}, {}, {}

    def record(name, model, preprocessor, metrics, kind, params, extra, curves=None):
        directory = output / name
        bundle = save_bundle(model, preprocessor, directory / "bundle", kind=kind, name=name,
                             threshold=metrics["umbral"], dataset_hash=dataset_hash,
                             metadata={"parameters": params, "versions": versions, "test_evaluated": False})
        evidence = directory / "evidence"
        write_json(evidence / "metrics.json", metrics)
        write_json(evidence / "details.json", extra)
        if curves:
            write_json(evidence / "history.json", curves)
            plot_curves(curves, evidence / "loss.png", name)
        tracking = log_experiment(name, bundle, metrics, params, evidence, dataset_hash, versions, batch_id)
        results[name], runs[name], details[name], bundles[name] = metrics, tracking, extra, bundle
        print(f"{name}: recall={metrics['recall']:.3f}, precision={metrics['precision']:.3f}, AUC={metrics['roc_auc']:.3f}; run={tracking['run_id']}", flush=True)

    model, preprocessor, metrics = train_baseline(train, validation)
    record("logistic_baseline", model, preprocessor, metrics, "sklearn", {"class_weight": "none", "seed": 42}, {"test_evaluated": False})
    model, preprocessor = train_weighted(train, validation)
    probabilities, target = validation_probabilities(model, preprocessor, validation)
    metrics = choose_recall_threshold(probabilities, target)
    record("logistic_balanced", model, preprocessor, metrics, "sklearn", {"class_weight": "balanced", "seed": 42}, {"test_evaluated": False})
    for template in CONFIGS:
        config = replace(template, epochs=epochs)
        model, preprocessor, metrics, curves, extra = train_network(train, validation, config)
        record(config.name, model, preprocessor, metrics, "keras", config.parameters(), extra, curves)
    selection = select_model(results)
    best = selection["modelo"]
    selected = output.parent / "selected"
    shutil.copytree(bundles[best], selected, dirs_exist_ok=True)
    best_keras = select_model({name: metrics for name, metrics in results.items() if name.startswith("keras_")})["modelo"]
    shutil.copy2(output / best_keras / "evidence/loss.png", report / "figures/keras_loss.png")
    summary = {"batch_id": batch_id, "dataset_sha256": dataset_hash, "versions": versions,
               "split": {"train": len(train), "validation": len(validation), "test_reserved": len(test)},
               "test_evaluated": False, "results": results, "runs": runs, "details": details,
               "selected": best, "best_keras": best_keras, "selection_rule": selection["motivo"]}
    summary["parameters"] = {name: json.loads((bundle / "config.json").read_text())["metadata"]["parameters"]
                             for name, bundle in bundles.items()}
    write_json(output / "summary.json", summary)
    write_json(report / "experiments.json", summary)
    lines = ["# Experimentos · Keras y MLflow", "", f"Lote `{batch_id}`; dataset SHA-256 `{dataset_hash}`.", "",
             "Dos baselines y cinco redes usan el mismo split estratificado 60/20/20 y semilla 42. Preprocesado y pesos de clase se ajustan solo en train. Test no se ha evaluado.", "",
             "La búsqueda propia modifica capas, Dropout y learning rate. Cada prueba registra parámetros, métricas homogéneas, curvas y un modelo MLflow pyfunc con preprocesado y umbral incluidos.", "",
             "| Modelo | Recall | Precisión | F1 | AUC-ROC | Umbral |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    lines += [f"| {name} | {m['recall']:.3f} | {m['precision']:.3f} | {m['f1']:.3f} | {m['roc_auc']:.3f} | {m['umbral']:.2f} |" for name, m in results.items()]
    lines += ["", f"Candidato según la regla existente: **{best}**. Mejor red: **{best_keras}**.", "", selection["motivo"], "",
              "La arquitectura elegida usa capas densas ReLU, Dropout y salida sigmoide; Adam y entropía cruzada binaria. EarlyStopping observa val_loss con paciencia 10, min_delta 0,0001 y restaura los mejores pesos. Los pesos de clase de train se aplican también a la pérdida de validación para hacer comparables ambas curvas. Las métricas de clasificación son sin ponderar.", "",
              "![Curvas de la mejor red](figures/keras_loss.png)", "", "## Sobreajuste", ""]
    chosen_config = summary["parameters"][best_keras]
    architecture = (f"Configuración de la mejor red: capas **{chosen_config['units']}**, Dropout **{chosen_config['dropout']}**, "
                    f"learning rate **{chosen_config['learning_rate']}** y batch **{chosen_config['batch_size']}**. "
                    "Se selecciona por las métricas de validación, no por el número de capas. La diferencia de precisión "
                    "respecto al baseline balanceado es pequeña y no demuestra superioridad estadística de ningún modelo.")
    lines.insert(lines.index("## Sobreajuste"), architecture + "\n")
    d = details[best_keras]
    lines += [f"Mejor red: {d['epochs_run']} épocas ejecutadas; mejores pesos de la época {d['best_epoch']}. Diferencia train–validación: recall **{d['train_validation_recall_gap'] * 100:.2f} puntos** y AUC-ROC **{d['train_validation_auc_gap'] * 100:.2f} puntos**.", "",
              "Una brecha superior a 5 puntos alerta sobre generalización. La selección de arquitectura y umbral reutiliza validación, así que estas métricas son optimistas; no son una estimación final independiente. La diferencia train–test de #10 queda pendiente de la evaluación única del informe #20, tras la revisión de la comparación #12.", "",
              "## Reproducción y evidencias", "", "```bash", "python -m src.experiments", "mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000", "```", "",
              "El resumen agregado y los IDs están en [experiments.json](experiments.json). Los runs/artefactos locales de MLflow no se versionan; se regeneran con el comando. `modelos/selected/` es el candidato para API y demo, no un modelo clínicamente validado.", "",
              "Fuentes técnicas: [EarlyStopping](https://keras.io/api/callbacks/early_stopping/) y [MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking/).", ""]
    (report / "EXPERIMENTOS.md").write_text("\n".join(lines))
    print(f"Candidato: {best}; paquete: {selected}; test reservado: {len(test)} filas.", flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=Path("modelos/experiments"))
    parser.add_argument("--report", type=Path, default=Path("docs"))
    parser.add_argument("--tracking-uri")
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs debe ser positivo")
    run_experiments(args.data, args.output, args.report, args.tracking_uri, args.epochs)


if __name__ == "__main__":
    main()
