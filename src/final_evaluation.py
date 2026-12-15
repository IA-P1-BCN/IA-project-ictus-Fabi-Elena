"""Evaluación final única de los dos modelos fijados en validación (#10)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from src.comparison import compare, load_experiments
from src.evaluation import evaluate_predictions, METRIC_COLUMNS
from src.inference import BundlePredictor
from src.train import DEFAULT_DATA, load_data, make_splits, RANDOM_STATE, sha256

DEFAULT_OUTPUT = Path("docs/final_evaluation.json")
DEFAULT_REPORT = Path("docs/GENERALIZACION.md")


class FinalEvaluationError(ValueError):
    """La evaluación no puede repetirse o no corresponde a la selección fijada."""


def freeze_plan(experiments: dict, bundles: Path, dataset_hash: str) -> dict:
    comparison = compare(experiments)
    selected = comparison["selected"]["modelo"]
    if selected != experiments.get("selected"):
        raise FinalEvaluationError("La selección documentada no coincide con validación.")
    if dataset_hash != experiments["dataset_sha256"]:
        raise FinalEvaluationError("El dataset no coincide con los experimentos registrados.")
    models = {}
    for name in dict.fromkeys([selected, comparison["best_keras"]]):
        directory = bundles / name / "bundle"
        config = json.loads((directory / "config.json").read_text())
        if config["name"] != name or config["dataset_sha256"] != dataset_hash:
            raise FinalEvaluationError(f"El paquete {name} no corresponde al experimento.")
        if config["threshold"] != experiments["results"][name]["umbral"]:
            raise FinalEvaluationError(f"El umbral de {name} cambió después de validación.")
        if config["metadata"]["parameters"].get("seed") != RANDOM_STATE:
            raise FinalEvaluationError(f"La semilla de {name} no coincide con el split.")
        filename = {"sklearn": "model.joblib", "keras": "model.keras"}[config["kind"]]
        for file, key in [(filename, "model_sha256"), ("preprocessor.joblib", "preprocessor_sha256")]:
            if sha256(directory / file) != config[key]:
                raise FinalEvaluationError(f"Integridad incorrecta de {name}/{file}.")
        models[name] = {"kind": config["kind"], "threshold": config["threshold"],
                        "config_sha256": sha256(directory / "config.json"),
                        "model_sha256": config["model_sha256"],
                        "preprocessor_sha256": config["preprocessor_sha256"],
                        "parameters": config["metadata"]["parameters"],
                        "training_versions": config["metadata"]["versions"]}
    return {"dataset_sha256": dataset_hash, "random_state": RANDOM_STATE,
            "split": experiments["split"], "experiment_batch": experiments["batch_id"],
            "selected_before_test": selected, "best_keras_before_test": comparison["best_keras"],
            "selection_rule": experiments["selection_rule"], "models": models}


def render_report(result: dict, path: Path):
    plan = result["plan"]
    lines = ["# Generalización final · tarea #10", "",
             f"Evaluación realizada el **{result['evaluated_at']}**. Plan fijado antes de inferir: `{result['plan_sha256']}`.", "",
             f"Modelo elegido en validación: **{plan['selected_before_test']}**. Mejor red fijada: **{plan['best_keras_before_test']}**.",
             "Ambos modelos y sus umbrales se fijaron antes de consultar el test y se evaluaron en una única ejecución. "
             "El test sirve para informar rendimiento y brecha de generalización; no modifica la elección, los pesos ni los umbrales.", "",
             f"Dataset SHA-256: `{plan['dataset_sha256']}`. Split estratificado 60/20/20, semilla {plan['random_state']}.", "",
             "| Modelo | Conjunto | N | Positivos | Recall | Precisión | F1 | AUC-ROC | Accuracy | Umbral |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, results in result["models"].items():
        for split in ["train", "validation", "test"]:
            m = results[split]
            lines.append(f"| {name} | {split} | {m['n']} | {m['positivos']} | {m['recall']:.3f} | {m['precision']:.3f} | {m['f1']:.3f} | {m['roc_auc']:.3f} | {m['accuracy']:.3f} | {m['umbral']:.2f} |")
    lines += ["", "## Diferencia train–test", "", "Valores en puntos porcentuales, calculados como train menos test. "
              "La alerta del proyecto se activa cuando el valor absoluto supera 5 puntos; no es una prueba estadística de sobreajuste.", "",
              "| Modelo | Recall | Precisión | F1 | AUC-ROC | Accuracy |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, results in result["models"].items():
        gap = results["gap_points"]
        lines.append(f"| {name} | " + " | ".join(f"{gap[key]:+.2f}" for key in METRIC_COLUMNS) + " |")
    keras_name = plan["best_keras_before_test"]
    keras = result["models"][keras_name]
    alerted = [key for key, value in keras["gap_points"].items() if abs(value) > 5]
    lines += ["", f"La red Keras presenta una brecha de **{keras['gap_points']['recall']:+.2f} puntos de recall** y "
              f"**{keras['gap_points']['roc_auc']:+.2f} puntos de AUC-ROC**."]
    if alerted:
        lines += ["La alerta de 5 puntos se supera en: **" + ", ".join(alerted) + "**. "
                  "Las diferencias se interpretan con su signo: una caída en test puede indicar una brecha de generalización, "
                  "pero este split pequeño no permite atribuirla solo a sobreajuste. Se documentan sin reajustar el modelo con test."]
    else:
        lines += ["Ninguna de las cinco métricas supera la alerta absoluta de 5 puntos. "
                  "Esto no demuestra ausencia de sobreajuste: el número de positivos es pequeño y la selección reutilizó validación."]
    lines += ["", "Un valor positivo indica peor métrica en test; un valor negativo indica mejor métrica en test. "
              "Las diferencias entre modelos en test no se usan para elegir un nuevo ganador. La precisión sigue siendo limitada "
              "y la salida no está calibrada como riesgo clínico futuro.", "", "## Matrices de confusión de test", "",
              "Filas: clase real 0/1. Columnas: predicción 0/1; formato `[[TN, FP], [FN, TP]]`."]
    for name, results in result["models"].items():
        lines += ["", f"- **{name}**: `{results['test']['matriz_confusion']}`."]
    lines += ["", "## Registro y reutilización", "",
              "[final_evaluation.json](final_evaluation.json) conserva únicamente métricas agregadas y el plan con hashes. "
              "Los experimentos de validación originales permanecen como registro histórico anterior a esta evaluación.", "",
              "```bash", "python -m src.final_evaluation", "```", "",
              "Si el JSON ya existe, el comando reutiliza los resultados y regenera este informe **sin volver a inferir sobre test**. "
              "Un bloqueo creado antes de la inferencia impide reintentar silenciosamente una ejecución incompleta. "
              "No borrar el registro para ajustar decisiones después de ver test.", "",
              "La tarea #10 queda respaldada por estas métricas, las curvas y EarlyStopping ya registrados. "
              "Elena puede reutilizar los resultados para #20; siguen pendientes sus importancias y el informe final conjunto.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def evaluate_once(data=DEFAULT_DATA, experiments_path=Path("docs/experiments.json"),
                  bundles=Path("modelos/experiments"), output=DEFAULT_OUTPUT, report=DEFAULT_REPORT):
    output, report, bundles, data = map(Path, [output, report, bundles, data])
    if output.exists():
        result = json.loads(output.read_text())
        if result.get("schema_version") != 1 or result.get("test_evaluated") is not True:
            raise FinalEvaluationError("El registro final existente no es válido; no se reevaluará test.")
        render_report(result, report)
        return result, True
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_suffix(output.suffix + ".lock")
    if lock.exists():
        raise FinalEvaluationError("Ya existe un bloqueo de evaluación: revisar la ejecución previa antes de cualquier reintento.")
    experiments = load_experiments(experiments_path)
    plan = freeze_plan(experiments, bundles, sha256(data))
    plan_path = output.with_name(output.stem + "_plan.json")
    if plan_path.exists():
        if json.loads(plan_path.read_text()) != plan:
            raise FinalEvaluationError("El plan previamente fijado no coincide; no se evaluará test.")
    else:
        with plan_path.open("x", encoding="utf-8") as handle:
            json.dump(plan, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
    frame = load_data(data)
    train, validation, test = make_splits(frame)
    if plan["split"] != {"train": len(train), "validation": len(validation), "test_reserved": len(test)}:
        raise FinalEvaluationError("El split no coincide con los experimentos.")
    predictors = {name: BundlePredictor(bundles / name / "bundle") for name in plan["models"]}
    fingerprint = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    with lock.open("x", encoding="utf-8") as handle:
        json.dump({"state": "started", "plan_sha256": fingerprint, "plan": plan}, handle, indent=2)
    result = {"schema_version": 1, "evaluated_at": datetime.now(timezone.utc).isoformat(),
              "test_evaluated": True, "selection_changed_after_test": False,
              "plan_sha256": fingerprint, "plan": plan, "models": {}}
    for name, predictor in predictors.items():
        threshold = plan["models"][name]["threshold"]
        metrics = {split: evaluate_predictions(part["stroke"], predictor.predict_frame(part)["probability"], threshold)
                   for split, part in [("train", train), ("test", test)]}
        metrics["validation"] = experiments["results"][name]
        metrics["gap_points"] = {key: 100 * (metrics["train"][key] - metrics["test"][key]) for key in METRIC_COLUMNS}
        result["models"][name] = metrics
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(output)
    lock.write_text(json.dumps({"state": "completed", "plan_sha256": fingerprint}, indent=2) + "\n")
    render_report(result, report)
    return result, False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--experiments", type=Path, default=Path("docs/experiments.json"))
    parser.add_argument("--bundles", type=Path, default=Path("modelos/experiments"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args(argv)
    result, reused = evaluate_once(args.data, args.experiments, args.bundles, args.output, args.report)
    print("Resultados existentes reutilizados; test no reevaluado." if reused else "Evaluación final registrada; selección y umbrales conservados.")
    for name, metrics in result["models"].items():
        print(f"{name}: test recall={metrics['test']['recall']:.3f}, AUC={metrics['test']['roc_auc']:.3f}; "
              f"brecha recall={metrics['gap_points']['recall']:+.2f} pp, AUC={metrics['gap_points']['roc_auc']:+.2f} pp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
