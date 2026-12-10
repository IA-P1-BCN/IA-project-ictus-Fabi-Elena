"""Tracking MLflow con paquete autocontenido (modelo, preprocesado y umbral)."""

from __future__ import annotations

import importlib.metadata
import os
from pathlib import Path

import mlflow
import pandas as pd
from dotenv import load_dotenv

from src.inference import BundlePredictor
from src.preprocesado import NUMERIC_FEATURES, BINARY_FEATURES, CATEGORICAL_FEATURES

MODEL_PACKAGES = ["mlflow", "numpy", "pandas", "scikit-learn", "joblib", "tensorflow", "keras"]


def model_signature():
    from mlflow.models import ModelSignature
    from mlflow.types import ColSpec, Schema
    inputs = ([ColSpec("double", name) for name in NUMERIC_FEATURES]
              + [ColSpec("long", name) for name in BINARY_FEATURES]
              + [ColSpec("string", name) for name in CATEGORICAL_FEATURES])
    return ModelSignature(inputs=Schema(inputs), outputs=Schema([
        ColSpec("long", "prediction"), ColSpec("double", "probability")]))


class StrokePyfunc(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.predictor = BundlePredictor(Path(context.artifacts["bundle"]))

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        return self.predictor.predict_frame(model_input)


def configure_tracking(uri: str | None = None):
    load_dotenv()
    uri = uri or os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "ictus-stroke"))
    return uri


def log_experiment(name: str, bundle: Path, metrics: dict, parameters: dict, artifacts: Path,
                   dataset_hash: str, versions: dict, batch_id: str) -> dict:
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({"dataset_sha256": dataset_hash, "evaluation_split": "validation",
                         "test_evaluated": "false", "batch_id": batch_id})
        mlflow.log_params(parameters)
        mlflow.log_metrics({key: float(metrics[key]) for key in ["recall", "precision", "f1", "roc_auc", "accuracy", "umbral"]})
        mlflow.log_dict(versions, "environment.json")
        mlflow.log_artifacts(str(artifacts), artifact_path="evidence")
        info = mlflow.pyfunc.log_model(name="model", python_model=StrokePyfunc(),
                                       signature=model_signature(),
                                       artifacts={"bundle": str(bundle.resolve())},
                                       code_paths=[str(Path(__file__).parent.resolve())],
                                       pip_requirements=[f"{name}=={importlib.metadata.version(name)}" for name in MODEL_PACKAGES])
        return {"run_id": run.info.run_id, "model_uri": info.model_uri}
