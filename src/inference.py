"""Paquete de inferencia común para MLflow, API y demo; solo artefactos propios."""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.preprocesado import FEATURE_COLUMNS, split_features_target
from src.train import sha256


class ModelLoadError(RuntimeError):
    """El paquete de modelo no está disponible o no es consistente."""


def save_bundle(model, preprocessor, destination: Path, *, kind: str, name: str,
                threshold: float, dataset_hash: str, metadata: dict | None = None) -> Path:
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    if kind not in {"keras", "sklearn"} or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Tipo de modelo o umbral inválido.")
    model_file = "model.keras" if kind == "keras" else "model.joblib"
    if kind == "keras":
        model.save(destination / model_file)
    else:
        joblib.dump(model, destination / model_file)
    joblib.dump(preprocessor, destination / "preprocessor.joblib")
    config = {"schema_version": 1, "kind": kind, "name": name, "threshold": float(threshold),
              "features": list(FEATURE_COLUMNS), "dataset_sha256": dataset_hash,
              "model_sha256": sha256(destination / model_file),
              "preprocessor_sha256": sha256(destination / "preprocessor.joblib"),
              "metadata": metadata or {}}
    (destination / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    return destination


class BundlePredictor:
    def __init__(self, path: Path):
        self.path = Path(path)
        try:
            self.config = json.loads((self.path / "config.json").read_text())
            self.version = sha256(self.path / "config.json")[:16]
            config = self.config
            if config["schema_version"] != 1 or config["features"] != list(FEATURE_COLUMNS):
                raise ValueError("Esquema de features incompatible.")
            if config["kind"] not in {"keras", "sklearn"}:
                raise ValueError("Tipo de modelo no soportado.")
            threshold = float(config["threshold"])
            if not math.isfinite(threshold) or not 0 <= threshold <= 1:
                raise ValueError("Umbral inválido.")
            model_file = "model.keras" if config["kind"] == "keras" else "model.joblib"
            for filename, hash_key in [(model_file, "model_sha256"), ("preprocessor.joblib", "preprocessor_sha256")]:
                if sha256(self.path / filename) != config[hash_key]:
                    raise ValueError(f"Integridad incorrecta: {filename}.")
            self.preprocessor = joblib.load(self.path / "preprocessor.joblib")
            if list(self.preprocessor.feature_names_in_) != list(FEATURE_COLUMNS):
                raise ValueError("El preprocesador no corresponde a las features esperadas.")
            if config["kind"] == "keras":
                from src.keras_model import tensorflow_runtime
                _, keras = tensorflow_runtime()
                self.model = keras.models.load_model(self.path / model_file, compile=False, safe_mode=True)
            else:
                self.model = joblib.load(self.path / model_file)
                if list(self.model.classes_) != [0, 1]:
                    raise ValueError("Las clases del modelo no son [0, 1].")
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ModelLoadError(f"No se puede cargar el paquete en {self.path}: {exc}") from exc

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        features, _ = split_features_target(frame)
        transformed = self.preprocessor.transform(features).astype("float32")
        if self.config["kind"] == "keras":
            probabilities = np.asarray(self.model(transformed, training=False)).reshape(-1)
        else:
            probabilities = self.model.predict_proba(transformed)[:, 1]
        if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
            raise ValueError("El modelo devolvió probabilidades inválidas.")
        return pd.DataFrame({"prediction": (probabilities >= self.config["threshold"]).astype(int),
                             "probability": probabilities.astype(float)}, index=frame.index)

    def predict_record(self, record: dict) -> dict:
        result = self.predict_frame(pd.DataFrame([record])).iloc[0]
        return {"prediction": int(result.prediction), "probability": float(result.probability),
                "threshold": self.config["threshold"], "model": self.config["name"],
                "model_version": self.version}
