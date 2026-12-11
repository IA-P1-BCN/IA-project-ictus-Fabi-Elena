"""Carga del modelo y predicción para la API."""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib

from src.preprocesado import transform_record

DEFAULT_MODEL_DIR = "modelos/desbalance"


class ModelNotAvailable(RuntimeError):
    """No se pudieron cargar los artefactos del modelo."""


class ModelService:
    def __init__(self, model_dir: str | Path | None = None):
        self.model_dir = Path(model_dir or os.getenv("MODEL_DIR", DEFAULT_MODEL_DIR))
        self._model = None
        self._preprocessor = None
        self._metrics: dict = {}
        self._threshold = 0.5

    @property
    def loaded(self) -> bool:
        return self._model is not None and self._preprocessor is not None

    def load(self) -> "ModelService":
        if self.loaded:
            return self
        try:
            self._model = joblib.load(self.model_dir / "model.joblib")
            self._preprocessor = joblib.load(self.model_dir / "preprocessor.joblib")
            self._metrics = json.loads(
                (self.model_dir / "metrics.json").read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelNotAvailable(
                f"No se pudo cargar el modelo desde {self.model_dir}. "
                "Ejecuta 'python -m src.desbalance' para generarlo."
            ) from exc
        self._threshold = float(self._metrics.get("umbral", 0.5))
        return self

    def health(self) -> dict:
        try:
            self.load()
        except ModelNotAvailable as exc:
            return {"status": "degraded", "model_loaded": False, "detalle": str(exc)}
        return {
            "status": "ok",
            "model_loaded": True,
            "modelo": self._metrics.get("modelo", "modelo"),
            "umbral": self._threshold,
            "variables": len(self._preprocessor.get_feature_names_out()),
        }

    def predict(self, record: dict) -> dict:
        self.load()
        transformed = transform_record(self._preprocessor, record)
        probability = float(self._model.predict_proba(transformed)[0, 1])
        prediction = int(probability >= self._threshold)
        return {
            "prediccion": prediction,
            "etiqueta": "ictus" if prediction == 1 else "no_ictus",
            "probabilidad": round(probability, 6),
            "umbral": self._threshold,
            "modelo": self._metrics.get("modelo", "modelo"),
        }
