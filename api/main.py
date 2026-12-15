"""Adaptador FastAPI para la carga de modelo y la persistencia de Fabiana."""

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import sqlite3

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

from api.schemas import PatientInput, PredictionOutput
from api.service import predict_patient
from src.inference import BundlePredictor, ModelLoadError


def create_app(model_dir: Path | None = None, database_path: str | None = None):
    load_dotenv()
    model_dir = Path(model_dir or os.getenv("MODEL_DIR", "modelos/selected"))
    database_setting = database_path if database_path is not None else os.getenv("PREDICTIONS_DB", "data/predictions.sqlite")
    database = Path(database_setting) if database_setting else None

    @asynccontextmanager
    async def lifespan(app):
        app.state.predictor = None
        try:
            app.state.predictor = BundlePredictor(model_dir)
        except ModelLoadError as exc:
            logging.getLogger(__name__).error("Modelo no disponible: %s", exc)
        yield

    app = FastAPI(title="Ictus · prototipo educativo", version="0.1.0",
                  description="Clasificación histórica para una demo con datos ficticios. No es diagnóstico ni riesgo futuro.",
                  lifespan=lifespan)

    @app.get("/health")
    def health():
        if app.state.predictor is None:
            raise HTTPException(503, "Modelo no disponible. Ejecuta python -m src.experiments antes de iniciar la API.")
        return {"status": "ok", "model": app.state.predictor.config["name"]}

    @app.post("/predict", response_model=PredictionOutput)
    def predict(patient: PatientInput):
        if app.state.predictor is None:
            raise HTTPException(503, "Modelo no disponible.")
        try:
            return predict_patient(app.state.predictor, patient, database)
        except (sqlite3.Error, OSError) as exc:
            logging.getLogger(__name__).error("No se pudo guardar la predicción: %s", exc)
            raise HTTPException(503, "No se pudo guardar la predicción. Comprueba la base de datos.") from exc

    return app


app = create_app()
