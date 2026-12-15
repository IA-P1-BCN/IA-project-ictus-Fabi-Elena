"""Servicio de predicción reutilizado por los dos clientes."""

from pathlib import Path

from api.schemas import PatientInput, PredictionOutput
from api.storage import record_prediction
from src.inference import BundlePredictor


def predict_patient(predictor: BundlePredictor, patient: PatientInput, database: Path | None = None):
    record = patient.model_dump()
    result = PredictionOutput.model_validate(predictor.predict_record(record))
    if database is not None:
        record_prediction(database, record, result.model_dump())
    return result
