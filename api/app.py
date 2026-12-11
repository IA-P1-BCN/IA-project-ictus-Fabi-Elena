"""API FastAPI para servir el modelo de ictus."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from api.model_service import ModelNotAvailable, ModelService

load_dotenv()

app = FastAPI(
    title="Ictus API",
    description="Clasificación de ictus a partir de datos clínicos del paciente.",
    version="0.1.0",
)


@lru_cache(maxsize=1)
def get_service() -> ModelService:
    return ModelService(os.getenv("MODEL_DIR", "modelos/desbalance"))


class PatientData(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    gender: Literal["Male", "Female", "Other"]
    age: float = Field(ge=0, le=120)
    hypertension: int = Field(ge=0, le=1)
    heart_disease: int = Field(ge=0, le=1)
    ever_married: Literal["Yes", "No"]
    work_type: Literal["Private", "Self-employed", "Govt job", "children", "Never worked"]
    residence_type: Literal["Urban", "Rural"] = Field(alias="Residence_type")
    avg_glucose_level: float = Field(ge=0)
    bmi: float | None = Field(default=None, ge=0, le=100)
    smoking_status: Literal["formerly smoked", "never smoked", "smokes", "Unknown"]


class PredictionResponse(BaseModel):
    prediccion: int
    etiqueta: str
    probabilidad: float
    umbral: float
    modelo: str


@app.exception_handler(ModelNotAvailable)
async def model_not_available_handler(request, exc: ModelNotAvailable):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/health")
def health(service: ModelService = Depends(get_service)):
    info = service.health()
    if not info["model_loaded"]:
        raise HTTPException(status_code=503, detail=info)
    return info


@app.post("/predict", response_model=PredictionResponse)
def predict(patient: PatientData, service: ModelService = Depends(get_service)):
    record = patient.model_dump(by_alias=True)
    return service.predict(record)
