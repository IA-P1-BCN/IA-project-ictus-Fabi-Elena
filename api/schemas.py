"""Contrato de entrada estricto compartido por la API y Streamlit."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Binary = Annotated[int, Field(strict=True, ge=0, le=1)]

DEMO_PATIENT = {"gender": "Female", "age": 65.0, "hypertension": 1, "heart_disease": 0,
                "ever_married": "Yes", "work_type": "Private", "Residence_type": "Urban",
                "avg_glucose_level": 140.0, "bmi": 28.0, "smoking_status": "never smoked"}


class PatientInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False,
                              json_schema_extra={"examples": [DEMO_PATIENT]})

    gender: Literal["Female", "Male", "Other"]
    age: float = Field(ge=0, le=120)
    hypertension: Binary
    heart_disease: Binary
    ever_married: Literal["Yes", "No"]
    work_type: Literal["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
    Residence_type: Literal["Urban", "Rural"]
    avg_glucose_level: float = Field(gt=0, le=1000)
    bmi: float | None = Field(default=None, gt=0, le=100)
    smoking_status: Literal["never smoked", "formerly smoked", "smokes", "Unknown"]


class PredictionOutput(BaseModel):
    prediction: Literal[0, 1]
    probability: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    model: str
    model_version: str
