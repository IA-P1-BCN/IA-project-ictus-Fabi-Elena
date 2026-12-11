"""Preprocesado común para el baseline, Keras y la API."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "stroke"
ID_COLUMN = "id"

NUMERIC_FEATURES = ("age", "avg_glucose_level", "bmi")
BINARY_FEATURES = ("hypertension", "heart_disease")
CATEGORICAL_FEATURES = ("gender", "ever_married", "work_type", "Residence_type", "smoking_status")
FEATURE_COLUMNS = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES


class PreprocessingError(ValueError):
    """Los datos no tienen el formato esperado por el preprocesado."""


def split_features_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series | None]:
    """Separa las variables de entrada y el target, validando las columnas."""
    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise PreprocessingError(f"Faltan columnas obligatorias: {', '.join(missing)}")

    features = frame.loc[:, list(FEATURE_COLUMNS)].copy()
    target = frame[TARGET].copy() if TARGET in frame.columns else None
    return features, target


def build_preprocessor() -> ColumnTransformer:
    """Crea el preprocesado sin ajustar (imputación, escalado y one-hot)."""
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    binary = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, list(NUMERIC_FEATURES)),
            ("bin", binary, list(BINARY_FEATURES)),
            ("cat", categorical, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def fit_preprocessor(frame: pd.DataFrame) -> ColumnTransformer:
    """Ajusta el preprocesado con los datos de entrenamiento."""
    features, _ = split_features_target(frame)
    preprocessor = build_preprocessor()
    preprocessor.fit(features)
    return preprocessor


def transform_features(preprocessor: ColumnTransformer, frame: pd.DataFrame):
    """Aplica un preprocesado ya ajustado a un DataFrame."""
    features, _ = split_features_target(frame)
    return preprocessor.transform(features)


def prepare_dataset(frame: pd.DataFrame):
    """Ajusta el preprocesado y devuelve X, y y el preprocesador listo."""
    features, target = split_features_target(frame)
    if target is None:
        raise PreprocessingError("Falta la columna target 'stroke' para entrenar.")
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(features)
    return transformed, target.to_numpy(), preprocessor


def transform_record(preprocessor: ColumnTransformer, record: dict):
    """Transforma un único paciente (dict) para la API."""
    missing = [column for column in FEATURE_COLUMNS if column not in record]
    if missing:
        raise PreprocessingError(f"Faltan datos del paciente: {', '.join(missing)}")
    row = pd.DataFrame([{column: record[column] for column in FEATURE_COLUMNS}])
    for column in NUMERIC_FEATURES + BINARY_FEATURES:
        row[column] = pd.to_numeric(row[column], errors="coerce")
    return preprocessor.transform(row)
