"""Tests del preprocesado común de la tarea #6."""

import numpy as np
import pandas as pd
import pytest

from src.preprocesado import (
    FEATURE_COLUMNS,
    PreprocessingError,
    fit_preprocessor,
    prepare_dataset,
    split_features_target,
    transform_features,
    transform_record,
)


def sample_frame(rows: int = 6) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": list(range(1, rows + 1)),
            "gender": ["Male", "Female", "Male", "Female", "Male", "Female"][:rows],
            "age": [20, 40, np.nan, 60, 80, 50][:rows],
            "hypertension": [0, 0, 1, 0, 1, 0][:rows],
            "heart_disease": [0, 0, 0, 1, 0, 0][:rows],
            "ever_married": ["No", "Yes", "Yes", "Yes", "No", "Yes"][:rows],
            "work_type": ["Private", "Self-employed", "Children", "Govt job", "Private", "Private"][:rows],
            "Residence_type": ["Urban", "Rural", "Urban", "Urban", "Rural", "Urban"][:rows],
            "avg_glucose_level": [80.0, 120.0, 90.0, np.nan, 200.0, 100.0][:rows],
            "bmi": [22.0, np.nan, 30.0, 25.0, 28.0, 24.0][:rows],
            "smoking_status": ["never smoked", "formerly smoked", "Unknown", "never smoked", "smokes", "Unknown"][:rows],
            "stroke": [0, 0, 1, 0, 1, 0][:rows],
        }
    )


def test_split_features_target_excluye_id_y_target():
    features, target = split_features_target(sample_frame())

    assert list(features.columns) == list(FEATURE_COLUMNS)
    assert "id" not in features.columns
    assert "stroke" not in features.columns
    assert target is not None
    assert len(target) == len(features)


def test_prepare_dataset_devuelve_x_sin_nulos():
    transformed, target, preprocessor = prepare_dataset(sample_frame())

    assert transformed.shape[0] == 6
    assert not np.isnan(transformed).any()
    assert target.tolist() == [0, 0, 1, 0, 1, 0]
    assert len(preprocessor.get_feature_names_out()) == transformed.shape[1]


def test_transform_acepta_categorias_nuevas_y_nulos():
    frame = sample_frame()
    preprocessor = fit_preprocessor(frame)
    transformed_train = transform_features(preprocessor, frame)

    nuevo = sample_frame(rows=2)
    nuevo.loc[0, "smoking_status"] = "categoria_nueva"
    nuevo.loc[0, "bmi"] = np.nan
    transformed_new = transform_features(preprocessor, nuevo)

    assert transformed_new.shape == (2, transformed_train.shape[1])
    assert not np.isnan(transformed_new).any()


def test_transform_record_para_la_api():
    frame = sample_frame()
    preprocessor = fit_preprocessor(frame)
    transformed_train = transform_features(preprocessor, frame)

    record = {column: frame.iloc[0][column] for column in FEATURE_COLUMNS}
    transformed = transform_record(preprocessor, record)

    assert transformed.shape == (1, transformed_train.shape[1])
    assert not np.isnan(transformed).any()


def test_transform_record_admite_bmi_nulo():
    frame = sample_frame()
    preprocessor = fit_preprocessor(frame)
    record = {column: frame.iloc[0][column] for column in FEATURE_COLUMNS}
    record["bmi"] = None

    transformed = transform_record(preprocessor, record)

    assert transformed.shape == (1, len(preprocessor.get_feature_names_out()))
    assert not np.isnan(transformed).any()


def test_falta_una_columna_obligatoria():
    frame = sample_frame().drop(columns=["bmi"])

    with pytest.raises(PreprocessingError, match="bmi"):
        split_features_target(frame)


def test_prepare_dataset_exige_target():
    frame = sample_frame().drop(columns=["stroke"])

    with pytest.raises(PreprocessingError, match="stroke"):
        prepare_dataset(frame)


def test_fit_preprocessor_funciona_sin_target():
    frame = sample_frame().drop(columns=["stroke"])

    preprocessor = fit_preprocessor(frame)

    assert len(preprocessor.get_feature_names_out()) > 0
