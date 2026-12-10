"""Smoke real de entrenamiento, validación y serialización de una red pequeña."""

import numpy as np
import pytest

from src.inference import BundlePredictor, save_bundle
from src.keras_model import NetworkConfig, train_network
from src.preprocesado import split_features_target
from src.train import make_splits
from test_train import make_frame


def test_keras_training_and_bundle_roundtrip(tmp_path):
    train, validation, test = make_splits(make_frame())
    model, preprocessor, metrics, history, details = train_network(
        train, validation, NetworkConfig(units=(4,), epochs=2, patience=1, batch_size=16))
    assert 1 <= details["epochs_run"] <= 2
    assert "val_loss" in history
    assert metrics["n"] == len(validation)
    assert details["test_evaluated"] is False
    assert details["train_metrics"]["n"] == len(train)
    path = save_bundle(model, preprocessor, tmp_path / "keras", kind="keras", name="smoke",
                       threshold=metrics["umbral"], dataset_hash="synthetic")
    features, _ = split_features_target(validation)
    expected = np.asarray(model(preprocessor.transform(features).astype("float32"), training=False)).reshape(-1)
    restored = BundlePredictor(path).predict_frame(validation)
    np.testing.assert_allclose(restored.probability, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(restored.prediction, expected >= metrics["umbral"])


def test_invalid_network_settings_fail_early():
    with pytest.raises(ValueError):
        NetworkConfig(dropout=1)
    with pytest.raises(ValueError):
        NetworkConfig(epochs=0)
