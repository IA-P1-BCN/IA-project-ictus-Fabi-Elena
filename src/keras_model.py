"""Red densa reproducible con Dropout, class_weight y EarlyStopping."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.utils.class_weight import compute_class_weight

from src.desbalance import choose_recall_threshold
from src.evaluation import evaluate_predictions
from src.preprocesado import fit_preprocessor, split_features_target
from src.train import RANDOM_STATE


@dataclass(frozen=True)
class NetworkConfig:
    name: str = "keras_32_16"
    units: tuple[int, ...] = (32, 16)
    dropout: float = 0.2
    learning_rate: float = 0.001
    batch_size: int = 64
    epochs: int = 80
    patience: int = 10
    seed: int = RANDOM_STATE

    def __post_init__(self):
        if not self.units or any(unit <= 0 for unit in self.units):
            raise ValueError("Las capas deben tener un número positivo de unidades.")
        if not 0 <= self.dropout < 1 or self.learning_rate <= 0:
            raise ValueError("Dropout o learning_rate inválidos.")
        if self.epochs < 1 or self.batch_size < 1 or self.patience < 1:
            raise ValueError("epochs, batch_size y patience deben ser positivos.")

    def parameters(self):
        return {**asdict(self), "units": ",".join(map(str, self.units))}


def tensorflow_runtime():
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    os.environ.setdefault("KERAS_HOME", str(Path("data/.keras").resolve()))
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
    import tensorflow as tf
    import keras
    return tf, keras


def train_network(train_frame, validation_frame, config: NetworkConfig):
    tf, keras = tensorflow_runtime()
    keras.backend.clear_session()
    keras.utils.set_random_seed(config.seed)
    tf.config.experimental.enable_op_determinism()
    preprocessor = fit_preprocessor(train_frame)
    x_train, y_train = split_features_target(train_frame)
    x_val, y_val = split_features_target(validation_frame)
    x_train = preprocessor.transform(x_train).astype("float32")
    x_val = preprocessor.transform(x_val).astype("float32")
    y_train = y_train.to_numpy().astype("float32")
    y_val = y_val.to_numpy().astype("float32")
    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    options.experimental_deterministic = True

    def dataset(x, y, shuffle):
        ds = tf.data.Dataset.from_tensor_slices((x, y, weights[y.astype(int)].astype("float32")))
        if shuffle:
            ds = ds.shuffle(len(y), seed=config.seed, reshuffle_each_iteration=True)
        return ds.batch(config.batch_size).with_options(options)

    layers = [keras.layers.Input(shape=(x_train.shape[1],))]
    for units in config.units:
        layers.extend([keras.layers.Dense(units, activation="relu"), keras.layers.Dropout(config.dropout)])
    layers.append(keras.layers.Dense(1, activation="sigmoid"))
    model = keras.Sequential(layers, name=config.name)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=config.learning_rate),
                  loss="binary_crossentropy", metrics=[keras.metrics.AUC(name="auc"), keras.metrics.Recall(name="recall")],
                  weighted_metrics=[])
    callback = keras.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=config.patience,
                                              min_delta=0.0001, restore_best_weights=True)
    history = model.fit(dataset(x_train, y_train, True), validation_data=dataset(x_val, y_val, False),
                        epochs=config.epochs, callbacks=[callback, keras.callbacks.TerminateOnNaN()], verbose=0, shuffle=False)
    validation_probabilities = np.asarray(model(x_val, training=False)).reshape(-1)
    metrics = choose_recall_threshold(validation_probabilities, y_val)
    train_metrics = evaluate_predictions(y_train, np.asarray(model(x_train, training=False)).reshape(-1), metrics["umbral"])
    curves = {key: [float(value) for value in values] for key, values in history.history.items()}
    details = {"epochs_run": len(curves["loss"]), "best_epoch": int(callback.best_epoch) + 1,
               "class_weights": {str(i): float(value) for i, value in enumerate(weights)},
               "train_metrics": train_metrics, "validation_metrics": metrics,
               "train_validation_recall_gap": train_metrics["recall"] - metrics["recall"],
               "train_validation_auc_gap": train_metrics["roc_auc"] - metrics["roc_auc"],
               "test_evaluated": False}
    return model, preprocessor, metrics, curves, details
