"""Persistencia local de entradas y predicciones de demostración en SQLite."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


def record_prediction(path: Path, patient: dict, result: dict) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path, timeout=10) as connection:
        connection.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            input_json TEXT NOT NULL,
            prediction INTEGER NOT NULL CHECK(prediction IN (0, 1)),
            probability REAL NOT NULL CHECK(probability BETWEEN 0 AND 1),
            threshold REAL NOT NULL,
            model TEXT NOT NULL,
            model_version TEXT NOT NULL
        )""")
        cursor = connection.execute(
            """INSERT INTO predictions
            (created_at, input_json, prediction, probability, threshold, model, model_version)
            VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (datetime.now(timezone.utc).isoformat(), json.dumps(patient, allow_nan=False),
             result["prediction"], result["probability"], result["threshold"], result["model"], result["model_version"]),
        )
        return cursor.lastrowid
