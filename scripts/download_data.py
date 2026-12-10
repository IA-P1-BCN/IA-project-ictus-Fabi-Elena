"""Descarga el Stroke Prediction Dataset y lo deja en data/stroke.csv."""

from __future__ import annotations

import argparse
import os
import shutil
import zipfile
from pathlib import Path

import pandas as pd

DATASET = "fedesoriano/stroke-prediction-dataset"
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def validate_data(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    expected = {"id", "gender", "age", "hypertension", "heart_disease", "ever_married",
                "work_type", "Residence_type", "avg_glucose_level", "bmi", "smoking_status", "stroke"}
    if frame.shape != (5110, 12) or set(frame.columns) != expected:
        raise ValueError(f"Dataset inesperado: {frame.shape}; se requieren 5.110 filas y las 12 columnas originales.")
    if frame["id"].duplicated().any() or not frame["stroke"].isin([0, 1]).all():
        raise ValueError("El dataset contiene IDs duplicados o un target inválido.")
    return frame


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="ZIP original descargado de Kaggle (uso sin red).")
    args = parser.parse_args(argv)
    DATA.mkdir(parents=True, exist_ok=True)
    destination = DATA / "stroke.csv"
    temporary = DATA / "stroke.csv.tmp"
    try:
        if args.archive:
            with zipfile.ZipFile(args.archive) as archive:
                members = [name for name in archive.namelist() if Path(name).name == "healthcare-dataset-stroke-data.csv"]
                if len(members) != 1:
                    raise ValueError("El ZIP debe contener el CSV original de Stroke.")
                temporary.write_bytes(archive.read(members[0]))
        else:
            os.environ.setdefault("KAGGLEHUB_CACHE", str(DATA / ".kagglehub"))
            import kagglehub

            print(f"Descargando '{DATASET}' con kagglehub...")
            downloaded = Path(kagglehub.dataset_download(DATASET))
            csvs = list(downloaded.rglob("healthcare-dataset-stroke-data.csv"))
            if len(csvs) != 1:
                raise ValueError("No se encontró un único CSV original de Stroke.")
            shutil.copy2(csvs[0], temporary)
        frame = validate_data(temporary)
        temporary.replace(destination)
        print(f"Guardado {destination}: {len(frame):,} filas, {len(frame.columns)} columnas; {int(frame.stroke.sum())} positivos.")
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
