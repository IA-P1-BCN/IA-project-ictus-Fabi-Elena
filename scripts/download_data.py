"""Descarga el Stroke Prediction Dataset y lo deja en data/stroke.csv."""

from __future__ import annotations

import shutil
from pathlib import Path

import kagglehub

DATASET = "fedesoriano/stroke-prediction-dataset"
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    print(f"Descargando '{DATASET}' con kagglehub...")
    downloaded = Path(kagglehub.dataset_download(DATASET))

    csvs = sorted(downloaded.rglob("*.csv"))
    if not csvs:
        raise SystemExit(f"No se encontraron CSV en {downloaded}")

    source = next((path for path in csvs if "stroke" in path.name.lower()), csvs[0])
    destination = DATA / "stroke.csv"
    shutil.copy2(source, destination)
    print(f"Guardado {destination} ({destination.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
