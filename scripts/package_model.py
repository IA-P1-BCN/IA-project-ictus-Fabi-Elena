"""Empaqueta solo los tres ficheros de inferencia; excluye datos y predicciones."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def package_model(source: Path, destination: Path) -> str:
    config = json.loads((source / "config.json").read_text())
    if config["kind"] not in {"sklearn", "keras"}:
        raise ValueError("Tipo de modelo no soportado.")
    filename = "model.keras" if config["kind"] == "keras" else "model.joblib"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ["config.json", "preprocessor.joblib", filename]:
            archive.write(source / name, arcname=name)
    return hashlib.sha256(destination.read_bytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("modelos/selected"))
    parser.add_argument("--output", type=Path, default=Path("dist/model-bundle.zip"))
    args = parser.parse_args()
    print(f"SHA256 {package_model(args.source, args.output)}  {args.output}")
