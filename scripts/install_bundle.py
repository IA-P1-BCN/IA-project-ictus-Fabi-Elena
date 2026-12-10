"""Instala el paquete verificado para Render sin entrenar ni descargar pacientes."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import urlparse
from urllib.request import urlopen
import zipfile

MAX_BYTES = 50 * 1024 * 1024


def install_bundle(payload: bytes, expected_hash: str, destination: Path):
    if not re.fullmatch(r"[0-9a-f]{64}", expected_hash or ""):
        raise ValueError("MODEL_BUNDLE_SHA256 debe ser un SHA-256 hexadecimal válido.")
    if len(payload) > MAX_BYTES or hashlib.sha256(payload).hexdigest() != expected_hash:
        raise ValueError("Tamaño o SHA-256 del paquete incorrecto.")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        if sum(item.file_size for item in archive.infolist()) > MAX_BYTES:
            raise ValueError("El paquete descomprimido excede 50 MiB.")
        config = json.loads(archive.read("config.json"))
        if config["schema_version"] != 1 or config["kind"] not in {"sklearn", "keras"}:
            raise ValueError("Formato del paquete no soportado.")
        filename = "model.keras" if config["kind"] == "keras" else "model.joblib"
        expected_names = {"config.json", "preprocessor.joblib", filename}
        if len(archive.namelist()) != 3 or set(archive.namelist()) != expected_names:
            raise ValueError("El ZIP debe contener exactamente los tres ficheros de inferencia.")
        contents = {name: archive.read(name) for name in expected_names}
    for name, key in [(filename, "model_sha256"), ("preprocessor.joblib", "preprocessor_sha256")]:
        if hashlib.sha256(contents[name]).hexdigest() != config[key]:
            raise ValueError(f"Integridad incorrecta: {name}.")
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staging = Path(temp)
        for name in [filename, "preprocessor.joblib", "config.json"]:
            (staging / name).write_bytes(contents[name])
            (staging / name).replace(destination / name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--sha256", default=os.getenv("MODEL_BUNDLE_SHA256", ""))
    parser.add_argument("--output", type=Path, default=Path(os.getenv("MODEL_DIR", "modelos/selected")))
    args = parser.parse_args(argv)
    if args.archive:
        payload = args.archive.read_bytes()
    else:
        url = os.getenv("MODEL_BUNDLE_URL", "")
        if urlparse(url).scheme != "https":
            parser.error("Configura MODEL_BUNDLE_URL con la URL HTTPS del paquete propio.")
        with urlopen(url, timeout=60) as response:
            payload = response.read(MAX_BYTES + 1)
    install_bundle(payload, args.sha256, args.output)
    print(f"Paquete verificado e instalado en {args.output}")


if __name__ == "__main__":
    main()
