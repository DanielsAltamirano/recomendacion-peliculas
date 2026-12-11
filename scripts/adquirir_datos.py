#!/usr/bin/env python3
"""Descarga o verifica los CSV originales de The Movies Dataset, version 7.

Python 3.10+; solo biblioteca estandar. Ejemplos (desde cualquier carpeta):
    python scripts/adquirir_datos.py
    python scripts/adquirir_datos.py --verify-only
    python scripts/adquirir_datos.py --force

El archivo sources.lock.json fija los hashes del paquete entregado. --force
permite reemplazar un archivo local distinto, pero nunca acepta un hash remoto
distinto del fijado. Los CSV no se limpian ni se reescriben.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / "data" / "sources.lock.json"
MANIFEST_PATH = ROOT / "data" / "provenance" / "manifest.json"
MAX_DOWNLOAD_BYTES = 100 * 1024 * 1024
MAX_EXTRACTED_BYTES = 100 * 1024 * 1024
BLOCK_SIZE = 1024 * 1024


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(BLOCK_SIZE), b""):
            value.update(chunk)
    return value.hexdigest()


def write_json_atomic(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temp_path = Path(stream.name)
            json.dump(document, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temp_path, path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def inspect_csv(path: Path, expected_columns: list[str]) -> dict:
    csv.field_size_limit(MAX_EXTRACTED_BYTES)
    count = 0
    bad_width_count = 0
    bad_width_examples: list[int] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, None)
        if header != expected_columns:
            raise ValueError(f"El encabezado de {path.name} no coincide con la fuente fijada.")
        for row in reader:
            count += 1
            if len(row) != len(header):
                bad_width_count += 1
                if len(bad_width_examples) < 10:
                    # Numero de registro CSV (cabecera=1), no numero de linea fisica.
                    bad_width_examples.append(count + 1)
    if count == 0:
        raise ValueError(f"{path.name} no contiene registros.")
    return {"rows": count, "columns": len(expected_columns), "column_names": expected_columns,
            "row_width_mismatches": bad_width_count,
            "row_width_mismatch_examples_csv_record": bad_width_examples}


def copy_limited(source, target, limit: int) -> int:
    count = 0
    for chunk in iter(lambda: source.read(BLOCK_SIZE), b""):
        count += len(chunk)
        if count > limit:
            raise ValueError("La fuente excede el limite de tamano autorizado para este CSV.")
        target.write(chunk)
    return count


def fetch_csv(spec: dict, destination: Path, timeout: int) -> tuple[dict, dict]:
    """Descarga en temporales, verifica y reemplaza solo el CSV previsto."""
    url = spec["download_url"]
    if not url.startswith("https://www.kaggle.com/api/v1/datasets/download/"):
        raise ValueError("La URL de origen no corresponde a la API HTTPS fijada de Kaggle.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    raw_temp = None
    try:
        with tempfile.TemporaryDirectory(prefix="pelis-acquisition-") as temporary:
            archive_path = Path(temporary) / "response.bin"
            request = urllib.request.Request(url, headers={
                "User-Agent": "Pelis-CienciaDatos/1.0 (academic data acquisition)"})
            # No se registran redirecciones o URLs firmadas de almacenamiento.
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if response.status != 200:
                    raise ValueError(f"Respuesta HTTP inesperada: {response.status}.")
                content_type = response.headers.get("Content-Type", "")
                if "text/html" in content_type.lower() or "application/json" in content_type.lower():
                    raise ValueError("Kaggle devolvio una pagina o mensaje en vez del CSV/ZIP esperado.")
                content_length = response.headers.get("Content-Length")
                if content_length and int(content_length) > MAX_DOWNLOAD_BYTES:
                    raise ValueError("El archivo remoto supera el limite de descarga de 100 MiB.")
                with archive_path.open("wb") as target:
                    download_bytes = copy_limited(response, target, MAX_DOWNLOAD_BYTES)
                if content_length and download_bytes != int(content_length):
                    raise ValueError("La descarga no coincide con Content-Length; no se usara.")
            with tempfile.NamedTemporaryFile("wb", dir=destination.parent,
                                             prefix=f".{destination.name}.", suffix=".tmp",
                                             delete=False) as target:
                raw_temp = Path(target.name)
                if zipfile.is_zipfile(archive_path):
                    with zipfile.ZipFile(archive_path) as archive:
                        members = [m for m in archive.infolist() if not m.is_dir()]
                        if len(members) != 1 or members[0].filename != spec["name"]:
                            raise ValueError("El ZIP no contiene exclusivamente el CSV esperado.")
                        member = members[0]
                        if member.file_size > MAX_EXTRACTED_BYTES or member.flag_bits & 1:
                            raise ValueError("Miembro ZIP demasiado grande o cifrado.")
                        with archive.open(member) as source:
                            copy_limited(source, target, MAX_EXTRACTED_BYTES)
                        # archive.open comprueba CRC al terminar de leer.
                else:
                    with archive_path.open("rb") as source:
                        copy_limited(source, target, MAX_EXTRACTED_BYTES)
            summary = inspect_csv(raw_temp, spec["expected_columns"])
            found_hash = digest(raw_temp)
            expected_hash = spec.get("sha256")
            if expected_hash and found_hash != expected_hash:
                raise ValueError(f"SHA-256 remoto diferente al fijado para {spec['name']}; descarga rechazada.")
            if spec.get("size_bytes") is not None and raw_temp.stat().st_size != spec["size_bytes"]:
                raise ValueError(f"Tamano remoto diferente al fijado para {spec['name']}.")
            if spec.get("rows") is not None and summary["rows"] != spec["rows"]:
                raise ValueError(f"Numero de registros diferente al fijado para {spec['name']}.")
            acquired_at = utc_now()
            os.replace(raw_temp, destination)
            raw_temp = None
            transfer = {"acquired_at_utc": acquired_at, "download_bytes": download_bytes,
                        "response_content_type": content_type}
            return summary, transfer
    finally:
        if raw_temp is not None:
            raw_temp.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify-only", action="store_true", help="Verificar los archivos existentes sin acceder a Internet.")
    parser.add_argument("--force", action="store_true", help="Reemplazar un CSV local distinto mediante descarga verificada.")
    parser.add_argument("--timeout", type=int, default=45, help="Timeout de red en segundos (predeterminado: 45).")
    parser.add_argument("--initialize-lock", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout debe ser positivo.")
    if args.verify_only and (args.force or args.initialize_lock):
        parser.error("--verify-only no se combina con --force o --initialize-lock.")
    try:
        lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
        if lock["dataset"] != "rounakbanik/the-movies-dataset" or lock["dataset_version"] != 7:
            raise ValueError("El lock no corresponde al dataset y version previstos.")
        specs = lock["files"]
        if [x["name"] for x in specs] != ["movies_metadata.csv", "ratings_small.csv", "links_small.csv"]:
            raise ValueError("Lista de fuentes inesperada.")
        unpinned = [x for x in specs if not x.get("sha256")]
        if unpinned and not args.initialize_lock:
            raise ValueError("Faltan hashes en sources.lock.json; utiliza la copia verificada del paquete.")
        if args.initialize_lock and not unpinned:
            raise ValueError("El lock ya esta fijado; no se permite recalcular sus hashes.")
        prior = {}
        if MANIFEST_PATH.exists():
            prior = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        prior_files = {x["name"]: x for x in prior.get("files", [])}
        records = []
        for spec in specs:
            path = ROOT / "data" / "raw" / spec["name"]
            current_hash = digest(path) if path.is_file() else None
            cached = current_hash is not None and current_hash == spec.get("sha256")
            if path.exists() and not cached and not args.force:
                raise ValueError(f"{spec['name']} existe con contenido no verificado. Conserva una copia y usa --force para reemplazarlo.")
            if args.verify_only and not cached:
                raise ValueError(f"Falta el archivo verificado {spec['name']}.")
            transfer = {}
            if cached:
                summary = inspect_csv(path, spec["expected_columns"])
                print(f"OK cache: {spec['name']}", flush=True)
            else:
                print(f"Descargando {spec['name']} (Kaggle, version 7)...", flush=True)
                summary, transfer = fetch_csv(spec, path, args.timeout)
            found_hash = digest(path)
            if spec.get("size_bytes") is not None and path.stat().st_size != spec["size_bytes"]:
                raise ValueError(f"Tamano local inesperado en {spec['name']}.")
            if spec.get("rows") is not None and summary["rows"] != spec["rows"]:
                raise ValueError(f"Conteo local inesperado en {spec['name']}.")
            if args.initialize_lock and not spec.get("sha256"):
                spec.update({"sha256": found_hash, "size_bytes": path.stat().st_size, "rows": summary["rows"]})
                # Guardar progreso de bootstrap; una segunda ejecucion verificara este archivo.
                write_json_atomic(LOCK_PATH, lock)
            previous = prior_files.get(spec["name"], {})
            if previous.get("sha256") != found_hash:
                previous = {}
            acquisition = {key: previous[key] for key in
                           ("acquired_at_utc", "download_bytes", "response_content_type") if key in previous}
            acquisition.update(transfer)
            record = {"name": spec["name"], "path": path.relative_to(ROOT).as_posix(),
                      "source_url": spec["download_url"], "sha256": found_hash,
                      "size_bytes": path.stat().st_size, **summary,
                      "acquired_at_utc": acquisition.get("acquired_at_utc"), **acquisition,
                      "verified_at_utc": utc_now(), "acquisition_status": "cached_verified" if cached else "downloaded_verified"}
            records.append(record)
            print(f"  {summary['rows']:,} registros; {path.stat().st_size:,} bytes; SHA-256 {found_hash}", flush=True)
            if summary["row_width_mismatches"]:
                print(f"  AVISO: {summary['row_width_mismatches']} registros tienen un numero de campos irregular; "
                      "se conservan intactos para la auditoria y el análisis ETL.", flush=True)
            # Conservar los comprobantes de los archivos obtenidos si una descarga posterior falla.
            pending = [x for name, x in prior_files.items() if name not in {r["name"] for r in records}]
            manifest = {"schema_version": 1, "dataset": lock["dataset"], "dataset_version": lock["dataset_version"],
                        "source_page": lock["source_page"], "generated_at_utc": utc_now(),
                        "scope": "Raw acquisition and integrity checks only; no data cleaning or model training.",
                        "files": records + pending}
            write_json_atomic(MANIFEST_PATH, manifest)
        print("Adquisicion/verificacion completada. Los CSV originales permanecen sin transformar.")
        return 0
    except (OSError, ValueError, KeyError, TypeError, csv.Error, zipfile.BadZipFile,
            urllib.error.URLError, json.JSONDecodeError) as exc:
        # Mensajes de red limitados para no revelar URLs temporales firmadas.
        if isinstance(exc, urllib.error.HTTPError):
            message = f"Kaggle respondio HTTP {exc.code}. Revisa la fuente publica o vuelve a intentarlo mas tarde."
        elif isinstance(exc, urllib.error.URLError):
            message = "No fue posible acceder a la fuente. Revisa tu conexion y conserva los archivos ya descargados."
        else:
            message = str(exc)
        print(f"ERROR: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
