#!/usr/bin/env python3
"""Entrada del proyecto para comprobar, consultar, reproducir y ejecutar pruebas.

Puede ejecutarse desde cualquier carpeta. ``comprobar`` y ``demo`` no descargan
datos ni regeneran artefactos. ``reproducir`` sí regenera las salidas declaradas.
"""
from __future__ import annotations

import sys

# Las consultas también deben funcionar sobre una copia de solo lectura.
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shlex
import struct
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE_DEPENDENCIES = ("pandas", "numpy", "matplotlib", "scipy", "scikit-learn")
RAW_NAMES = ("movies_metadata.csv", "ratings_small.csv", "links_small.csv")
REQUIRED_ETL_OUTPUTS = {
    "data/processed/movies_clean.csv", "data/processed/ratings_clean.csv",
    "data/processed/links_clean.csv", "data/processed/schema.json",
    "data/processed/data_dictionary.csv", "reports/etl/etl_audit.json",
    "reports/etl/etl_report.md",
}
TEST_DRIVER = """import sys, unittest
from pathlib import Path
root = Path(sys.argv[1])
strict = sys.argv[2] == '1'
sys.path.insert(0, str(root))
suite = unittest.defaultTestLoader.discover(str(root / 'tests'))
result = unittest.TextTestRunner(verbosity=2).run(suite)
passed = result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped)
print(f'Resultado: {result.testsRun} pruebas; {passed} aprobadas; '
      f'{len(result.failures)} fallos; {len(result.errors)} errores; {len(result.skipped)} omitidas.')
if strict and result.skipped:
    print('ERROR: el modo completo exige que no haya pruebas omitidas.', file=sys.stderr)
sys.exit(0 if result.wasSuccessful() and not (strict and result.skipped) else 1)
"""


class ProjectError(Exception):
    def __init__(self, message: str, exit_code: int = 1):
        super().__init__(message)
        self.exit_code = exit_code if exit_code > 0 else 1


def read_json(path: Path):
    def reject_constant(value: str):
        raise ValueError(f"Constante no finita en JSON: {value}")
    value = json.loads(path.read_text(encoding="utf-8-sig"), parse_constant=reject_constant)
    if not isinstance(value, dict):
        raise ProjectError(f"Se esperaba un objeto JSON en {path.name}")
    return value


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def resolve_root(value: Path) -> Path:
    root = value.expanduser().resolve()
    required = ["requirements.txt", "data/sources.lock.json", "backend/etl_eda.py",
                "backend/eda.py", "backend/probabilistic_model.py"]
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise ProjectError("La ruta no contiene el proyecto completo. Faltan: " + ", ".join(missing))
    return root


def command_hint(arguments: list[str | Path]) -> str:
    values = [str(value) for value in arguments]
    if os.name == "nt":
        # Texto orientativo para PowerShell; nunca se ejecuta mediante shell=True.
        return "& " + " ".join('"' + value.replace('"', '`"') + '"' for value in values)
    return shlex.join(values)


def check_environment(root: Path) -> dict:
    if sys.version_info[:2] != (3, 12) or struct.calcsize("P") * 8 != 64:
        raise ProjectError("Utiliza Python 3.12 de 64 bits para este proyecto. "
                           f"Intérprete actual: {platform.python_version()} ({struct.calcsize('P') * 8} bits).")
    expected = {}
    for line in (root / "requirements.txt").read_text(encoding="utf-8-sig").splitlines():
        match = re.fullmatch(r"\s*([A-Za-z0-9_.-]+)==([^\s;#]+)\s*(?:#.*)?", line)
        if match and match[1].lower() in CORE_DEPENDENCIES:
            if match[1].lower() in expected:
                raise ProjectError(f"Dependencia repetida en requirements.txt: {match[1]}")
            expected[match[1].lower()] = match[2]
    if set(expected) != set(CORE_DEPENDENCIES):
        raise ProjectError("requirements.txt debe fijar las cinco dependencias del módulo de datos y modelos.")
    found, errors = {}, []
    for name in CORE_DEPENDENCIES:
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            errors.append(f"{name}: no instalado")
            continue
        found[name] = version
        if version != expected[name]:
            errors.append(f"{name}: instalado {version}; requerido {expected[name]}")
    if errors:
        install = command_hint([sys.executable, "-m", "pip", "install", "--only-binary=:all:",
                                "-r", root / "requirements.txt"])
        raise ProjectError("El entorno no coincide con requirements.txt:\n- " + "\n- ".join(errors)
                           + "\nInstala las dependencias con:\n" + install)
    return {"python": platform.python_version(), "architecture_bits": 64, "dependencies": found}


def checked_file(root: Path, relative: str, prefixes: tuple[str, ...]) -> Path:
    if not isinstance(relative, str) or "\\" in relative or not relative.startswith(prefixes):
        raise ProjectError(f"Ruta no admitida en el manifiesto: {relative!r}")
    part = Path(relative)
    if part.is_absolute() or ".." in part.parts:
        raise ProjectError(f"Ruta no admitida en el manifiesto: {relative}")
    path = root / part
    if not path.resolve().is_relative_to(root) or not path.is_file():
        raise ProjectError(f"Falta un archivo del proyecto o apunta fuera de su raíz: {relative}")
    return path


def verify_etl(root: Path) -> dict:
    manifest = read_json(root / "reports/etl/etl_manifest.json")
    outputs = manifest.get("outputs")
    if manifest.get("contract_version") != "2.0.0" or not isinstance(outputs, dict):
        raise ProjectError("Se requiere un manifiesto ETL del contrato 2.0.0.")
    if not REQUIRED_ETL_OUTPUTS <= set(outputs):
        raise ProjectError("El manifiesto ETL no declara todas las salidas necesarias.")
    for relative, spec in outputs.items():
        path = checked_file(root, relative, ("data/processed/", "reports/etl/"))
        if (not isinstance(spec, dict) or not isinstance(spec.get("sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", spec["sha256"])
                or type(spec.get("bytes")) is not int):
            raise ProjectError(f"Huella ETL inválida: {relative}")
        if path.stat().st_size != spec["bytes"] or digest(path) != spec["sha256"]:
            raise ProjectError(f"Archivo distinto del manifiesto ETL: {relative}. "
                               "Revisa los cambios antes de regenerar resultados.")
    return manifest


def run_child(root: Path, arguments: list[str | Path], label: str, *, capture: bool = True) -> str:
    command = [sys.executable, "-B", *[str(item) for item in arguments]]
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(command, cwd=root, env=environment, capture_output=capture,
                            text=True, encoding="utf-8", errors="replace", check=False)
    if result.returncode:
        detail = "\n".join(text.strip() for text in (result.stdout, result.stderr) if text and text.strip())
        raise ProjectError(f"Falló {label} (código {result.returncode})." + ("\n" + detail if detail else ""),
                           exit_code=result.returncode)
    return result.stdout or ""


def processed_counts(root: Path) -> dict:
    csv.field_size_limit(10 * 1024 * 1024)
    counts = {}
    for name, key in [("movies_clean.csv", "movies"), ("ratings_clean.csv", "ratings"),
                      ("links_clean.csv", "links")]:
        with (root / "data/processed" / name).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if key == "ratings":
                users, count = set(), 0
                for row in reader:
                    count += 1
                    users.add(row["user_id"])
                counts[key] = count
                counts["users"] = len(users)
            else:
                counts[key] = sum(1 for _ in reader)
    return counts


def check_project(root: Path, environment: dict) -> dict:
    etl = verify_etl(root)
    run_child(root, [root / "backend/eda.py", "--root", root, "--verify"], "la verificación del EDA")
    run_child(root, [root / "backend/probabilistic_model.py", "--root", root, "--verify"],
              "la verificación del modelo")
    eda = read_json(root / "reports/eda/eda_manifest.json")
    model = read_json(root / "models/probabilistic/manifest.json")
    return {"status": "ok", "environment": environment, "data": processed_counts(root),
            "verified_outputs": {"etl": len(etl["outputs"]), "eda": len(eda["outputs"]),
                                 "probabilistic": len(model["outputs"])},
            "model_id": model["model_id"], "raw_data_required": False,
            "network_required": False, "outputs_regenerated": False}


def demo(root: Path, input_path: Path | None) -> dict:
    source = input_path.expanduser().resolve() if input_path else root / "examples/probabilistic_request.json"
    if not source.is_file():
        raise ProjectError(f"No existe el archivo JSON de entrada: {source}")
    result = run_child(root, [root / "backend/probabilistic_model.py", "--root", root,
                              "--predict-file", source], "la consulta del modelo")
    return json.loads(result)


def require_raw(root: Path) -> None:
    lock = read_json(root / "data/sources.lock.json")
    specs = lock.get("files", [])
    if (lock.get("dataset") != "rounakbanik/the-movies-dataset" or lock.get("dataset_version") != 7
            or not isinstance(specs, list) or len(specs) != 3
            or not all(isinstance(item, dict) for item in specs)
            or {item.get("name") for item in specs} != set(RAW_NAMES)):
        raise ProjectError("El archivo de fuentes no corresponde al conjunto histórico esperado.")
    errors = []
    for spec in specs:
        path = root / "data/raw" / spec["name"]
        if not path.is_file():
            errors.append(f"falta {spec['name']}")
        elif path.stat().st_size != spec.get("size_bytes") or digest(path) != spec.get("sha256"):
            errors.append(f"{spec['name']} no coincide con la huella fijada")
    if errors:
        acquisition = command_hint([sys.executable, root / "scripts/adquirir_datos.py"])
        raise ProjectError("Se requieren los CSV originales verificados: " + "; ".join(errors)
                           + ".\nRecupera las fuentes con:\n" + acquisition
                           + "\nSi ya existe una copia distinta, consérvala y revisa el origen antes de sustituirla.")


def reproduce(root: Path, *, offline: bool) -> None:
    if offline:
        require_raw(root)
    print("Se regenerarán los comprobantes de fuentes, los datos procesados, los informes y el modelo.", flush=True)
    print("Las fuentes existentes deben coincidir con sus huellas; no se fuerza su reemplazo.", flush=True)
    acquisition = [root / "scripts/adquirir_datos.py"]
    if offline:
        acquisition.append("--verify-only")
    steps = [
        ("fuentes", acquisition),
        ("auditoría de fuentes", [root / "scripts/validar_datos.py", "--root", root]),
        ("limpieza e integración", [root / "backend/etl_eda.py", "--root", root]),
        ("análisis exploratorio", [root / "backend/eda.py", "--root", root]),
        ("modelo probabilístico", [root / "backend/probabilistic_model.py", "--root", root, "--train"]),
    ]
    for number, (label, arguments) in enumerate(steps, start=1):
        print(f"[{number}/{len(steps)}] {label}", flush=True)
        run_child(root, arguments, label, capture=False)
    print("Reproducción terminada. Comprueba los cambios generados antes de registrarlos en Git.", flush=True)


def run_tests(root: Path, *, complete: bool) -> None:
    if complete:
        require_raw(root)
    else:
        print("Suite estándar: una comprobación de la fuente histórica puede omitirse si faltan los originales.", flush=True)
        print("Para exigir todas las pruebas, recupera las fuentes y utiliza pruebas --completas.", flush=True)
    run_child(root, ["-c", TEST_DRIVER, root, "1" if complete else "0"],
              "la suite de pruebas", capture=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT, help="Raíz del proyecto (se deduce desde este archivo)")
    commands = parser.add_subparsers(dest="command", required=True)
    descriptions = {
        "comprobar": "Verificar entorno y resultados incluidos, sin descargas ni regeneración",
        "demo": "Consultar el modelo probabilístico incluido",
        "reproducir": "Regenerar fuentes verificadas, ETL, EDA y modelo; puede descargar CSV faltantes",
        "pruebas": "Ejecutar la suite e informar omisiones; --completas exige también las fuentes originales",
    }
    for name, description in descriptions.items():
        command = commands.add_parser(name, help=description, description=description)
        command.add_argument("--root", type=Path, default=argparse.SUPPRESS,
                             help="Raíz del proyecto; también se admite antes del subcomando")
        if name in {"comprobar", "demo"}:
            command.add_argument("--json", action="store_true", help="Imprimir un objeto JSON en lugar del resumen")
        if name == "demo":
            command.add_argument("--entrada", type=Path, metavar="JSON",
                                 help="Solicitud JSON; por defecto examples/probabilistic_request.json")
        if name == "reproducir":
            command.add_argument("--sin-descarga", action="store_true",
                                 help="Exigir originales locales verificados y no acceder a Internet")
        if name == "pruebas":
            command.add_argument("--completas", action="store_true",
                                 help="Exigir los tres CSV originales verificados y fallar ante cualquier omisión")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        root = resolve_root(args.root)
        environment = check_environment(root)
        if args.command == "comprobar":
            result = check_project(root, environment)
            if args.json:
                print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
            else:
                print(f"Entorno: Python {environment['python']} de 64 bits; dependencias correctas.")
                print(f"Datos: {result['data']['movies']:,} películas, {result['data']['ratings']:,} "
                      f"valoraciones y {result['data']['users']:,} usuarios.")
                counts = result["verified_outputs"]
                print(f"Salidas verificadas: ETL {counts['etl']}, EDA {counts['eda']}, modelo {counts['probabilistic']}.")
                print(f"Modelo: {result['model_id']}")
                print("Componentes de datos y probabilidad listos. No se descargaron datos ni se regeneraron resultados.")
        elif args.command == "demo":
            result = demo(root, args.entrada)
            if args.json:
                print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
            else:
                print("Perfil consultado: " + json.dumps(result["normalized_input"], ensure_ascii=False, allow_nan=False))
                print(f"Probabilidad de nota TMDB >= {result['target_rating_threshold']:g}: "
                      f"{result['probability_percent']:.2f} %")
                print(f"Modelo: {result['model_id']}; mínimo {result['cohort']['minimum_votes']} votos; "
                      f"corte histórico {result['cohort']['snapshot_date']}.")
                print(result["interpretation"])
                for warning in result["warnings"]:
                    print("Aviso: " + warning)
        elif args.command == "reproducir":
            reproduce(root, offline=args.sin_descarga)
        else:
            run_tests(root, complete=args.completas)
        return 0
    except ProjectError as exc:
        print("ERROR: " + str(exc), file=sys.stderr)
        return exc.exit_code
    except (OSError, ValueError, TypeError, KeyError, csv.Error) as exc:
        print("ERROR: " + str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
