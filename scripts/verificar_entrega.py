#!/usr/bin/env python3
"""Comprueba que el módulo de datos se pueda compartir mediante Git.

Solo lee archivos y objetos Git. No prepara archivos, no crea commits y no hace
push. El inventario incluye únicamente las rutas del subsistema de datos.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
INVENTORY_PATH = "config/team_delivery.json"


class DeliveryError(ValueError):
    """La entrega no cumple un requisito verificable."""


def safe_path(value: str) -> str:
    if not isinstance(value, str) or not value or value in {".", ".."} or "\\" in value or ":" in value:
        raise DeliveryError("Ruta no portable en el inventario o manifiesto")
    path = PurePosixPath(value)
    if path.is_absolute() or any(p in {".", "..", ".git"} for p in path.parts) or path.as_posix() != value:
        raise DeliveryError("Ruta relativa inválida en el inventario o manifiesto")
    if any(ord(char) < 32 for char in value):
        raise DeliveryError("La ruta contiene caracteres de control")
    return value


def git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["GIT_OPTIONAL_LOCKS"] = "0"
    result = subprocess.run(["git", "-C", str(root), *args], env=env, capture_output=True)
    if check and result.returncode:
        # No reproducir mensajes de un remoto ni contenido de configuración local.
        raise DeliveryError(f"Git no pudo ejecutar la comprobación {args[0]}")
    return result


def git_paths(root: Path, *args: str) -> set[str]:
    return {x.decode("utf-8", "surrogateescape") for x in git(root, *args).stdout.split(b"\0") if x}


class Snapshot:
    """Vista de archivos locales, del índice o del commit HEAD."""

    def __init__(self, root: Path, mode: str):
        self.root = root.expanduser().resolve()
        self.mode = mode
        top = git(self.root, "rev-parse", "--show-toplevel").stdout.decode().strip()
        if Path(top).resolve() != self.root:
            raise DeliveryError("--root debe apuntar a la raíz exacta del repositorio Git")
        self.entries: dict[str, tuple[str, str]] = {}
        self.unmerged: set[str] = set()
        self.hashes: dict[str, tuple[str, int]] = {}
        if mode == "committed":
            records = git(self.root, "ls-tree", "-rz", "--full-tree", "HEAD").stdout
            for record in records.split(b"\0"):
                if record:
                    metadata, name = record.split(b"\t", 1)
                    permissions, kind, oid = metadata.decode().split()
                    self.entries[name.decode("utf-8", "surrogateescape")] = (permissions, oid)
        else:
            records = git(self.root, "ls-files", "--stage", "-z").stdout
            for record in records.split(b"\0"):
                if record:
                    metadata, name = record.split(b"\t", 1)
                    permissions, oid, stage = metadata.decode().split()
                    name = name.decode("utf-8", "surrogateescape")
                    if stage != "0":
                        self.unmerged.add(name)
                    else:
                        self.entries[name] = (permissions, oid)

    def bytes(self, rel: str) -> bytes:
        rel = safe_path(rel)
        if self.mode == "working":
            path = self.root / rel
            if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(self.root):
                raise DeliveryError(f"Falta un archivo regular local: {rel}")
            return path.read_bytes()
        entry = self.entries.get(rel)
        if entry is None or entry[0] not in {"100644", "100755"}:
            raise DeliveryError(f"Falta un archivo regular en {self.mode}: {rel}")
        return git(self.root, "cat-file", "blob", entry[1]).stdout

    def document(self, rel: str):
        try:
            return json.loads(self.bytes(rel).decode("utf-8-sig"))
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise DeliveryError(f"JSON inválido: {rel}") from exc

    def fingerprint(self, rel: str) -> tuple[str, int]:
        if rel not in self.hashes:
            data = self.bytes(rel)
            self.hashes[rel] = (hashlib.sha256(data).hexdigest(), len(data))
        return self.hashes[rel]


def inventory(snapshot: Snapshot) -> tuple[list[str], dict[str, dict]]:
    """Amplía la lista explícita con entradas y salidas de los manifiestos."""
    document = snapshot.document(INVENTORY_PATH)
    if not isinstance(document, dict) or document.get("schema_version") != 1:
        raise DeliveryError("Inventario de entrega incompatible")
    required = document.get("required_paths")
    manifests = document.get("manifests")
    if not isinstance(required, list) or not required or not isinstance(manifests, list):
        raise DeliveryError("El inventario debe declarar required_paths y manifests")
    paths = {safe_path(path) for path in required}
    if len(paths) != len(required):
        raise DeliveryError("Rutas duplicadas en el inventario")
    paths.add(INVENTORY_PATH)
    fingerprints: dict[str, dict] = {}

    def add(rel: str, specification):
        rel = safe_path(rel)
        spec = {"sha256": specification} if isinstance(specification, str) else specification
        if not isinstance(spec, dict) or not re.fullmatch(r"[0-9a-f]{64}", str(spec.get("sha256", ""))):
            raise DeliveryError(f"Huella inválida declarada para {rel}")
        if "bytes" in spec and (type(spec["bytes"]) is not int or spec["bytes"] < 0):
            raise DeliveryError(f"Tamaño inválido declarado para {rel}")
        normalized = {k: spec[k] for k in ("sha256", "bytes") if k in spec}
        if rel in fingerprints:
            for key in set(fingerprints[rel]) & set(normalized):
                if fingerprints[rel][key] != normalized[key]:
                    raise DeliveryError(f"Los manifiestos no coinciden sobre {rel}")
            fingerprints[rel].update(normalized)
        else:
            fingerprints[rel] = normalized
        paths.add(rel)

    kinds = set()
    for declaration in manifests:
        if not isinstance(declaration, dict):
            raise DeliveryError("Declaración de manifiesto inválida")
        rel, kind = safe_path(declaration.get("path")), declaration.get("kind")
        if kind not in {"etl", "eda", "probabilistic"} or kind in kinds:
            raise DeliveryError("Tipos de manifiesto inválidos o duplicados")
        kinds.add(kind)
        paths.add(rel)
        manifest = snapshot.document(rel)
        if not isinstance(manifest, dict) or not isinstance(manifest.get("outputs"), dict):
            raise DeliveryError(f"Faltan salidas en {rel}")
        for output, spec in manifest["outputs"].items():
            add(f"reports/eda/{output}" if kind == "eda" else output, spec)
        if kind != "etl":
            if not isinstance(manifest.get("inputs"), dict):
                raise DeliveryError(f"Entradas inválidas en {rel}")
            for source, spec in manifest["inputs"].items():
                add(source, spec)
            for section in ("configuration", "implementation"):
                values = manifest.get(section, {})
                if not isinstance(values, dict):
                    raise DeliveryError(f"Sección {section} inválida en {rel}")
                for source, spec in values.items():
                    add(source, spec)
    if kinds != {"etl", "eda", "probabilistic"}:
        raise DeliveryError("Se requieren los manifiestos ETL, EDA y probabilístico")
    return sorted(paths), fingerprints


def forbidden_reason(rel: str) -> str | None:
    path = PurePosixPath(rel)
    parts = [part.casefold() for part in path.parts]
    name = parts[-1]
    if any(p in {".venv", "venv", "__pycache__", ".pytest_cache", ".ipynb_checkpoints"} for p in parts):
        return "entorno o caché local versionado"
    if name.endswith((".pyc", ".pyo")):
        return "bytecode de Python versionado"
    if (name == ".env" or name.startswith(".env.")) and name != ".env.example":
        return "archivo local de variables de entorno versionado"
    if parts[:2] == ["data", "raw"] and path.suffix.casefold() in {".csv", ".zip", ".rar", ".parquet", ".gz", ".bz2"}:
        return "fuente original que debe recuperarse mediante el script de adquisición"
    if name == "aplicar_actualizacion.py" or any(p in {"actualizaciones", "respaldos"} or re.match(r"actualizacion_\d+(?:_|\.)", p) for p in parts):
        return "paquete o respaldo de instalación ajeno al proyecto compartido"
    return None


def check_delivery(root: Path = ROOT, *, mode: str = "working", branch: str | None = "cris") -> dict:
    if mode not in {"working", "staged", "committed"}:
        raise DeliveryError("Modo de comprobación inválido")
    snapshot = Snapshot(Path(root), mode)
    paths, expected = inventory(snapshot)
    errors, warnings = [], []
    actual_branch = git(snapshot.root, "branch", "--show-current").stdout.decode().strip()
    if branch is not None and actual_branch != branch:
        errors.append(f"La rama actual debe ser {branch}; actual: {actual_branch or 'HEAD separado'}")
    remotes = set(git(snapshot.root, "remote").stdout.decode().splitlines())
    if "origin" not in remotes:
        warnings.append("No hay un remoto llamado origin; configúralo antes de publicar la rama. No se consultaron sus URLs.")
    if snapshot.unmerged:
        errors.append("Hay conflictos sin resolver en el índice de Git")
    forbidden = [{"path": rel, "reason": reason} for rel in sorted(snapshot.entries)
                 if (reason := forbidden_reason(rel)) is not None]
    for item in forbidden:
        errors.append(f"No debe versionarse {item['path']}: {item['reason']}")
    missing, untracked, mismatched, wrong_kind = [], [], [], []
    for rel in paths:
        entry = snapshot.entries.get(rel)
        if entry is None:
            untracked.append(rel)
        elif entry[0] not in {"100644", "100755"}:
            wrong_kind.append(rel)
        try:
            actual_hash, actual_size = snapshot.fingerprint(rel)
        except (DeliveryError, OSError):
            missing.append(rel)
            continue
        if rel in expected:
            spec = expected[rel]
            if actual_hash != spec["sha256"] or ("bytes" in spec and actual_size != spec["bytes"]):
                mismatched.append(rel)
    if missing:
        errors.append(f"Faltan {len(missing)} archivos del inventario en la vista {mode}")
    if untracked:
        errors.append(f"Hay {len(untracked)} rutas requeridas fuera del {'commit HEAD' if mode == 'committed' else 'índice de Git'}")
    if wrong_kind:
        errors.append(f"Hay {len(wrong_kind)} rutas requeridas que no son archivos regulares en Git")
    if mismatched:
        errors.append(f"No coinciden las huellas de {len(mismatched)} archivos; revisa o regenera sus evidencias")
    unstaged = []
    if mode != "committed":
        unstaged = sorted(git_paths(snapshot.root, "diff", "--no-ext-diff", "--name-only", "-z", "--") & set(paths))
        if unstaged:
            errors.append(f"Hay {len(unstaged)} archivos requeridos con cambios locales que no están preparados en Git")
    return {"schema_version": 1, "mode": mode, "ready": not errors,
            "branch": actual_branch or None, "expected_branch": branch,
            "required_files": len(paths), "fingerprinted_files": len(expected),
            "missing_paths": missing, "not_versioned_paths": untracked, "nonregular_paths": wrong_kind,
            "hash_mismatch_paths": mismatched, "unstaged_paths": unstaged,
            "forbidden_versioned_paths": forbidden, "errors": errors, "warnings": warnings,
            "scope": "Solo el inventario del subsistema de datos y los artefactos que sus manifiestos requieren; no evalúa los demás módulos del equipo."}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--staged", action="store_true", help="Validar los bytes que entrarían al commit")
    modes.add_argument("--committed", action="store_true", help="Validar los bytes del commit HEAD")
    branches = parser.add_mutually_exclusive_group()
    branches.add_argument("--branch", default="cris", help="Rama esperada (predeterminada: cris)")
    branches.add_argument("--any-branch", action="store_true", help="Permitir otra rama o HEAD separado, útil en CI")
    parser.add_argument("--paths", action="store_true", help="Listar únicamente las rutas del inventario expandido")
    parser.add_argument("--json", action="store_true", help="Emitir el resultado en JSON")
    args = parser.parse_args(argv)
    if args.paths and args.json:
        parser.error("--paths y --json son formatos alternativos")
    mode = "committed" if args.committed else "staged" if args.staged else "working"
    try:
        if args.paths:
            paths, _ = inventory(Snapshot(args.root, mode))
            print("\n".join(paths))
            return 0
        result = check_delivery(args.root, mode=mode, branch=None if args.any_branch else args.branch)
    except (DeliveryError, OSError, KeyError, TypeError) as exc:
        result = {"ready": False, "mode": mode, "errors": [str(exc)], "warnings": []}
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        labels = {"working": "archivos locales e índice", "staged": "contenido preparado en Git", "committed": "commit HEAD"}
        print(f"Entrega: {labels[mode]}")
        print(f"Archivos requeridos: {result.get('required_files', 0)}; huellas verificadas: {result.get('fingerprinted_files', 0)}")
        for message in result.get("errors", []):
            print(f"ERROR: {message}")
        for field in ("missing_paths", "not_versioned_paths", "nonregular_paths", "hash_mismatch_paths", "unstaged_paths"):
            for path in result.get(field, []):
                print(f"  {field}: {path}")
        for message in result.get("warnings", []):
            print(f"AVISO: {message}")
        print("Comprobación correcta para esta vista de Git." if result["ready"] else "Entrega incompleta; revisa los puntos indicados.")
        print("Esta herramienta solo revisa; no crea commits ni publica la rama.")
    return 0 if result["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
