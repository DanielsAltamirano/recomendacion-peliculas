#!/usr/bin/env python3
"""ETL reproducible del catálogo y las interacciones."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd

if __package__:
    from .data_contract import (CONTRACT_VERSION, JSON_COLUMNS, MOVIE_COLUMNS, MOVIE_DTYPES,
                                MOVIE_FIELDS, contract_document, dictionary_rows)
    from .raw_movies import MOVIE_COLUMNS as RAW_MOVIE_COLUMNS, parse_movies_source
    from .ratings_etl import clean_interactions
else:
    from data_contract import (CONTRACT_VERSION, JSON_COLUMNS, MOVIE_COLUMNS, MOVIE_DTYPES,
                               MOVIE_FIELDS, contract_document, dictionary_rows)
    from raw_movies import MOVIE_COLUMNS as RAW_MOVIE_COLUMNS, parse_movies_source
    from ratings_etl import clean_interactions

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DATASET = "rounakbanik/the-movies-dataset"
VERSION_DATE = date(2017, 11, 10)
POSTER_BASE = "https://image.tmdb.org/t/p/w500"
MAX_INT64 = 2**63 - 1
COMPLETENESS_FIELDS = ["original_title", "overview", "release_date", "runtime", "poster_path",
                       "original_language", "imdb_id", "status", "budget", "revenue"]
DUPLICATE_COLUMNS = ["id", "kept_source_records", "discarded_source_records", "classification",
                     "different_raw_fields", "rule", "discarded_raw_json"]
REJECTED_MOVIE_COLUMNS = ["id_raw", "title_raw", "source_records", "reason", "raw_json"]


def compact_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_sources(root: Path) -> dict:
    lock = json.loads((root / "data/sources.lock.json").read_text(encoding="utf-8"))
    if lock.get("dataset") != SOURCE_DATASET or lock.get("dataset_version") != 7:
        raise ValueError("El lock debe identificar The Movies Dataset, version 7")
    expected_names = {"movies_metadata.csv", "ratings_small.csv", "links_small.csv"}
    if {spec["name"] for spec in lock["files"]} != expected_names:
        raise ValueError("Lista de fuentes distinta de la esperada")
    observed = {}
    for spec in lock["files"]:
        path = root / "data/raw" / spec["name"]
        found = digest(path)
        if found != spec["sha256"] or path.stat().st_size != spec["size_bytes"]:
            raise ValueError(f"Integridad fallida: {spec['name']}; no se escribira una nueva salida")
        observed[spec["name"]] = {"sha256": found, "bytes": path.stat().st_size,
                                  "csv_records": spec["rows"]}
    return observed


def clean_text(value: str) -> str | None:
    value = unicodedata.normalize("NFC", " ".join(value.split()))
    return value or None


def positive_id(value: str) -> int | None:
    value = value.strip()
    if not re.fullmatch(r"[0-9]+", value):
        return None
    result = int(value)
    return result if 0 < result <= MAX_INT64 else None


def clean_number(raw: str, field: str, flags: list[str], *, integral: bool = False,
                 zero_unknown: bool = False, maximum: int | None = None):
    if not raw.strip():
        flags.append(f"missing_{field}")
        return None
    try:
        number = Decimal(raw.strip())
        if not number.is_finite() or number < 0 or (maximum is not None and number > maximum):
            raise ValueError()
        if integral and (number != number.to_integral_value() or number > MAX_INT64):
            raise ValueError()
        value = int(number) if integral else float(number)
        if not integral and not math.isfinite(value):
            raise ValueError()
    except (InvalidOperation, ValueError, OverflowError):
        flags.append(f"invalid_{field}")
        return None
    if value == 0 and zero_unknown:
        flags.append(f"{field}_zero_as_unknown")
        return None
    return value


def clean_genres(raw: str, flags: list[str]) -> tuple[list[str], list[int]]:
    if not raw.strip():
        flags.append("missing_genres")
        return [], []
    try:
        if len(raw) > 100_000:
            raise ValueError("Genre string too large")
        try:
            values = json.loads(raw)
        except json.JSONDecodeError:
            values = ast.literal_eval(raw)
        if not isinstance(values, list):
            raise ValueError("Genres is not a list")
        pairs = {}
        for entry in values:
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
                raise ValueError("Genre has wrong structure")
            genre_id = entry.get("id")
            if isinstance(genre_id, bool) or not isinstance(genre_id, int) or genre_id <= 0:
                raise ValueError("Genre ID invalid")
            name = clean_text(entry["name"])
            if name is None or (genre_id in pairs and pairs[genre_id] != name):
                raise ValueError("Genre name invalid or conflicting")
            pairs[genre_id] = name
        if len(set(pairs.values())) != len(pairs):
            raise ValueError("Same genre name assigned to different IDs")
        ordered = sorted(pairs.items(), key=lambda pair: (pair[1].casefold(), pair[0]))
        if len(values) != len(ordered):
            flags.append("duplicate_genres_removed")
        if not ordered:
            flags.append("empty_genres")
        return [name for _, name in ordered], [genre_id for genre_id, _ in ordered]
    except (ValueError, SyntaxError, TypeError, RecursionError):
        flags.append("invalid_genres")
        return [], []


def clean_movies(rows: list[dict]) -> dict:
    """Limpia filas lógicas y deduplica sin elegir por magnitud de votos/popularidad."""
    candidates = defaultdict(list)
    rejected = []
    normalization_counts = Counter()
    for raw in rows:
        records = raw.get("_source_records")
        if not isinstance(records, list) or not records or any(
            isinstance(x, bool) or not isinstance(x, int) or x < 2 for x in records
        ):
            raise ValueError("Cada fila requiere _source_records con ordinales CSV validos")
        flags = []
        if raw.get("_repair"):
            flags.append("split_record_repaired")
        movie_id = positive_id(raw["id"])
        title = clean_text(raw["title"])
        original_title = clean_text(raw["original_title"])
        if title is None and original_title is not None:
            title = original_title
            flags.append("title_from_original_title")
        if movie_id is None or title is None:
            rejected.append({"id_raw": raw["id"], "title_raw": raw["title"],
                             "source_records": compact_json(records),
                             "reason": "invalid_id" if movie_id is None else "missing_title",
                             "raw_json": compact_json({key: raw[key] for key in RAW_MOVIE_COLUMNS})})
            continue

        overview = clean_text(raw["overview"])
        if overview is None:
            flags.append("missing_overview")
        genres, genre_ids = clean_genres(raw["genres"], flags)
        for field in ["title", "original_title", "overview", "status"]:
            if (clean_text(raw[field]) or "") != raw[field]:
                normalization_counts[f"text_normalized_{field}"] += 1

        date_raw = raw["release_date"].strip()
        parsed_date = None
        if date_raw:
            try:
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_raw):
                    raise ValueError()
                parsed_date = date.fromisoformat(date_raw)
            except ValueError:
                flags.append("invalid_release_date")
        else:
            flags.append("missing_release_date")
        if parsed_date is not None and parsed_date > VERSION_DATE:
            flags.append("release_after_dataset_version_date")

        runtime = clean_number(raw["runtime"], "runtime", flags, zero_unknown=True)
        budget = clean_number(raw["budget"], "budget", flags, integral=True, zero_unknown=True)
        revenue = clean_number(raw["revenue"], "revenue", flags, integral=True, zero_unknown=True)
        popularity = clean_number(raw["popularity"], "popularity", flags)
        vote_count = clean_number(raw["vote_count"], "vote_count", flags, integral=True)
        vote_average = clean_number(raw["vote_average"], "vote_average", flags, maximum=10)
        if vote_count is None or vote_count == 0:
            vote_average = None
            flags.append("rating_without_votes_as_unknown")
        elif vote_average == 0:
            flags.append("zero_rating_with_votes_preserved")

        poster_path = raw["poster_path"].strip() or None
        if poster_path is None:
            flags.append("missing_poster_path")
        elif not re.fullmatch(r"/[A-Za-z0-9_.-]+\.(jpg|jpeg|png|webp)", poster_path, re.IGNORECASE):
            poster_path = None
            flags.append("invalid_poster_path")
        language = (raw["original_language"].strip().lower() or None)
        if language is None:
            flags.append("missing_original_language")
        imdb_id = raw["imdb_id"].strip() or None
        if imdb_id and not re.fullmatch(r"tt[0-9]+", imdb_id):
            imdb_id = None
            flags.append("invalid_imdb_id")
        adult = {"true": True, "false": False}.get(raw["adult"].strip().lower())
        if adult is None:
            flags.append("missing_or_invalid_adult")
        item = {
            "id": movie_id, "title": title, "original_title": original_title, "overview": overview,
            "genres": compact_json(genres), "genre_ids": compact_json(genre_ids),
            "release_date": parsed_date.isoformat() if parsed_date else None,
            "release_year": parsed_date.year if parsed_date else None,
            "runtime": runtime, "vote_average": vote_average, "vote_count": vote_count,
            "popularity": popularity, "budget": budget, "revenue": revenue,
            "poster_path": poster_path, "poster_url": POSTER_BASE + poster_path if poster_path else None,
            "original_language": language, "imdb_id": imdb_id, "adult": adult,
            "status": clean_text(raw["status"]), "genre_count": len(genres),
            "has_overview": overview is not None, "has_poster": poster_path is not None,
            "has_votes": vote_count is not None and vote_count > 0,
            "quality_flags": compact_json(sorted(set(flags))), "source_records": compact_json(records),
        }
        score = sum(item[field] is not None for field in COMPLETENESS_FIELDS) + bool(genres)
        candidates[movie_id].append((item, raw, score, min(records)))

    accepted, duplicates = [], []
    for movie_id, group in sorted(candidates.items()):
        group.sort(key=lambda candidate: (-candidate[2], candidate[3]))
        selected, selected_raw, _, _ = group[0]
        if len(group) > 1:
            selected["quality_flags"] = compact_json(sorted(set(
                json.loads(selected["quality_flags"]) + ["duplicate_id_resolved"])))
        accepted.append(selected)
        for discarded, discarded_raw, _, _ in group[1:]:
            differences = [key for key in RAW_MOVIE_COLUMNS if selected_raw[key] != discarded_raw[key]]
            duplicates.append({
                "id": movie_id, "kept_source_records": selected["source_records"],
                "discarded_source_records": discarded["source_records"],
                "classification": "exact_raw_duplicate" if not differences else "different_snapshot_values",
                "different_raw_fields": compact_json(differences),
                "rule": "descriptive_completeness_desc_then_source_record_asc; whole row",
                "discarded_raw_json": compact_json({key: discarded_raw[key] for key in RAW_MOVIE_COLUMNS}),
            })
    frame = pd.DataFrame(accepted, columns=MOVIE_COLUMNS).astype(MOVIE_DTYPES)
    rejected_frame = pd.DataFrame(rejected, columns=REJECTED_MOVIE_COLUMNS)
    duplicate_frame = pd.DataFrame(duplicates, columns=DUPLICATE_COLUMNS)
    if len(rows) != len(frame) + len(rejected_frame) + len(duplicate_frame):
        raise ValueError("Las filas logicas no concilian con catalogo, duplicados y rechazos")
    flags = Counter(flag for values in frame["quality_flags"] for flag in json.loads(values))
    summary = {
        "logical_input_rows": len(rows), "clean_rows": len(frame), "clean_columns": len(frame.columns),
        "duplicate_rows_removed": len(duplicate_frame), "duplicate_id_groups": sum(len(g) > 1 for g in candidates.values()),
        "duplicate_classifications": dict(Counter(item["classification"] for item in duplicates)),
        "rejected_logical_rows": len(rejected_frame),
        "nulls_after_cleaning": {key: int(frame[key].isna().sum()) for key in frame.columns},
        "quality_flags_after_deduplication": dict(sorted(flags.items())),
        "text_changes_before_deduplication": dict(sorted(normalization_counts.items())),
        "genres": sorted({name for values in frame["genres"] for name in json.loads(values)}),
        "deduplication_completeness_fields": COMPLETENESS_FIELDS + ["genres_nonempty"],
        "deduplication_tie_break": "lowest source record; no selection by rating, vote count or popularity magnitude",
        "rating_threshold_applied": False, "statistical_imputation_applied": False,
        "catalog_filters_applied": [],
    }
    return {"movies_clean": frame, "duplicates": duplicate_frame, "rejected": rejected_frame, "summary": summary}


def validate_movies(frame: pd.DataFrame) -> None:
    if list(frame.columns) != MOVIE_COLUMNS:
        raise ValueError("Columnas del catalogo diferentes del contrato")
    if frame["id"].duplicated().any() or frame["id"].isna().any() or (frame["id"] <= 0).any():
        raise ValueError("El ID de catalogo debe ser positivo y unico")
    for name, dtype, nullable, *_ in MOVIE_FIELDS:
        if not nullable and frame[name].isna().any():
            raise ValueError(f"Hay nulos prohibidos en {name}")
        if str(frame[name].dtype) != dtype:
            raise ValueError(f"Tipo incorrecto para {name}: {frame[name].dtype}")
    if frame["title"].str.strip().eq("").any():
        raise ValueError("Titulo vacio")
    for field in ["runtime", "vote_average", "vote_count", "popularity", "budget", "revenue"]:
        values = frame[field].dropna()
        if not all(math.isfinite(float(value)) for value in values) or (values < 0).any():
            raise ValueError(f"Valor numerico invalido en {field}")
    for field in ["runtime", "budget", "revenue"]:
        if (frame[field].dropna() <= 0).any():
            raise ValueError(f"Se esperaba positivo o nulo en {field}")
    if (frame["vote_average"].dropna() > 10).any():
        raise ValueError("Calificacion TMDB fuera de escala")
    expected_votes = frame["vote_count"].gt(0).fillna(False).astype("boolean")
    if not expected_votes.equals(frame["has_votes"]):
        raise ValueError("has_votes no coincide con vote_count")
    if frame.loc[~expected_votes, "vote_average"].notna().any():
        raise ValueError("Promedio presente sin votos")
    for row in frame.itertuples(index=False):
        arrays = {key: json.loads(getattr(row, key)) for key in JSON_COLUMNS}
        if not all(isinstance(value, list) for value in arrays.values()):
            raise ValueError("Array JSON esperado")
        genres, ids = arrays["genres"], arrays["genre_ids"]
        if len(genres) != row.genre_count or len(genres) != len(ids) or len(set(genres)) != len(genres):
            raise ValueError("Generos desalineados o repetidos")
        if not all(isinstance(value, str) and value for value in genres + arrays["quality_flags"]):
            raise ValueError("Array de texto invalido")
        if not all(type(value) is int and value > 0 for value in ids):
            raise ValueError("ID de genero invalido")
        if not arrays["source_records"] or not all(type(value) is int and value >= 2 for value in arrays["source_records"]):
            raise ValueError("Procedencia invalida")
        if pd.notna(row.release_date):
            parsed = date.fromisoformat(row.release_date)
            if pd.isna(row.release_year) or parsed.year != row.release_year:
                raise ValueError("Año de estreno inconsistente")
        elif pd.notna(row.release_year):
            raise ValueError("Año presente sin fecha")
        if bool(row.has_overview) != pd.notna(row.overview) or bool(row.has_poster) != pd.notna(row.poster_path):
            raise ValueError("Indicador de disponibilidad inconsistente")
        expected_url = POSTER_BASE + row.poster_path if pd.notna(row.poster_path) else None
        if (row.poster_url if pd.notna(row.poster_url) else None) != expected_url:
            raise ValueError("URL de imagen inconsistente")


def to_api_records(movies: pd.DataFrame, limit: int | None = None) -> list[dict]:
    """Convierte tipos nullable y arrays CSV en valores JSON nativos para integración."""
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
        raise ValueError("limit debe ser entero no negativo o None")
    selected = movies if limit is None else movies.head(limit)
    result = []
    for row in selected.to_dict("records"):
        output = {}
        for key, value in row.items():
            if key in JSON_COLUMNS:
                output[key] = json.loads(value) if isinstance(value, str) else value
            elif value is None or pd.isna(value):
                output[key] = None
            elif hasattr(value, "item"):
                output[key] = value.item()
            else:
                output[key] = value
        result.append(output)
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


def load_clean_movies(root: Path = ROOT) -> pd.DataFrame:
    """Carga el CSV con los tipos del contrato, manteniendo arrays como JSON strings."""
    path = Path(root) / "data/processed/movies_clean.csv"
    frame = pd.read_csv(path, dtype="string", keep_default_na=False)
    if list(frame.columns) != MOVIE_COLUMNS:
        raise ValueError("El CSV procesado no cumple el esquema de catalogo")
    for column, dtype in MOVIE_DTYPES.items():
        values = frame[column].replace("", pd.NA)
        if dtype == "boolean":
            if not values.dropna().isin(["True", "False"]).all():
                raise ValueError(f"Booleano CSV invalido en {column}")
            frame[column] = values.map({"True": True, "False": False}).astype("boolean")
        elif dtype in {"Int64", "Float64"}:
            frame[column] = pd.to_numeric(values, errors="raise").astype(dtype)
        else:
            frame[column] = values.astype(dtype)
    validate_movies(frame)
    return frame


def read_simple_csv(path: Path, expected_columns: list[str]) -> pd.DataFrame:
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        if next(reader, []) != expected_columns:
            raise ValueError(f"Cabecera inesperada en {path.name}")
        rows = []
        for ordinal, values in enumerate(reader, 2):
            if len(values) != len(expected_columns):
                raise ValueError(f"Ancho CSV irregular en {path.name}, registro {ordinal}")
            rows.append({**dict(zip(expected_columns, values)), "_source_record": ordinal})
    return pd.DataFrame(rows, columns=expected_columns + ["_source_record"])


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def etl_report(audit: dict) -> str:
    p, m, r = audit["parsing"], audit["movies"], audit["interactions"]
    lines = ["# Pelis-CienciaDatos — Informe de ETL: ETL", "",
             "**Estado: ETL ejecutado, resultados validados y originales preservados.**", "",
             f"Ejecución UTC: `{audit['generated_at_utc']}`. Contrato `{CONTRACT_VERSION}`. "
             "Fuente: The Movies Dataset, versión 7.", "",
             "## Resultados", "", "| Paso | Registros |", "|---|---:|",
             f"| Registros CSV originales de metadatos | {p['csv_records']:,} |",
             f"| Películas recuperadas de pares partidos | {p['repaired_movies']} |",
             f"| Filas lógicas después de reconstruir | {p['logical_rows_after_repair']:,} |",
             f"| Duplicados retirados de la salida | {m['duplicate_rows_removed']} |",
             f"| Películas limpias con ID único | **{m['clean_rows']:,}** |",
             f"| Calificaciones limpias enlazadas | **{r['ratings_clean_rows']:,}** |",
             f"| Calificaciones no incorporadas, con motivo | {r['ratings_rejected_rows']} |",
             f"| Correspondencias limpias | {r['links_clean_rows']:,} |",
             f"| Correspondencias no incorporadas, con motivo | {r['links_rejected_rows']} |",
             f"| Usuarios conservados | {r['users_clean']} |",
             f"| Películas con calificaciones individuales | {r['tmdb_movies_with_ratings']:,} |", "",
             "Los seis registros irregulares se reconstruyeron en tres películas. La reducción adicional de tres "
             "registros no es una eliminación de películas: proviene de unir sus dos fragmentos. "
             "Después se retiraron 30 filas duplicadas. No se descartaron películas por presupuesto, ingresos, carátula o sinopsis ausentes.", "",
             "## Reglas aplicadas", "",
             "- Se verifican los SHA-256 originales antes y después de ejecutar el ETL.",
             "- Se reparan únicamente los tres pares conocidos, comprobando contenido, ID y posición. No se inventan valores.",
             "- La deduplicación conserva una fila completa por mayor completitud descriptiva; los empates usan el primer registro de origen. "
             "No se selecciona por mayor popularidad, rating ni cantidad de votos.",
             "- Ceros en presupuesto, ingresos y duración se representan como desconocidos. Los valores positivos extremos se conservan.",
             "- Un conteo de cero votos se conserva como cero; el promedio sin respaldo de votos se representa como nulo.",
             "- Un promedio cero con votos se conserva, con indicador de calidad. Popularidad cero también se conserva.",
             "- Géneros: lectura con JSON o ast.literal_eval, nombres únicos, orden estable y JSON válido. Se preserva la taxonomía histórica, incluido Foreign.",
             "- Se preservan los códigos de idioma y fechas del snapshot; no se actualizan con datos externos. Fechas posteriores a la versión se señalan.",
             "- Nulos escalares: campo vacío en CSV y null en API. Las listas son arrays JSON. No se generan NaN o Infinity en respuestas JSON.", "",
             "## Ausencias después del ETL", "", "| Campo | Películas con valor nulo |", "|---|---:|"]
    for field in ["overview", "release_date", "runtime", "vote_average", "budget", "revenue", "poster_path", "original_language"]:
        lines.append(f"| `{field}` | {m['nulls_after_cleaning'][field]:,} |")
    lines += ["", "Los nulos de esta tabla son una representación explícita de información desconocida. "
              "La salida está limpia respecto al contrato y mantiene esa incertidumbre, sin imputaciones estadísticas globales.", "",
              "## Calificaciones no enlazadas", "", "| Motivo | Registros |", "|---|---:|"]
    for reason, count in r["ratings_rejected_by_reason"].items():
        lines.append(f"| `{reason}` | {count} |")
    lines += ["", f"Se conserva **{r['retained_percent']:.2f}%** de las calificaciones originales. "
              "Este porcentaje expresa cobertura de integración, no precisión del recomendador. "
              "La unión se valida como muchos-a-uno y no multiplica interacciones.", "",
              "## Entregables", "",
              "| Archivo | Contenido |", "|---|---|",
              "| `data/processed/movies_clean.csv` | Catálogo de 26 columnas, con IDs TMDB, géneros, métricas y procedencia |",
              "| `data/processed/ratings_clean.csv` | Calificaciones individuales y correspondencia TMDB, 6 columnas |",
              "| `data/processed/links_clean.csv` | Mapeo MovieLens–TMDB, 4 columnas |",
              "| `data/processed/data_dictionary.csv` | Diccionario de 36 campos de las tres tablas |",
              "| `data/processed/schema.json` | Contrato implementado, tipos, claves y reglas |",
              "| `reports/etl/` | Auditoría, reparaciones, duplicados, rechazos y hashes de salida |", "",
              "## Reproducir", "", "```powershell", "py -3 -m pip install -r requirements.txt",
              "py -3 -m backend.etl_eda", "py -3 -m unittest discover -s tests -v", "```", "",
              "También se admite `py -3 backend/etl_eda.py`. Se recomienda un entorno virtual dedicado. "
              "La guía incluida describe cómo ejecutarlo sin activar scripts de PowerShell.", "",
              "## Alcance y modelado posterior", "",
              "El catálogo queda preparado para el EDA y la integración. El umbral de alta calificación, mínimos de votos, "
              "particiones, imputaciones aprendidas, escalado y entrenamiento se definirán posteriormente. "
              "Los indicadores de calidad son diagnósticos y no se incorporan automáticamente como variables de un modelo.", "",
              "Las métricas del reporte son conteos calculados sobre los archivos del paquete. "
              "El original es una captura histórica; las variables de popularidad y votos no representan información disponible antes del estreno.", "",
              "## Fuentes", "",
              "- [The Movies Dataset, Rounak Banik](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset).",
              "- [Pandas 2.2: validación de uniones](https://pandas.pydata.org/pandas-docs/version/2.2/reference/api/pandas.merge.html).",
              "- [Pandas 2.2: enteros con valores ausentes](https://pandas.pydata.org/pandas-docs/version/2.2/user_guide/integer_na.html).",
              "- [Python 3.12: lectura de literales](https://docs.python.org/3.12/library/ast.html#ast.literal_eval).",
              "- El paquete conserva el manifiesto original y las condiciones y atribución de sus fuentes.", ""]
    return "\n".join(lines)


def run_etl(root: Path = ROOT) -> dict:
    root = Path(root).resolve()
    before = verify_sources(root)
    parsed = parse_movies_source(root / "data/raw/movies_metadata.csv")
    catalog = clean_movies(parsed.rows)
    movies = catalog["movies_clean"]
    validate_movies(movies)
    ratings_raw = read_simple_csv(root / "data/raw/ratings_small.csv", ["userId", "movieId", "rating", "timestamp"])
    links_raw = read_simple_csv(root / "data/raw/links_small.csv", ["movieId", "imdbId", "tmdbId"])
    interactions = clean_interactions(ratings_raw, links_raw, set(int(x) for x in movies["id"]))
    if verify_sources(root) != before:
        raise ValueError("Los originales cambiaron durante el ETL")
    to_api_records(movies, limit=100)
    audit = {
        "status": "completed", "contract_version": CONTRACT_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": sys.version.split()[0], "pandas": pd.__version__},
        "source": {"dataset": SOURCE_DATASET, "version": 7, "version_date": VERSION_DATE.isoformat()},
        "raw_integrity": before, "raw_unchanged": True, "parsing": parsed.counts,
        "movies": catalog["summary"], "interactions": interactions["summary"],
        "validation": {"catalog_contract": "passed", "raw_sha256": "passed",
                       "referential_integrity": "passed", "input_output_reconciliation": "passed",
                       "api_json_sample_no_nan": "passed"},
    }
    # Escribir en un staging privado. Solo publicar cuando las validaciones concluyen.
    with tempfile.TemporaryDirectory(prefix="pelis-etl-stage-", dir=root) as temp:
        stage = Path(temp)
        frames = {
            "data/processed/movies_clean.csv": movies,
            "data/processed/ratings_clean.csv": interactions["ratings_clean"],
            "data/processed/links_clean.csv": interactions["links_clean"],
            "data/processed/data_dictionary.csv": pd.DataFrame(dictionary_rows()),
            "reports/etl/duplicates_movies.csv": catalog["duplicates"],
            "reports/etl/rejected_movies.csv": catalog["rejected"],
            "reports/etl/rejected_ratings.csv": interactions["rejected_ratings"],
            "reports/etl/rejected_links.csv": interactions["rejected_links"],
        }
        for relative, frame in frames.items():
            output = stage / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(output, index=False, encoding="utf-8", lineterminator="\n", na_rep="")
        write_json(stage / "data/processed/schema.json", contract_document())
        write_json(stage / "reports/etl/repairs_movies.json", parsed.repairs)
        write_json(stage / "reports/etl/rejected_raw_movies.json", parsed.rejected)
        write_json(stage / "reports/etl/etl_audit.json", audit)
        (stage / "reports/etl/etl_report.md").write_text(etl_report(audit), encoding="utf-8", newline="\n")
        reloaded = load_clean_movies(stage)
        pd.testing.assert_frame_equal(movies, reloaded)
        outputs = {}
        for path in sorted(stage.rglob("*")):
            if path.is_file():
                relative = path.relative_to(stage).as_posix()
                outputs[relative] = {"sha256": digest(path), "bytes": path.stat().st_size}
        manifest = {"contract_version": CONTRACT_VERSION, "generated_at_utc": audit["generated_at_utc"],
                    "inputs": before, "outputs": outputs,
                    "reproducibility": "Data CSVs, schema, receipts and rejects deterministic for fixed raw and runtime; audit timestamps vary."}
        write_json(stage / "reports/etl/etl_manifest.json", manifest)
        paths = sorted(p for p in stage.rglob("*") if p.is_file() and p.name != "etl_manifest.json")
        paths.append(stage / "reports/etl/etl_manifest.json")
        for path in paths:
            destination = root / path.relative_to(stage)
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, destination)
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Raíz de un proyecto con las fuentes fijadas")
    args = parser.parse_args()
    try:
        audit = run_etl(args.root)
    except (OSError, ValueError, TypeError, KeyError, csv.Error, AssertionError) as exc:
        print(f"ERROR ETL: {exc}", file=sys.stderr)
        return 1
    print("ETL completada: originales verificados y salidas validadas.")
    print(f"  Peliculas limpias: {audit['movies']['clean_rows']:,}")
    print(f"  Peliculas recuperadas: {audit['parsing']['repaired_movies']}")
    print(f"  Duplicados retirados: {audit['movies']['duplicate_rows_removed']}")
    print(f"  Calificaciones enlazadas: {audit['interactions']['ratings_clean_rows']:,}")
    print(f"  Calificaciones con motivo de exclusion: {audit['interactions']['ratings_rejected_rows']}")
    print(f"  Resultados: {Path(args.root).resolve() / 'data/processed'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
