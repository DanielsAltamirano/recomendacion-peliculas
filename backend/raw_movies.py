"""Lectura estructural trazable del CSV original de The Movies Dataset v7.

Solo se reparan las tres rupturas de sinopsis comprobadas en la validación de fuentes. No se
infieren valores, no se limpian tipos y nunca se modifica el archivo de origen.
Los ordinales identifican registros CSV con cabecera=1, no líneas físicas.
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


MOVIE_COLUMNS = [
    "adult", "belongs_to_collection", "budget", "genres", "homepage", "id",
    "imdb_id", "original_language", "original_title", "overview", "popularity",
    "poster_path", "production_companies", "production_countries", "release_date",
    "revenue", "runtime", "spoken_languages", "status", "tagline", "title", "video",
    "vote_average", "vote_count",
]

# Hashes del par de listas CSV, serializado como JSON UTF-8 sin espacios.
# Este anclaje evita aplicar la reparación a otra versión o a datos alterados.
KNOWN_SPLITS = {
    19731: {
        "second_record": 19732, "id": "82663", "imdb_id": "tt0113002",
        "title": "Midnight Man", "release_date": "1997-08-20",
        "pair_sha256": "f9850d984562769dac0353953d55fb227a349f351a4e14526948c95fd8908eea",
    },
    29504: {
        "second_record": 29505, "id": "122662", "imdb_id": "tt2423504",
        "title": "Mardock Scramble: The Third Exhaust", "release_date": "2012-09-29",
        "pair_sha256": "5168d1db452f506297aec0fafb700d937ec5b280b63bd5ae479021e8c922161b",
    },
    35588: {
        "second_record": 35589, "id": "249260", "imdb_id": "tt2622826",
        "title": "Avalanche Sharks", "release_date": "2014-01-01",
        "pair_sha256": "72c48c90dea481d8b61762f925a6db2a40dd20c2aa404dedcb8b0f29bbdad1e1",
    },
}


@dataclass(slots=True)
class ParsedMovies:
    """Resultado de lectura: originales lógicos, recibos y pérdidas explícitas."""

    rows: list[dict]
    repairs: list[dict]
    rejected: list[dict]
    counts: dict


def _json_hash(value: object) -> str:
    serialized = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _verified_pair(first_record: int, first: list[str], second_record: int,
                   second: list[str]) -> bool:
    spec = KNOWN_SPLITS.get(first_record)
    if spec is None or len(first) != 10 or len(second) != 15:
        return False
    return (
        second_record == spec["second_record"]
        and first[0] == "False"
        and first[5] == spec["id"]
        and first[6] == spec["imdb_id"]
        and second[5] == spec["release_date"]
        and second[11] == spec["title"]
        and second[12] == "False"
        and _json_hash([first, second]) == spec["pair_sha256"]
    )


def parse_movies_source(path: Path) -> ParsedMovies:
    """Lee CSV y reconstruye únicamente tres pares anclados a contenido conocido.

    Cada fila devuelve los 24 campos originales como cadenas, más
    ``_source_records`` (lista de ordinales CSV) y ``_repair`` (None o
    ``joined_split_overview``). Una fila de ancho inesperado que no coincida con
    el patrón comprobado queda en ``rejected`` con todos sus campos originales.

    Un error de sintaxis CSV o una cabecera distinta detiene la lectura: no puede
    saberse de forma segura dónde termina cada registro en esas condiciones.
    """
    path = Path(path)
    previous_limit = csv.field_size_limit()
    csv.field_size_limit(10 * 1024 * 1024)
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source, strict=True)
            header = next(reader, [])
            if header != MOVIE_COLUMNS:
                raise ValueError(f"Cabecera inesperada en {path.name}; se requieren las 24 columnas de v7.")
            records = list(enumerate(reader, start=2))
    except csv.Error as exc:
        raise ValueError(f"CSV no interpretable en {path.name}: {exc}") from exc
    finally:
        csv.field_size_limit(previous_limit)

    if not records:
        raise ValueError(f"{path.name} no contiene registros de datos.")

    rows: list[dict] = []
    repairs: list[dict] = []
    rejected: list[dict] = []
    index = 0
    while index < len(records):
        ordinal, values = records[index]
        if len(values) == len(MOVIE_COLUMNS):
            row = dict(zip(MOVIE_COLUMNS, values))
            row.update({"_source_records": [ordinal], "_repair": None})
            rows.append(row)
            index += 1
            continue

        if index + 1 < len(records):
            next_ordinal, next_values = records[index + 1]
            if _verified_pair(ordinal, values, next_ordinal, next_values):
                reconstructed = values[:9] + [values[9] + "\n" + next_values[0]] + next_values[1:]
                if len(reconstructed) != len(MOVIE_COLUMNS):
                    raise AssertionError("La reparación verificada no produjo 24 campos.")
                row = dict(zip(MOVIE_COLUMNS, reconstructed))
                row.update({"_source_records": [ordinal, next_ordinal],
                            "_repair": "joined_split_overview"})
                rows.append(row)
                repairs.append({
                    "id": int(row["id"]), "title": row["title"],
                    "source_records": [ordinal, next_ordinal],
                    "reason": "joined_split_overview",
                    "explanation": "Unión de la continuación de la sinopsis; se conservan todos los campos y se reinserta un salto de línea.",
                    "before_field_counts": [len(values), len(next_values)],
                    "before_fields": [values, next_values],
                    "before_pair_sha256": _json_hash([values, next_values]),
                    "after_field_count": len(reconstructed),
                    "after_fields_sha256": _json_hash(reconstructed),
                    "after_fields": reconstructed,
                })
                index += 2
                continue

        rejected.append({
            "source_records": [ordinal],
            "reason": ("known_split_not_matching_expected_content"
                       if ordinal in KNOWN_SPLITS else "unrecognized_field_count"),
            "field_count": len(values),
            "raw_fields": values,
        })
        index += 1

    complete_count = sum(len(values) == len(MOVIE_COLUMNS) for _, values in records)
    irregular_count = len(records) - complete_count
    repaired_records = sum(len(receipt["source_records"]) for receipt in repairs)
    rejected_records = sum(len(receipt["source_records"]) for receipt in rejected)
    counts = {
        "csv_records": len(records),
        "complete_records": complete_count,
        "irregular_records": irregular_count,
        "repaired_movies": len(repairs),
        "repaired_csv_records": repaired_records,
        "rejected_csv_records": rejected_records,
        "logical_rows_after_repair": len(rows),
    }
    if irregular_count != repaired_records + rejected_records:
        raise AssertionError("La conciliación de registros irregulares no coincide.")
    if len(rows) != complete_count + len(repairs):
        raise AssertionError("La conciliación de filas lógicas no coincide.")
    return ParsedMovies(rows=rows, repairs=repairs, rejected=rejected, counts=counts)
