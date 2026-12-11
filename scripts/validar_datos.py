#!/usr/bin/env python3
"""Audita los originales de validación de fuentes sin limpiarlos. Python 3.10+, sin dependencias."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADERS = {
    "movies_metadata.csv": [
        "adult", "belongs_to_collection", "budget", "genres", "homepage", "id",
        "imdb_id", "original_language", "original_title", "overview", "popularity",
        "poster_path", "production_companies", "production_countries", "release_date",
        "revenue", "runtime", "spoken_languages", "status", "tagline", "title", "video",
        "vote_average", "vote_count",
    ],
    "ratings_small.csv": ["userId", "movieId", "rating", "timestamp"],
    "links_small.csv": ["movieId", "imdbId", "tmdbId"],
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def empty(value: str) -> bool:
    return not value.strip()


def integer(value: str) -> int | None:
    value = value.strip()
    if not re.fullmatch(r"[0-9]+", value):
        return None
    number = int(value)
    return number if number > 0 else None


def number(value: str) -> float | None:
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def percent(numerator: int, denominator: int) -> float | None:
    return round(100 * numerator / denominator, 4) if denominator else None


def iso_date(value: str) -> date | None:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def read_csv(path: Path, expected: list[str]) -> tuple[list[dict], dict]:
    csv.field_size_limit(10 * 1024 * 1024)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        headers = next(reader, [])
        if headers != expected:
            raise ValueError(f"Cabecera inesperada en {path.name}: {headers!r}")
        rows, malformed, total_records = [], [], 0
        for ordinal, values in enumerate(reader, start=2):
            total_records += 1
            if len(values) != len(headers):
                malformed.append({"csv_record_including_header": ordinal,
                                  "field_count": len(values), "raw_fields": values})
                continue  # Recorded explicitly, never coerced or silently skipped.
            row = dict(zip(headers, values))
            row["__csv_record__"] = ordinal
            rows.append(row)
    repetitions = Counter(tuple(row[h] for h in headers) for row in rows)
    info = {
        "rows": total_records, "well_formed_rows_profiled": len(rows),
        "malformed_row_count": len(malformed), "malformed_csv_records": malformed,
        "columns": len(headers), "headers": headers,
        "size_bytes": path.stat().st_size, "sha256": digest(path),
        "exact_duplicate_rows_beyond_first": sum(n - 1 for n in repetitions.values()),
        "blank_by_column": {h: sum(empty(row[h]) for row in rows) for h in headers},
        "profile_scope": "Per-column and semantic counts include only full-width CSV records; malformed records are separately retained in this report.",
    }
    return rows, info


def numeric_profile(rows: list[dict], key: str, *, minimum: float = 0,
                    maximum: float | None = None, whole: bool = False) -> dict:
    blanks, failures, out_of_range, nonintegers = 0, [], [], []
    values = []
    for record, row in enumerate(rows, start=2):
        record = row["__csv_record__"]
        raw = row[key]
        if empty(raw):
            blanks += 1
            continue
        value = number(raw)
        if value is None:
            failures.append({"csv_record_including_header": record, "value": raw})
            continue
        values.append(value)
        if value < minimum or (maximum is not None and value > maximum):
            out_of_range.append(record)
        if value != math.floor(value):
            nonintegers.append(record)
    return {
        "blank": blanks, "invalid_or_nonfinite": len(failures),
        "invalid_examples": failures[:10], "out_of_range": len(out_of_range),
        "out_of_range_record_examples": out_of_range[:10],
        "noninteger": len(nonintegers), "integer_required": whole, "zero": values.count(0),
        "finite_values": len(values),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def genre_list(raw: str) -> list | None:
    if len(raw) > 100_000:
        return None
    try:
        value = json.loads(raw)
    except (ValueError, TypeError):
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError, TypeError, RecursionError):
            return None
    if not isinstance(value, list):
        return None
    if any(not isinstance(g, dict) or not isinstance(g.get("name"), str)
           or not g["name"].strip() or not isinstance(g.get("id"), int)
           or isinstance(g.get("id"), bool) or g["id"] <= 0 for g in value):
        return None
    return value


def audit_movies(rows: list[dict]) -> dict:
    ids = Counter(integer(row["id"]) for row in rows if integer(row["id"]) is not None)
    invalid_ids = [
        {"csv_record_including_header": row["__csv_record__"], "value": row["id"], "title": row["title"]}
        for i, row in enumerate(rows, start=2) if integer(row["id"]) is None
    ]
    dates, bad_dates, blank_dates = [], [], 0
    invalid_genres, no_genres, valid_genres = 0, 0, 0
    names = Counter()
    eligible_50 = eligible_1 = high_50 = 0
    malformed_posters = []
    for i, row in enumerate(rows, start=2):
        i = row["__csv_record__"]
        raw_date = row["release_date"].strip()
        parsed_date = iso_date(raw_date)
        if not raw_date:
            blank_dates += 1
        elif parsed_date is None:
            bad_dates.append({"csv_record_including_header": i, "value": raw_date})
        else:
            dates.append(parsed_date)
        genres = genre_list(row["genres"])
        if genres is None:
            invalid_genres += 1
        else:
            valid_genres += 1
            no_genres += not genres
            # Do not let visibly shifted records introduce fake genre names.
            if integer(row["id"]) is not None and not empty(row["title"]):
                names.update({g["name"] for g in genres})
        if not empty(row["poster_path"]) and not re.fullmatch(
            r"/[A-Za-z0-9_.-]+\.(?:jpg|jpeg|png|webp)", row["poster_path"], re.IGNORECASE
        ):
            malformed_posters.append({"csv_record_including_header": i, "value": row["poster_path"]})
        vote, count = number(row["vote_average"]), number(row["vote_count"])
        if integer(row["id"]) is not None and not empty(row["title"]) and vote is not None \
                and 0 <= vote <= 10 and count is not None and count.is_integer():
            eligible_1 += count >= 1
            eligible_50 += count >= 50
            high_50 += count >= 50 and vote >= 7
    return {
        "valid_positive_id_rows": sum(ids.values()), "unique_valid_ids": len(ids),
        "invalid_id_rows": len(invalid_ids), "invalid_id_examples": invalid_ids[:10],
        "duplicate_id_values": sum(n > 1 for n in ids.values()),
        "duplicate_id_rows_beyond_first": sum(n - 1 for n in ids.values()),
        "duplicate_id_examples": [{"id": key, "rows": n} for key, n in ids.items() if n > 1][:15],
        "numeric": {key: numeric_profile(rows, key, maximum=10 if key == "vote_average" else None,
                                         whole=key == "vote_count")
                    for key in ["budget", "revenue", "runtime", "popularity", "vote_average", "vote_count"]},
        "dates": {
            "valid": len(dates), "blank": blank_dates, "invalid": len(bad_dates),
            "invalid_examples": bad_dates[:10],
            "min": min(dates).isoformat() if dates else None,
            "max": max(dates).isoformat() if dates else None,
            "after_publisher_description_cutoff_2017_07_31": sum(d > date(2017, 7, 31) for d in dates),
        },
        "genres": {"parseable": valid_genres, "invalid": invalid_genres, "empty_lists": no_genres,
                   "names_on_rows_with_id_and_title": dict(sorted(names.items()))},
        "posters": {"present": sum(not empty(r["poster_path"]) for r in rows),
                    "blank": sum(empty(r["poster_path"]) for r in rows),
                    "malformed_paths": len(malformed_posters),
                    "malformed_examples": malformed_posters[:10],
                    "live_availability_checked": False},
        "target_feasibility_only_not_an_agreed_cutoff": {
            "rows_with_valid_id_title_rating_and_at_least_1_vote": eligible_1,
            "rows_with_valid_id_title_rating_and_at_least_50_votes": eligible_50,
            "rows_at_least_50_votes_and_rating_at_least_7": high_50,
            "note": "Conteos preliminares de filas, con duplicados todavia presentes. No se aplica filtro."
        },
    }


def audit_links(rows: list[dict]) -> dict:
    ids = Counter(integer(r["movieId"]) for r in rows if integer(r["movieId"]) is not None)
    tmdb = Counter(integer(r["tmdbId"]) for r in rows if integer(r["tmdbId"]) is not None)
    return {
        "unique_movielens_ids": len(ids),
        "invalid_movielens_ids": sum(integer(r["movieId"]) is None for r in rows),
        "duplicate_movielens_id_rows_beyond_first": sum(n - 1 for n in ids.values()),
        "missing_tmdb_ids": sum(empty(r["tmdbId"]) for r in rows),
        "invalid_nonempty_tmdb_ids": sum(not empty(r["tmdbId"]) and integer(r["tmdbId"]) is None for r in rows),
        "duplicate_tmdb_id_values": sum(n > 1 for n in tmdb.values()),
        "duplicate_tmdb_id_rows_beyond_first": sum(n - 1 for n in tmdb.values()),
    }


def audit_ratings(rows: list[dict]) -> dict:
    pairs = Counter((r["userId"], r["movieId"]) for r in rows)
    timestamps = [number(r["timestamp"]) for r in rows]
    dates = []
    invalid_times = 0
    for value in timestamps:
        if value is None or value < 0 or not value.is_integer():
            invalid_times += 1
            continue
        try:
            dates.append(datetime.fromtimestamp(value, timezone.utc).isoformat())
        except (ValueError, OverflowError, OSError):
            invalid_times += 1
    counts = Counter(r["userId"] for r in rows)
    return {
        "unique_users": len(counts), "unique_movielens_movies": len({r["movieId"] for r in rows}),
        "invalid_user_ids": sum(integer(r["userId"]) is None for r in rows),
        "invalid_movie_ids": sum(integer(r["movieId"]) is None for r in rows),
        "duplicate_user_movie_rows_beyond_first": sum(n - 1 for n in pairs.values()),
        "rating": numeric_profile(rows, "rating", minimum=0.5, maximum=5),
        "ratings_outside_half_star_steps": sum(number(r["rating"]) is None or not (number(r["rating"]) * 2).is_integer() for r in rows),
        "min_ratings_per_user": min(counts.values()) if counts else None,
        "max_ratings_per_user": max(counts.values()) if counts else None,
        "timestamps": {"invalid": invalid_times, "min_utc": min(dates) if dates else None,
                       "max_utc": max(dates) if dates else None},
    }


def audit_join(movies: list[dict], links: list[dict], ratings: list[dict]) -> dict:
    metadata_counts = Counter(integer(r["id"]) for r in movies if integer(r["id"]) is not None)
    maps = defaultdict(set)
    for row in links:
        key = integer(row["movieId"])
        if key is not None:
            maps[key].add(integer(row["tmdbId"]))
    reasons = Counter()
    matched_movies, matched_tmdb, matched_users = set(), set(), set()
    ratings_to_duplicate = added_rows_if_naive_join = 0
    for row in ratings:
        key = integer(row["movieId"])
        candidates = maps.get(key)
        if not candidates:
            reasons["no_link_for_movieId"] += 1
            continue
        if len(candidates) != 1:
            reasons["ambiguous_link"] += 1
            continue
        tmdb = next(iter(candidates))
        if tmdb is None:
            reasons["missing_or_invalid_tmdbId"] += 1
        elif tmdb not in metadata_counts:
            reasons["tmdbId_not_in_metadata"] += 1
        else:
            reasons["matched_by_id"] += 1
            matched_movies.add(key)
            matched_tmdb.add(tmdb)
            matched_users.add(row["userId"])
            ratings_to_duplicate += metadata_counts[tmdb] > 1
            added_rows_if_naive_join += metadata_counts[tmdb] - 1
    matched = reasons["matched_by_id"]
    return {
        "method": "ratings.movieId -> links.movieId -> links.tmdbId = movies.id; full-width metadata records only, membership only, no materialized join",
        "ratings_total": len(ratings), "matched_rating_records": matched,
        "matched_percent": percent(matched, len(ratings)),
        "unmatched_rating_records": len(ratings) - matched, "breakdown": dict(reasons),
        "matched_unique_movielens_movies": len(matched_movies),
        "matched_unique_tmdb_movies": len(matched_tmdb), "matched_unique_users": len(matched_users),
        "rating_records_targeting_duplicate_metadata_ids": ratings_to_duplicate,
        "extra_rating_rows_a_naive_join_would_create": added_rows_if_naive_join,
        "note": "Compatibilidad potencial por identificador sobre registros de ancho completo; excluye seis registros malformados. No son datos limpios ni una particion de evaluacion."
    }


def render_markdown(report: dict) -> str:
    files, m, r, link = report["files"], report["movies"], report["ratings"], report["join"]
    lines = ["# Informe de validación de datos", "",
             "**Resultado: fuente verificada para el ETL. Esta auditoría no ejecuta la limpieza.**", "",
             f"Auditoría: `{report['generated_at_utc']}`. Fuente: The Movies Dataset, Kaggle, versión 7.", "",
             "## Fuente elegida y motivo", "",
             "Se eligió [The Movies Dataset de Rounak Banik](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset), "
             "fijando `datasetVersionNumber=7`. Se descargaron los metadatos, las calificaciones pequeñas y sus enlaces "
             "de esa misma edición. El archivo completo de 26 millones de calificaciones no es necesario para este arranque.", "",
             "La cabecera real incluye las 12 variables mínimas del plan: `id`, `title`, `overview`, `genres`, "
             "`vote_average`, `vote_count`, `popularity`, `release_date`, `budget`, `revenue`, `runtime` y `poster_path`. "
             "Los metadatos sirven al recomendador, EDA y modelos previstos; las calificaciones individuales "
             "permiten diseñar posteriormente una evaluación Top-K por usuario. Son datos históricos, no un catálogo actualizado a 2026.", "",
             "El plan agrupaba TMDB 5000 y TMDB Movies Dataset como alternativas. Este análisis concreta una sola fuente "
             "y confirma las columnas sobre los archivos descargados. La selección de una versión y sus SHA-256 "
             "evita depender de cambios posteriores del proveedor.", "",
             "Se inspeccionan los originales completos sin descartar registros ni modificar sus bytes. "
             "Los números de registro son posiciones CSV con cabecera (no líneas físicas, porque hay textos multilínea).", "",
             "## 1. Archivos inspeccionados", "",
             "| Archivo | Registros totales | Columnas | Registros irregulares | Bytes |", "|---|---:|---:|---:|---:|"]
    for filename, info in files.items():
        lines.append(f"| `{filename}` | {info['rows']:,} | {info['columns']} | {info['malformed_row_count']} | {info['size_bytes']:,} |")
    lines += ["", "**Alcance de los conteos:** los controles por columna, identidad, fechas y unión usan "
              f"los **{files['movies_metadata.csv']['well_formed_rows_profiled']:,} registros de metadatos con 24 campos**. "
              f"Los **{files['movies_metadata.csv']['malformed_row_count']} registros de ancho irregular** se "
              "conservan íntegros en raw y sus campos se registran aparte en el JSON. No se rellenaron ni repararon.", "",
              "### Registros de ancho irregular", "",
              "| Registro CSV, cabecera = 1 | Campos observados |", "|---|---:|"]
    for irregular in files['movies_metadata.csv']['malformed_csv_records']:
        lines.append(f"| {irregular['csv_record_including_header']} | {irregular['field_count']} |")
    lines += ["", "Los seis registros corresponden a tres películas partidas en pares consecutivos: "
              "Midnight Man (TMDB 82663), Mardock Scramble: The Third Exhaust (122662) y Avalanche Sharks (249260). "
              "Se identifican para revisión posterior; todavía no se unen ni se descartan del original.", "",
              "## 2. Identidad y calidad del catálogo", "",
              "| Comprobación | Resultado |", "|---|---:|",
              f"| IDs TMDB válidos y distintos | {m['unique_valid_ids']:,} |",
              f"| Filas con ID inválido | {m['invalid_id_rows']:,} |",
              f"| IDs que aparecen más de una vez | {m['duplicate_id_values']:,} |",
              f"| Filas adicionales por ID repetido | {m['duplicate_id_rows_beyond_first']:,} |",
              f"| Filas completamente repetidas | {files['movies_metadata.csv']['exact_duplicate_rows_beyond_first']:,} |",
              f"| Sinopsis vacías | {files['movies_metadata.csv']['blank_by_column']['overview']:,} |",
              f"| Carátulas sin ruta | {m['posters']['blank']:,} |",
              f"| Rutas de carátulas con formato anómalo | {m['posters']['malformed_paths']:,} |",
              f"| Fechas vacías | {m['dates']['blank']:,} |",
              f"| Fechas inválidas no vacías | {m['dates']['invalid']:,} |",
              f"| Listas de géneros vacías | {m['genres']['empty_lists']:,} |",
              f"| Géneros no interpretables con análisis seguro | {m['genres']['invalid']:,} |", "",
              "Una ruta de imagen presente no prueba que el recurso siga accesible. No se descargaron carátulas.", "",
              "### Variables numéricas", "",
              "| Variable | Vacíos | No numéricos/no finitos | Fuera de rango | Ceros |",
              "|---|---:|---:|---:|---:|"]
    for field, stats in m["numeric"].items():
        lines.append(f"| `{field}` | {stats['blank']:,} | {stats['invalid_or_nonfinite']:,} | {stats['out_of_range']:,} | {stats['zero']:,} |")
    lines += ["", "Presupuesto, ingresos y duración con valor cero requieren una política explícita en ETL; "
              "no se interpretan automáticamente como importes o duraciones reales. Las celdas vacías y los ceros se cuentan por separado.", "",
              "### Fechas", "",
              f"El rango de fechas interpretables es **{m['dates']['min']} a {m['dates']['max']}**. "
              f"Hay **{m['dates']['after_publisher_description_cutoff_2017_07_31']}** registros con fecha posterior al "
              "31 de julio de 2017, el corte descrito por el publicador. La ficha describe una captura histórica; "
              "el archivo también puede contener estrenos programados o anomalías. Debe revisarse antes de una validación temporal.", "",
              "## 3. Calificaciones y enlaces", "",
              f"Se observaron **{r['unique_users']:,} usuarios anónimos** y **{r['unique_movielens_movies']:,} "
              f"películas con calificaciones**. Hay **{r['duplicate_user_movie_rows_beyond_first']}** "
              "parejas usuario–película adicionales repetidas.", "",
              f"Intervalo de calificaciones: `{r['timestamps']['min_utc']}` a `{r['timestamps']['max_utc']}`. "
              f"Valores fuera de 0.5–5: **{r['rating']['out_of_range']}**. "
              f"Fuera de incrementos de media estrella: **{r['ratings_outside_half_star_steps']}**.", "",
              "`movieId` pertenece a MovieLens; `tmdbId` e `id` pertenecen a TMDB. "
              "`rating` individual (0.5–5) y `vote_average` agregado (0–10) representan cosas distintas.", "",
              "## 4. Compatibilidad potencial de la unión", "",
              f"Se pueden vincular por identificador **{link['matched_rating_records']:,} de "
              f"{link['ratings_total']:,} calificaciones ({link['matched_percent']:.2f}%)**, "
              f"correspondientes a **{link['matched_unique_tmdb_movies']:,} IDs TMDB distintos**. "
              f"Quedan **{link['unmatched_rating_records']:,}** calificaciones sin correspondencia.", "",
              "| Motivo | Calificaciones |", "|---|---:|"]
    for key, value in link["breakdown"].items():
        lines.append(f"| `{key}` | {value:,} |")
    lines += ["", f"Una unión directa antes de resolver los IDs repetidos agregaría "
              f"**{link['extra_rating_rows_a_naive_join_would_create']:,} filas artificiales** a las calificaciones enlazadas. "
              "La ETL debe resolver esos duplicados y validar la cardinalidad de la unión.", "",
              "## 5. Decisiones para el modelado posterior", "",
              "1. Mantener los originales inalterados y generar nuevos archivos en `data/processed/`.",
              "2. Revisar y poner en cuarentena los registros desplazados o con identificadores inválidos; registrar razones.",
              "3. Resolver duplicados por ID con una regla determinista y trazable, nunca solo por título.",
              "4. Normalizar géneros con JSON o `ast.literal_eval`, fechas y tipos; nunca ejecutar `eval`.",
              "5. Tratar faltantes por variable, conservando películas útiles para recomendación aunque falten datos financieros o carátula.",
              "6. Registrar pérdidas al integrar ratings y separar usuarios/tiempo antes de calcular estadísticas que pudieran filtrar información de evaluación.",
              "7. Definir después del EDA el criterio de alta calificación y votos mínimos; todavía no están fijados.", "",
              "## 6. Evidencia y reproducción", "",
              "```powershell", "py -3 scripts/adquirir_datos.py --verify-only", "py -3 scripts/validar_datos.py", "```", "",
              "El JSON de este informe contiene todos los conteos, ejemplos, cabeceras y hashes. "
              "La integridad antes y después de la auditoría fue comprobada. "
              "Los archivos también deben coincidir con los SHA-256 de `data/sources.lock.json`. "
              "No se entrenó un modelo ni se generó `movies_clean.csv` en este análisis.", "",
              "## 7. Referencias y archivos de respaldo", "",
              "- Fuente original: [The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset).",
              "- Formatos e identificadores: [README de GroupLens](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html). "
              "Se consulta para convenciones, no para atribuir a este paquete las dimensiones de la edición actual.",
              "- Uso educativo: [anuncio oficial de GroupLens](https://grouplens.org/blog/new-movielens-datasets-released/).",
              "- Construcción de imágenes: [documentación de TMDB](https://developer.themoviedb.org/docs/image-basics).",
              "- Evidencia local incluida en el repositorio: `data/provenance/manifest.json`, `reports/data_validation.json`, "
              "`docs/diccionario_datos_origen.csv`, `data/processed/schema.json` y `docs/data_sources.md`.", "",
              "Todos los conteos de este informe se calcularon sobre los CSV del paquete. "
              "No son estimaciones tomadas de la descripción del proveedor. Las condiciones originales y la atribución "
              "se conservan para el uso académico del conjunto.", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Raíz del proyecto")
    args = parser.parse_args()
    root = args.root.resolve()
    raw = root / "data" / "raw"
    output = root / "reports"
    try:
        before = {name: digest(raw / name) for name in HEADERS}
        lock = json.loads((root / "data" / "sources.lock.json").read_text(encoding="utf-8"))
        if lock.get("dataset") != "rounakbanik/the-movies-dataset" or lock.get("dataset_version") != 7:
            raise ValueError("El lock no identifica la fuente/version seleccionada")
        expected_hashes = {spec["name"]: spec["sha256"] for spec in lock["files"]}
        if before != expected_hashes:
            raise ValueError("Los hashes raw no coinciden con sources.lock.json. Restaurar originales antes de auditar")
        datasets, files = {}, {}
        for name, expected in HEADERS.items():
            datasets[name], files[name] = read_csv(raw / name, expected)
            if not datasets[name]:
                raise ValueError(f"{name}: archivo sin registros")
        report = {
            "report_version": "1.0", "dataset": "rounakbanik/the-movies-dataset", "dataset_version": 7,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "acquired_validated_for_etl_with_findings", "hashes_match_lock": True, "files": files,
            "movies": audit_movies(datasets["movies_metadata.csv"]),
            "ratings": audit_ratings(datasets["ratings_small.csv"]),
            "links": audit_links(datasets["links_small.csv"]),
            "join": audit_join(datasets["movies_metadata.csv"], datasets["links_small.csv"], datasets["ratings_small.csv"]),
        }
        after = {name: digest(raw / name) for name in HEADERS}
        if before != after:
            raise ValueError("Los originales cambiaron durante la auditoria; resultado no valido")
        report["raw_unchanged"] = True
        output.mkdir(parents=True, exist_ok=True)
        (output / "data_validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        (output / "data_validation.md").write_text(render_markdown(report), encoding="utf-8", newline="\n")
        print("Originales verificados y auditados.")
        for name, info in files.items():
            print(f"  {name}: {info['rows']:,} registros, {info['columns']} columnas")
        print(f"  Ratings vinculables: {report['join']['matched_rating_records']:,} ({report['join']['matched_percent']:.2f}%)")
        print(f"  Informe: {output / 'data_validation.md'}")
        return 0
    except (OSError, ValueError, KeyError, TypeError, csv.Error, UnicodeError) as exc:
        print(f"ERROR: auditoria no completada: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
