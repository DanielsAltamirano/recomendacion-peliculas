"""Limpieza trazable de los vínculos y las calificaciones MovieLens.

La función pública no escribe archivos ni modifica sus DataFrames de entrada.
Conserva la escala individual 0.5–5 y no calcula agregados, etiquetas o splits.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation

import pandas as pd


RATING_RAW_COLUMNS = ["userId", "movieId", "rating", "timestamp"]
LINK_RAW_COLUMNS = ["movieId", "imdbId", "tmdbId"]
RATING_COLUMNS = ["user_id", "movielens_movie_id", "tmdb_id", "rating", "timestamp", "source_record"]
LINK_COLUMNS = ["movielens_movie_id", "imdb_id", "tmdb_id", "source_record"]
MAX_INT64 = 2**63 - 1
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _text(value) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value)


def _integer(value, *, allow_zero: bool = False) -> int | None:
    text = _text(value).strip()
    if not re.fullmatch(r"[0-9]+", text):
        return None
    result = int(text)
    return result if (0 if allow_zero else 1) <= result <= MAX_INT64 else None


def _rating(value) -> float | None:
    try:
        parsed = Decimal(_text(value).strip())
        if not parsed.is_finite() or not Decimal("0.5") <= parsed <= Decimal("5"):
            return None
        if parsed * 2 != (parsed * 2).to_integral_value():
            return None
        return float(parsed)
    except (InvalidOperation, ValueError):
        return None


def _timestamp(value) -> int | None:
    parsed = _integer(value, allow_zero=True)
    if parsed is None:
        return None
    try:
        EPOCH + timedelta(seconds=parsed)
    except (OverflowError, ValueError):
        return None
    return parsed


def _records(frame: pd.DataFrame, raw_columns: list[str], label: str) -> list[dict]:
    if not frame.columns.is_unique:
        raise ValueError(f"{label}: nombres de columnas duplicados")
    missing = set(raw_columns + ["_source_record"]) - set(frame.columns)
    if missing:
        raise ValueError(f"{label}: faltan columnas {sorted(missing)}")
    records = frame[raw_columns + ["_source_record"]].to_dict("records")
    seen = set()
    for record in records:
        source = _integer(record["_source_record"])
        if source is None or source < 2 or source in seen:
            raise ValueError(f"{label}: _source_record debe ser entero único >= 2")
        record["_source_record"] = source
        seen.add(source)
    return records


def _rejection(record: dict, raw_columns: list[str], reason: str,
               kept_source_record: int | None = None) -> dict:
    return {**{field: record[field] for field in raw_columns},
            "source_record": record["_source_record"], "reason": reason,
            "kept_source_record": kept_source_record}


def _rejected_frame(records: list[dict], raw_columns: list[str]) -> pd.DataFrame:
    columns = raw_columns + ["source_record", "reason", "kept_source_record"]
    frame = pd.DataFrame(records, columns=columns)
    frame["source_record"] = frame["source_record"].astype("int64")
    frame["kept_source_record"] = frame["kept_source_record"].astype("Int64")
    return frame.sort_values("source_record", kind="mergesort").reset_index(drop=True)


def _clean_links_frame(records: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(records, columns=LINK_COLUMNS)
    for column in ["movielens_movie_id", "tmdb_id", "source_record"]:
        frame[column] = frame[column].astype("int64")
    frame["imdb_id"] = frame["imdb_id"].astype("string")
    return frame.sort_values("movielens_movie_id", kind="mergesort").reset_index(drop=True)


def clean_interactions(ratings_raw: pd.DataFrame, links_raw: pd.DataFrame,
                       valid_movie_ids: set[int]) -> dict:
    """Devuelve ratings_clean, links_clean, rechazos de ambos y summary.

    Los campos de entrada son texto original y una columna ``_source_record``
    con el ordinal CSV de origen (cabecera=1). Todo registro de entrada queda
    en una salida limpia o en una salida de rechazo, conservando sus valores.

    Política de links: un movieId con correspondencias distintas se pone
    completo en cuarentena. Si las correspondencias son equivalentes, se
    conserva el registro con menor ordinal. IMDb es auxiliar: se conserva
    como texto y puede estar vacío; nunca se transforma a entero.

    Política de ratings: primero se validan valores; entre valoraciones válidas
    de la misma pareja usuario/movieId se conserva la de timestamp mayor,
    desempatando por menor ordinal. Después se resuelve el enlace al catálogo
    con una unión validada muchos-a-uno. No se convierten ausencias en ceros.
    """
    rating_records = _records(ratings_raw, RATING_RAW_COLUMNS, "ratings")
    link_records = _records(links_raw, LINK_RAW_COLUMNS, "links")
    if any(isinstance(value, bool) or _integer(value) is None for value in valid_movie_ids):
        raise ValueError("valid_movie_ids debe contener identificadores TMDB enteros positivos")
    catalog_ids = {int(value) for value in valid_movie_ids}

    rejected_links = []
    links_by_movie = defaultdict(list)
    for record in link_records:
        movie_id = _integer(record["movieId"])
        if movie_id is None:
            rejected_links.append(_rejection(record, LINK_RAW_COLUMNS, "invalid_movieId"))
        else:
            links_by_movie[movie_id].append(record)

    accepted_links, unavailable = [], {}
    for movie_id, group in sorted(links_by_movie.items()):
        signatures = set()
        for record in group:
            tmdb_id = _integer(record["tmdbId"])
            tmdb_signature = ("valid", tmdb_id) if tmdb_id is not None else ("invalid", _text(record["tmdbId"]).strip())
            signatures.add((tmdb_signature, _text(record["imdbId"]).strip()))
        if len(signatures) != 1:
            reason = "conflicting_movieId_mapping"
            unavailable[movie_id] = reason
            rejected_links.extend(_rejection(record, LINK_RAW_COLUMNS, reason) for record in group)
            continue
        group = sorted(group, key=lambda record: record["_source_record"])
        chosen = group[0]
        raw_tmdb = _text(chosen["tmdbId"]).strip()
        tmdb_id = _integer(raw_tmdb)
        reason = None
        if not raw_tmdb:
            reason = "missing_tmdbId"
        elif tmdb_id is None:
            reason = "invalid_tmdbId"
        elif tmdb_id not in catalog_ids:
            reason = "tmdbId_not_in_catalog"
        if reason is not None:
            unavailable[movie_id] = reason
            rejected_links.extend(_rejection(record, LINK_RAW_COLUMNS, reason) for record in group)
            continue
        accepted_links.append({"movielens_movie_id": movie_id,
                               "imdb_id": _text(chosen["imdbId"]).strip(),
                               "tmdb_id": tmdb_id,
                               "source_record": chosen["_source_record"]})
        for record in group[1:]:
            rejected_links.append(_rejection(record, LINK_RAW_COLUMNS, "duplicate_link_equivalent",
                                               chosen["_source_record"]))
    links_clean = _clean_links_frame(accepted_links)

    accepted_ratings, rejected_ratings = [], []
    raw_by_source = {record["_source_record"]: record for record in rating_records}
    for record in rating_records:
        user_id = _integer(record["userId"])
        movie_id = _integer(record["movieId"])
        rating = _rating(record["rating"])
        timestamp = _timestamp(record["timestamp"])
        reason = None
        if user_id is None:
            reason = "invalid_userId"
        elif movie_id is None:
            reason = "invalid_movieId"
        elif rating is None:
            reason = "invalid_rating"
        elif timestamp is None:
            reason = "invalid_timestamp"
        if reason is not None:
            rejected_ratings.append(_rejection(record, RATING_RAW_COLUMNS, reason))
            continue
        accepted_ratings.append({"user_id": user_id, "movielens_movie_id": movie_id,
                                 "rating": rating, "timestamp": timestamp,
                                 "source_record": record["_source_record"]})
    candidates = pd.DataFrame(accepted_ratings, columns=["user_id", "movielens_movie_id", "rating", "timestamp", "source_record"])
    for column in ["user_id", "movielens_movie_id", "timestamp", "source_record"]:
        candidates[column] = candidates[column].astype("int64")
    candidates["rating"] = candidates["rating"].astype("float64")
    candidates = candidates.sort_values(["user_id", "movielens_movie_id", "timestamp", "source_record"],
                                        ascending=[True, True, False, True], kind="mergesort")
    duplicate_mask = candidates.duplicated(["user_id", "movielens_movie_id"], keep="first")
    selected = candidates.loc[~duplicate_mask].copy()
    chosen_sources = {(int(row.user_id), int(row.movielens_movie_id)): int(row.source_record)
                      for row in selected.itertuples(index=False)}
    for row in candidates.loc[duplicate_mask].itertuples(index=False):
        source = int(row.source_record)
        chosen = chosen_sources[(int(row.user_id), int(row.movielens_movie_id))]
        rejected_ratings.append(_rejection(raw_by_source[source], RATING_RAW_COLUMNS,
                                            "duplicate_user_movie_superseded", chosen))

    join_links = links_clean[["movielens_movie_id", "tmdb_id"]].astype({"tmdb_id": "Int64"})
    merged = selected.merge(join_links,
                            on="movielens_movie_id", how="left", validate="many_to_one",
                            indicator=True, sort=False)
    if len(merged) != len(selected):
        raise AssertionError("La unión cambió la cardinalidad de las valoraciones")
    for row in merged.loc[merged["_merge"] != "both"].itertuples(index=False):
        reason = unavailable.get(int(row.movielens_movie_id), "no_link_for_movieId")
        rejected_ratings.append(_rejection(raw_by_source[int(row.source_record)], RATING_RAW_COLUMNS, reason))
    ratings_clean = merged.loc[merged["_merge"] == "both", RATING_COLUMNS].copy()
    for column in ["user_id", "movielens_movie_id", "tmdb_id", "timestamp", "source_record"]:
        ratings_clean[column] = ratings_clean[column].astype("int64")
    ratings_clean["rating"] = ratings_clean["rating"].astype("float64")
    ratings_clean = ratings_clean.sort_values(["user_id", "movielens_movie_id"], kind="mergesort").reset_index(drop=True)
    rejected_ratings_frame = _rejected_frame(rejected_ratings, RATING_RAW_COLUMNS)
    rejected_links_frame = _rejected_frame(rejected_links, LINK_RAW_COLUMNS)

    if len(rating_records) != len(ratings_clean) + len(rejected_ratings_frame):
        raise AssertionError("Las calificaciones de entrada no concilian con salidas y rechazos")
    if len(link_records) != len(links_clean) + len(rejected_links_frame):
        raise AssertionError("Los vínculos de entrada no concilian con salidas y rechazos")
    if ratings_clean.duplicated(["user_id", "movielens_movie_id"]).any() or links_clean["movielens_movie_id"].duplicated().any():
        raise AssertionError("La salida contiene claves que debían ser únicas")
    if not set(ratings_clean["tmdb_id"]).issubset(catalog_ids):
        raise AssertionError("La salida contiene una referencia TMDB inexistente")

    summary = {
        "ratings_input_rows": len(rating_records),
        "ratings_clean_rows": len(ratings_clean),
        "ratings_rejected_rows": len(rejected_ratings_frame),
        "ratings_rejected_by_reason": dict(sorted(Counter(record["reason"] for record in rejected_ratings).items())),
        "links_input_rows": len(link_records), "links_clean_rows": len(links_clean),
        "links_rejected_rows": len(rejected_links_frame),
        "links_rejected_by_reason": dict(sorted(Counter(record["reason"] for record in rejected_links).items())),
        "users_clean": int(ratings_clean["user_id"].nunique()),
        "movielens_movies_with_ratings": int(ratings_clean["movielens_movie_id"].nunique()),
        "tmdb_movies_with_ratings": int(ratings_clean["tmdb_id"].nunique()),
        "rating_min": float(ratings_clean["rating"].min()) if len(ratings_clean) else None,
        "rating_max": float(ratings_clean["rating"].max()) if len(ratings_clean) else None,
        "timestamp_min_utc": (EPOCH + timedelta(seconds=int(ratings_clean["timestamp"].min()))).isoformat() if len(ratings_clean) else None,
        "timestamp_max_utc": (EPOCH + timedelta(seconds=int(ratings_clean["timestamp"].max()))).isoformat() if len(ratings_clean) else None,
        "duplicate_user_tmdb_pairs_extra_rows": int(ratings_clean.duplicated(["user_id", "tmdb_id"]).sum()),
        "join_validation": "many_to_one",
        "join_left_rows": len(selected), "join_result_rows_before_unmatched_rejection": len(merged),
        "retained_percent": round(100 * len(ratings_clean) / len(rating_records), 4) if rating_records else None,
        "rating_deduplication_rule": "valid values first; latest timestamp, then lowest source_record per (user_id, movielens_movie_id)",
        "link_deduplication_rule": "conflicting mappings are quarantined; equivalent mappings retain lowest source_record",
        "notes": "No aggregate ratings, target labels, relevance thresholds or train/test partition are generated. Unobserved ratings are not replaced by zero.",
    }
    return {"ratings_clean": ratings_clean, "links_clean": links_clean,
            "rejected_ratings": rejected_ratings_frame, "rejected_links": rejected_links_frame,
            "summary": summary}
