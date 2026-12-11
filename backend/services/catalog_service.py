"""
Servicio de catálogo completo de Cine Plus sobre las 45,433 películas limpias
en `data/processed/movies_clean.csv` + estadísticas de `ratings_clean.csv`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

import numpy as np
import pandas as pd

from backend.services.mock_data import ALL_GENRES, MOCK_MOVIES

_ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR = _ROOT / "data" / "processed"
_ADDON_PATH = _ROOT / "data" / "modern_catalog_addon.json"
_TMDB_IMG_BASE = "https://image.tmdb.org/t/p/w500"

_CATALOG_DF: Optional[pd.DataFrame] = None
_CATALOG_GENRES: List[str] = []
_TMDB_TO_IMDB: Dict[int, str] = {}


def _parse_genres(value: Any) -> List[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)) or value == "":
        return []
    if isinstance(value, list):
        return [str(g).strip() for g in value if str(g).strip()]
    text = str(value).strip()
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [
                    str(g["name"]).strip() if isinstance(g, dict) else str(g).strip()
                    for g in parsed
                    if g
                ]
        except json.JSONDecodeError:
            pass
    sep = "|" if "|" in text else ","
    return [g.strip() for g in text.split(sep) if g.strip()]


def _resolve_initial_poster(row: pd.Series) -> Optional[str]:
    url = row.get("poster_url")
    if pd.notna(url) and str(url).strip().startswith(("http://", "https://")):
        return str(url).strip()
    path = row.get("poster_path")
    if pd.notna(path) and str(path).strip():
        clean = str(path).strip()
        if clean.startswith(("http://", "https://")):
            return clean
        return f"{_TMDB_IMG_BASE}{clean if clean.startswith('/') else '/' + clean}"
    return None


def _build_catalog_df() -> pd.DataFrame:
    movies_csv = _DATA_DIR / "movies_clean.csv"
    ratings_csv = _DATA_DIR / "ratings_clean.csv"

    if not movies_csv.exists():
        rows = []
        for m in MOCK_MOVIES:
            rows.append(
                {
                    "movieId": int(m["movieId"]),
                    "tmdbId": int(m.get("tmdbId") or m["movieId"]),
                    "title": str(m["title"]),
                    "title_lower": str(m["title"]).lower(),
                    "year": int(m["year"]),
                    "year_str": str(m["year"]),
                    "genres": list(m["genres"]),
                    "avg_rating": float(m["avg_rating"]),
                    "vote_count": int(m["vote_count"]),
                    "popularity_score": float(m["vote_count"]),
                    "imdbId": None,
                    "has_poster": bool(m.get("poster_url")),
                    "poster_url": m.get("poster_url"),
                    "synopsis": m.get("synopsis"),
                }
            )
        return pd.DataFrame(rows)

    movies = pd.read_csv(movies_csv, low_memory=False)
    if ratings_csv.exists():
        ratings = pd.read_csv(ratings_csv, usecols=["movielens_movie_id", "tmdb_id", "rating"])
        ml_stats = (
            ratings.groupby("tmdb_id", as_index=False)
            .agg(
                ml_movie_id=("movielens_movie_id", "first"),
                ml_avg_rating=("rating", "mean"),
                ml_vote_count=("rating", "count"),
            )
        )
        merged = movies.merge(ml_stats, left_on="id", right_on="tmdb_id", how="left")
    else:
        merged = movies.copy()
        merged["ml_movie_id"] = np.nan
        merged["ml_avg_rating"] = np.nan
        merged["ml_vote_count"] = np.nan

    merged = merged.drop_duplicates(subset=["id"]).reset_index(drop=True)

    tmdb_ids = pd.to_numeric(merged["id"], errors="coerce").fillna(0).astype(int)
    ml_ids = pd.to_numeric(merged["ml_movie_id"], errors="coerce")
    movie_ids = np.where(ml_ids.notna(), ml_ids.fillna(0).astype(int), 10_000_000 + tmdb_ids)

    titles = merged["title"].fillna("Sin título").astype(str)
    years = (
        pd.to_numeric(merged.get("release_year"), errors="coerce")
        .fillna(2000)
        .clip(1900, 2030)
        .astype(int)
    )

    tmdb_avg_scaled = (pd.to_numeric(merged.get("vote_average"), errors="coerce").fillna(0.0) / 2.0).clip(0.0, 5.0)
    ml_avg = pd.to_numeric(merged["ml_avg_rating"], errors="coerce")
    avg_ratings = np.where(ml_avg.notna(), ml_avg.clip(0.0, 5.0), tmdb_avg_scaled).round(2)

    tmdb_votes = pd.to_numeric(merged.get("vote_count"), errors="coerce").fillna(0).clip(lower=0).astype(int)
    ml_votes = pd.to_numeric(merged["ml_vote_count"], errors="coerce")
    vote_counts = np.maximum(tmdb_votes, ml_votes.fillna(0).astype(int))

    pop_raw = pd.to_numeric(merged.get("popularity"), errors="coerce").fillna(0.0)
    popularity_score = (vote_counts.astype(float) + pop_raw.astype(float) * 2.0).round(4)

    genres_list = merged["genres"].apply(_parse_genres)
    posters = merged.apply(_resolve_initial_poster, axis=1)
    raw_imdb = merged.get("imdb_id", pd.Series(None, index=merged.index))
    imdb_ids = raw_imdb.apply(
        lambda v: str(v).strip() if pd.notna(v) and str(v).strip().startswith("tt") else None
    )
    has_poster = posters.notna() | imdb_ids.notna()
    synopses = merged["overview"].where(merged["overview"].notna() & (merged["overview"].astype(str).str.strip() != ""), None)

    _TMDB_TO_IMDB.clear()
    for tid, iid in zip(tmdb_ids, imdb_ids):
        if tid and iid:
            _TMDB_TO_IMDB[int(tid)] = iid

    base_df = pd.DataFrame(
        {
            "movieId": movie_ids.astype(int),
            "tmdbId": tmdb_ids.astype(int),
            "imdbId": imdb_ids,
            "has_poster": has_poster.astype(bool),
            "title": titles,
            "title_lower": titles.str.lower(),
            "year": years,
            "year_str": years.astype(str),
            "genres": genres_list,
            "avg_rating": avg_ratings.astype(float),
            "vote_count": vote_counts.astype(int),
            "popularity_score": popularity_score,
            "poster_url": posters,
            "synopsis": synopses,
        }
    )

    if _ADDON_PATH.exists():
        try:
            with open(_ADDON_PATH, "r", encoding="utf-8") as fh:
                addon_items = json.load(fh)
            if isinstance(addon_items, list) and addon_items:
                existing_keys = set(zip(base_df["title_lower"], base_df["year"]))
                addon_rows = []
                for item in addon_items:
                    title = str(item.get("title") or "").strip()
                    year = int(item.get("year") or 2022)
                    if not title or (title.lower(), year) in existing_keys:
                        continue
                    existing_keys.add((title.lower(), year))
                    mid = int(item["movieId"])
                    tid = int(item.get("tmdbId") or (9_000_000 + (mid % 1_000_000)))
                    iid = str(item.get("imdbId") or "").strip() or None
                    if tid and iid:
                        _TMDB_TO_IMDB[tid] = iid
                    votes = int(item.get("vote_count") or 5000)
                    addon_rows.append(
                        {
                            "movieId": mid,
                            "tmdbId": tid,
                            "imdbId": iid,
                            "has_poster": bool(iid or item.get("poster_url")),
                            "title": title,
                            "title_lower": title.lower(),
                            "year": year,
                            "year_str": str(year),
                            "genres": _parse_genres(item.get("genres")),
                            "avg_rating": round(float(item.get("avg_rating") or 4.0), 2),
                            "vote_count": votes,
                            "popularity_score": float(votes) + 300.0,
                            "poster_url": item.get("poster_url"),
                            "synopsis": item.get("synopsis"),
                        }
                    )
                if addon_rows:
                    base_df = pd.concat([base_df, pd.DataFrame(addon_rows)], ignore_index=True)
        except Exception:
            pass

    return base_df


def get_catalog_dataframe() -> pd.DataFrame:
    return _get_catalog_df()


def get_imdb_id_by_tmdb(tmdb_id: Optional[int]) -> Optional[str]:
    if not tmdb_id:
        return None
    _get_catalog_df()
    return _TMDB_TO_IMDB.get(int(tmdb_id))


def _get_catalog_df() -> pd.DataFrame:
    global _CATALOG_DF, _CATALOG_GENRES
    if _CATALOG_DF is None:
        df = _build_catalog_df()
        _CATALOG_DF = df
        genres_set = {g for gs in df["genres"] for g in gs}
        _CATALOG_GENRES = sorted(genres_set) if genres_set else list(ALL_GENRES)
    return _CATALOG_DF


def get_full_catalog_count() -> int:
    return int(len(_get_catalog_df()))


def get_full_catalog_genres() -> List[str]:
    _get_catalog_df()
    return list(_CATALOG_GENRES)


def query_catalog(
    q: Optional[str] = None,
    genre: Optional[str] = None,
    sort: str = "popular_desc",
    watch_filter: str = "all",
    watched_ids: Optional[Iterable[int]] = None,
    page: int = 1,
    page_size: int = 30,
) -> Dict[str, Any]:
    df = _get_catalog_df()
    total_catalog = int(len(df))
    mask = pd.Series(True, index=df.index)

    if q and q.strip():
        needle = q.strip().lower()
        mask &= df["title_lower"].str.contains(needle, regex=False) | df["year_str"].str.contains(needle, regex=False)

    if genre and genre != "Todos":
        mask &= df["genres"].apply(lambda gs: genre in gs)

    watched_set: Set[int] = {int(x) for x in watched_ids} if watched_ids else set()
    if watch_filter == "watched":
        mask &= df["movieId"].isin(watched_set)
    elif watch_filter == "unwatched" and watched_set:
        mask &= ~df["movieId"].isin(watched_set)

    filtered = df[mask]

    if sort == "rating_desc":
        # Prioriza títulos con al menos 1 voto y con carátula disponible
        rated = filtered[filtered["vote_count"] > 0]
        target = rated if not rated.empty else filtered
        ordered = target.sort_values(["has_poster", "avg_rating", "vote_count"], ascending=[False, False, False])
    elif sort == "rating_asc":
        rated = filtered[filtered["vote_count"] > 0]
        target = rated if not rated.empty else filtered
        ordered = target.sort_values(["avg_rating", "title_lower"], ascending=[True, True])
    elif sort == "alpha_asc":
        ordered = filtered.sort_values(["title_lower", "year"], ascending=[True, False])
    elif sort == "alpha_desc":
        ordered = filtered.sort_values(["title_lower", "year"], ascending=[False, False])
    elif sort == "year_desc":
        ordered = filtered.sort_values(["year", "popularity_score"], ascending=[False, False])
    else:  # popular_desc
        ordered = filtered.sort_values(["has_poster", "popularity_score", "avg_rating"], ascending=[False, False, False])

    filtered_total = int(len(ordered))
    total_pages = max(1, math.ceil(filtered_total / page_size))
    safe_page = min(max(1, page), total_pages)
    offset = (safe_page - 1) * page_size
    page_slice = ordered.iloc[offset : offset + page_size]

    movies: List[Dict[str, Any]] = []
    for _, row in page_slice.iterrows():
        movies.append(
            {
                "movieId": int(row["movieId"]),
                "tmdbId": int(row["tmdbId"]),
                "imdbId": row["imdbId"] if pd.notna(row["imdbId"]) and row["imdbId"] else None,
                "title": str(row["title"]),
                "year": int(row["year"]),
                "genres": list(row["genres"]),
                "avg_rating": round(float(row["avg_rating"]), 2),
                "vote_count": int(row["vote_count"]),
                "poster_url": row["poster_url"] if pd.notna(row["poster_url"]) else None,
                "synopsis": str(row["synopsis"]) if pd.notna(row["synopsis"]) and row["synopsis"] else None,
            }
        )

    return {
        "total_catalog": total_catalog,
        "filtered_total": filtered_total,
        "page": safe_page,
        "page_size": page_size,
        "total_pages": total_pages,
        "genres": get_full_catalog_genres(),
        "movies": movies,
    }
