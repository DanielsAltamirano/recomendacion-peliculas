"""
Adaptador de integración para el Motor de Recomendación y Modelo ML (Entregable 2 - Juan Manuel).

Auto-detecta `src/models/ml_recommender.py` cuando Juan Manuel haga merge desde `juanma`.
Mientras tanto, ejecuta un recomendador funcional real sobre el catálogo semilla (similitud
coseno de géneros + ranking ponderado + predictor heurístico) para pruebas completas de UI.
"""
import math
from typing import List, Dict, Any, Optional
from backend.services.catalog_service import get_full_catalog_genres
from backend.services.recommender_engine import (
    get_recommender_count,
    search_catalog_movies,
    recommend_modern_movies,
)
from backend.services.mock_data import (
    MOCK_MOVIES,
    ALL_GENRES,
    get_mock_evaluation_metrics,
)

_REAL_ML = None
try:
    from src.models import ml_recommender as _ml_mod  # type: ignore
    if hasattr(_ml_mod, "get_recommendations") and hasattr(_ml_mod, "get_evaluation_metrics"):
        _REAL_ML = _ml_mod
except Exception:
    _REAL_ML = None


def is_ml_connected() -> bool:
    return _REAL_ML is not None


def get_catalog_count() -> int:
    try:
        return get_recommender_count()
    except Exception:
        if _REAL_ML is not None and hasattr(_REAL_ML, "_get_engine"):
            try:
                return int(len(_REAL_ML._get_engine().df))
            except Exception:
                pass
    return len(MOCK_MOVIES)


def _cosine_similarity_genres(g1: List[str], g2: List[str]) -> float:
    s1, s2 = set(g1), set(g2)
    if not s1 or not s2:
        return 0.0
    inter = len(s1.intersection(s2))
    return inter / math.sqrt(len(s1) * len(s2))


def list_catalog(query: Optional[str] = None, genre: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
    try:
        return search_catalog_movies(query=query, genre=genre, limit=limit)
    except Exception:
        if _REAL_ML is not None and hasattr(_REAL_ML, "get_catalog"):
            return _REAL_ML.get_catalog(query=query, genre=genre, limit=limit)

    items = MOCK_MOVIES
    if query:
        q = query.strip().lower()
        items = [m for m in items if q in m["title"].lower() or str(m["year"]) in q]
    if genre and genre != "Todos":
        items = [m for m in items if genre in m["genres"]]
    return [dict(m) for m in items[:limit]]


def list_genres() -> List[str]:
    try:
        genres = get_full_catalog_genres()
        if genres:
            return genres
    except Exception:
        pass
    if _REAL_ML is not None and hasattr(_REAL_ML, "get_genres"):
        return _REAL_ML.get_genres()
    return ALL_GENRES


def recommend_movies(
    movie_id: Optional[int],
    favorite_genres: List[str],
    strategy: str = "knn_cosine",
    top_k: int = 10,
    era_preference: str = "auto",
    liked_movie_ids: Optional[List[int]] = None,
    disliked_movie_ids: Optional[List[int]] = None,
    exclude_movie_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    try:
        return recommend_modern_movies(
            movie_id=movie_id,
            favorite_genres=favorite_genres,
            strategy=strategy,
            top_k=top_k,
            era_preference=era_preference,
            liked_movie_ids=liked_movie_ids,
            disliked_movie_ids=disliked_movie_ids,
            exclude_movie_ids=exclude_movie_ids,
        )
    except Exception:
        if _REAL_ML is not None:
            res = _REAL_ML.get_recommendations(
                movie_id=movie_id,
                genres=favorite_genres,
                strategy=strategy,
                top_k=top_k,
            )
            res["source_mode"] = "real_model"
            return res

    strategy_map = {
        "knn_cosine": "KNN con Similitud Coseno (Personalizado)",
        "content": "Filtrado Basado en Contenido (Géneros)",
        "baseline": "Baseline de Popularidad (Referencia)",
    }
    strategy_label = strategy_map.get(strategy, strategy_map["knn_cosine"])

    seed_movie = next((dict(m) for m in MOCK_MOVIES if m["movieId"] == movie_id), None) if movie_id else None
    target_genres = list(favorite_genres)
    if seed_movie and not target_genres:
        target_genres = list(seed_movie["genres"])
    elif seed_movie and target_genres:
        target_genres = list(dict.fromkeys(seed_movie["genres"] + target_genres))

    scored = []
    for m in MOCK_MOVIES:
        if seed_movie and m["movieId"] == seed_movie["movieId"]:
            continue

        item = dict(m)
        pop_norm = min(1.0, item["vote_count"] / 330.0)
        rating_norm = item["avg_rating"] / 5.0

        if strategy == "baseline":
            # Fórmula ponderada estilo IMDb / Popularidad
            score = round(0.55 * rating_norm + 0.45 * pop_norm, 4)
            reason = f"Alta popularidad global ({item['vote_count']} reseñas) y rating promedio de {item['avg_rating']:.2f}★."
        else:
            sim = _cosine_similarity_genres(target_genres, item["genres"]) if target_genres else 0.55
            if strategy == "content":
                score = round(min(0.99, 0.78 * sim + 0.22 * rating_norm), 4)
                shared = set(target_genres).intersection(item["genres"])
                shared_txt = ", ".join(sorted(shared)) if shared else "perfil general"
                reason = f"Coincidencia directa de contenido en géneros: {shared_txt}."
            else:
                # KNN Similitud Coseno híbrida (contenido + proximidad de rating/era)
                year_prox = 1.0 - min(1.0, abs(item["year"] - (seed_movie["year"] if seed_movie else 2004)) / 40.0)
                score = round(min(0.99, 0.62 * sim + 0.26 * rating_norm + 0.12 * year_prox), 4)
                if seed_movie:
                    reason = f"Vecino cercano (coseno={sim:.2f}) respecto a '{seed_movie['title']}' por patrones de género y calificación."
                else:
                    reason = f"Vecino cercano (coseno={sim:.2f}) alineado con tus géneros seleccionados y alta consistencia de usuarios."

        item["similarity_score"] = max(0.35, min(0.99, score))
        item["predicted_rating"] = round(min(5.0, max(2.8, item["avg_rating"] + (score - 0.70) * 0.35)), 2)
        item["prob_like"] = round(min(0.97, max(0.45, 0.40 + score * 0.56)), 3)
        item["reason"] = reason
        scored.append(item)

    scored.sort(key=lambda x: (x["similarity_score"], x["avg_rating"]), reverse=True)
    top_items = scored[:top_k]

    coverage = 0.14 if strategy == "baseline" else (0.58 if strategy == "content" else 0.72)

    return {
        "strategy": strategy,
        "strategy_label": strategy_label,
        "source_mode": "mock_demo",
        "seed_movie": seed_movie,
        "applied_genres": target_genres,
        "recommendations": top_items,
        "catalog_coverage": coverage,
    }


def get_evaluation() -> Dict[str, Any]:
    if _REAL_ML is not None:
        data = _REAL_ML.get_evaluation_metrics()
        data["source_mode"] = "real_model"
        return data
    return get_mock_evaluation_metrics()


def predict_outcome(genre: str, year: int, vote_count: int, avg_genre_rating: float) -> Dict[str, Any]:
    if _REAL_ML is not None and hasattr(_REAL_ML, "predict_movie_outcome"):
        res = _REAL_ML.predict_movie_outcome(
            genre=genre,
            year=year,
            vote_count=vote_count,
            prior_rating=avg_genre_rating,
        )
        res["source_mode"] = "real_model"
        return res

    # Simulación de Regresión Lineal Múltiple + Reglas de Árbol de Decisión
    genre_bonus = {
        "Drama": 0.14, "Crime": 0.16, "War": 0.15, "Documentary": 0.12,
        "Animation": 0.10, "Sci-Fi": 0.06, "Mystery": 0.08, "Thriller": 0.04,
        "Action": 0.02, "Adventure": 0.03, "Comedy": -0.04, "Horror": -0.14
    }.get(genre, 0.0)

    log_votes = math.log10(max(1, vote_count))
    year_adj = 0.08 if year <= 2005 else 0.02
    pred_rating = round(min(4.95, max(1.80, 0.68 * avg_genre_rating + 0.34 * log_votes + genre_bonus + year_adj + 0.35)), 2)

    is_success = pred_rating >= 3.85
    prob_success = round(min(0.96, max(0.12, 1 / (1 + math.exp(-(pred_rating - 3.75) * 3.2)))), 3)

    rules = [
        f"Nodo Raíz: vote_count ({vote_count}) {'≥ 50 (Alta tracción)' if vote_count >= 50 else '< 50 (Nicho / Cold Start)'}",
        f"Nivel 2: avg_genre_rating ({avg_genre_rating:.2f}) {'≥ 3.60' if avg_genre_rating >= 3.60 else '< 3.60'}",
        f"Nivel 3: género = {genre} & año = {year}",
        f"Hoja Final → Clase: {'Éxito / Recomendada (≥ 4.0★)' if is_success else 'Desempeño Estándar (< 4.0★)'}"
    ]

    return {
        "source_mode": "mock_demo",
        "predicted_rating": pred_rating,
        "predicted_class": "Éxito / Altamente Recomendada" if is_success else "Calificación Estándar",
        "class_probability": prob_success if is_success else round(1 - prob_success, 3),
        "confidence_interval": [round(max(0.5, pred_rating - 0.32), 2), round(min(5.0, pred_rating + 0.32), 2)],
        "decision_rule_path": rules,
        "model_used": "Ensamble: Regresión Lineal + Árbol de Decisión (Demo)"
    }
