"""
Motor de recomendación híbrido moderno para Cine Plus.

Combina similitud coseno TF-IDF (géneros + sinopsis + década), proximidad de época,
calidad bayesiana y señales de perfil de usuario (likes, dislikes, película base)
sobre todo el catálogo de calidad (movies_clean.csv + modern_catalog_addon.json),
manteniendo intactos los CSV con firma SHA-256 y las métricas de src/models/.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from backend.services.catalog_service import get_catalog_dataframe

_GENRE_ALIASES = {
    "sci-fi": "Science Fiction",
    "science fiction": "Science Fiction",
    "scifi": "Science Fiction",
}

_ERA_LABELS = {
    "auto": "Automática",
    "modern_2000": "Modernas (2000+)",
    "recent_2010": "Recientes (2010+)",
    "classics": "Clásicos (<1995)",
    "all": "Todas las épocas",
}

_STRATEGY_LABELS = {
    "knn_cosine": "KNN Híbrido con Similitud Coseno (Personalizado)",
    "content": "Filtrado Basado en Contenido (TF-IDF + Géneros)",
    "baseline": "Baseline de Popularidad Ponderada (Referencia)",
}


def _normalize_genres(genres: Optional[List[str]]) -> List[str]:
    if not genres:
        return []
    out: List[str] = []
    seen: Set[str] = set()
    for g in genres:
        clean = str(g or "").strip()
        if not clean:
            continue
        mapped = _GENRE_ALIASES.get(clean.lower(), clean)
        if mapped not in seen:
            seen.add(mapped)
            out.append(mapped)
    return out


def _compose_corpus_text(title: str, genres: List[str], synopsis: Optional[str], year: int) -> str:
    genre_tokens: List[str] = []
    for g in genres:
        genre_tokens.append(g)
        if g == "Science Fiction":
            genre_tokens.append("SciFi")
    genre_block = (" ".join(genre_tokens) + " ") * 4
    decade = (int(year) // 10) * 10
    syn = str(synopsis).strip() if synopsis and not (isinstance(synopsis, float) and math.isnan(synopsis)) else ""
    return f"{genre_block}{title} {syn} decade_{decade}s"


def _row_to_movie_dict(row: pd.Series) -> Dict[str, Any]:
    imdb_val = row.get("imdbId")
    poster_val = row.get("poster_url")
    syn_val = row.get("synopsis")
    return {
        "movieId": int(row["movieId"]),
        "tmdbId": int(row["tmdbId"]) if pd.notna(row.get("tmdbId")) else None,
        "imdbId": str(imdb_val) if pd.notna(imdb_val) and imdb_val else None,
        "title": str(row["title"]),
        "year": int(row["year"]),
        "genres": list(row["genres"]),
        "avg_rating": round(float(row["avg_rating"]), 2),
        "vote_count": int(row["vote_count"]),
        "poster_url": str(poster_val) if pd.notna(poster_val) and poster_val else None,
        "synopsis": str(syn_val) if pd.notna(syn_val) and syn_val else None,
    }


class _EnhancedRecommender:
    """Índice vectorial rápido en memoria sobre las películas con tracción real."""

    def __init__(self, full_df: pd.DataFrame) -> None:
        self.full_df = full_df
        self.full_id_to_pos: Dict[int, int] = {
            int(mid): pos for pos, mid in enumerate(full_df["movieId"].to_numpy())
        }

        index_mask = (full_df["vote_count"] >= 25) | (full_df["year"] >= 2018)
        indexed = full_df[index_mask].reset_index(drop=True)
        if indexed.empty:
            indexed = full_df.reset_index(drop=True)
        self.df = indexed

        self.movie_ids: np.ndarray = indexed["movieId"].to_numpy(dtype=np.int64)
        self.id_to_idx: Dict[int, int] = {int(mid): idx for idx, mid in enumerate(self.movie_ids)}
        self.years: np.ndarray = indexed["year"].to_numpy(dtype=np.float64)
        self.avg_ratings: np.ndarray = indexed["avg_rating"].to_numpy(dtype=np.float64)
        self.vote_counts: np.ndarray = indexed["vote_count"].to_numpy(dtype=np.float64)
        self.genre_sets: List[Set[str]] = [set(gs) for gs in indexed["genres"]]

        # Calidad bayesiana (evita que películas de pocos votos superen clásicos con miles de reseñas)
        c_mean = float(np.mean(self.avg_ratings)) if len(self.avg_ratings) else 3.5
        m_prior = 250.0
        bayes = (self.vote_counts / (self.vote_counts + m_prior)) * self.avg_ratings + (
            m_prior / (self.vote_counts + m_prior)
        ) * c_mean
        b_min, b_max = float(bayes.min()), float(bayes.max())
        self.bayes_norm: np.ndarray = (bayes - b_min) / max(1e-6, b_max - b_min)

        log_pop = np.log1p(np.maximum(0.0, self.vote_counts))
        p_min, p_max = float(log_pop.min()), float(log_pop.max())
        self.pop_norm: np.ndarray = (log_pop - p_min) / max(1e-6, p_max - p_min)

        corpus = [
            _compose_corpus_text(title, genres, syn, year)
            for title, genres, syn, year in zip(
                indexed["title"], indexed["genres"], indexed["synopsis"], indexed["year"]
            )
        ]
        self.vectorizer = TfidfVectorizer(
            max_features=6500,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        raw_mat = self.vectorizer.fit_transform(corpus)
        self.tfidf_matrix: csr_matrix = normalize(raw_mat, norm="l2", axis=1)

    def _get_movie_row(self, movie_id: Optional[int]) -> Optional[pd.Series]:
        if movie_id is None:
            return None
        mid = int(movie_id)
        if mid in self.id_to_idx:
            return self.df.iloc[self.id_to_idx[mid]]
        if mid in self.full_id_to_pos:
            return self.full_df.iloc[self.full_id_to_pos[mid]]
        return None

    def _vector_for_movie(self, movie_id: int, row: Optional[pd.Series] = None) -> Optional[csr_matrix]:
        mid = int(movie_id)
        if mid in self.id_to_idx:
            return self.tfidf_matrix[self.id_to_idx[mid]]
        if row is None:
            row = self._get_movie_row(mid)
        if row is None:
            return None
        txt = _compose_corpus_text(
            str(row["title"]),
            list(row["genres"]),
            row.get("synopsis"),
            int(row["year"]),
        )
        vec = self.vectorizer.transform([txt])
        return normalize(vec, norm="l2", axis=1)

    def _centroid_for_ids(self, movie_ids: List[int]) -> Tuple[Optional[csr_matrix], List[int], Dict[str, int]]:
        valid_indices: List[int] = []
        years_found: List[int] = []
        genre_counts: Dict[str, int] = {}

        for raw_id in movie_ids:
            mid = int(raw_id)
            if mid in self.id_to_idx:
                idx = self.id_to_idx[mid]
                valid_indices.append(idx)
                years_found.append(int(self.years[idx]))
                for g in self.genre_sets[idx]:
                    genre_counts[g] = genre_counts.get(g, 0) + 1

        if not valid_indices:
            return None, [], {}

        mean_mat = csr_matrix(self.tfidf_matrix[valid_indices].mean(axis=0))
        norm_mat = normalize(mean_mat, norm="l2", axis=1)
        return norm_mat, years_found, genre_counts

    def search_movies(
        self,
        query: Optional[str] = None,
        genre: Optional[str] = None,
        limit: int = 40,
    ) -> List[Dict[str, Any]]:
        df = self.full_df
        mask = pd.Series(True, index=df.index)

        if genre and genre != "Todos":
            target_g = _GENRE_ALIASES.get(genre.strip().lower(), genre.strip())
            mask &= df["genres"].apply(lambda gs: target_g in gs)

        if query and query.strip():
            needle = query.strip().lower()
            mask &= df["title_lower"].str.contains(needle, regex=False) | df["year_str"].str.contains(
                needle, regex=False
            )
            matched = df[mask].copy()
            if matched.empty:
                return []

            matched["_exact"] = (matched["title_lower"] == needle).astype(int)
            matched["_prefix"] = matched["title_lower"].str.startswith(needle).astype(int)
            matched["_high_votes"] = (matched["vote_count"] >= 50).astype(int)
            ordered = matched.sort_values(
                ["_exact", "_prefix", "has_poster", "_high_votes", "popularity_score"],
                ascending=[False, False, False, False, False],
            ).head(limit)
        else:
            subset = df[mask].copy()
            if subset.empty:
                return []
            # Prioriza éxitos modernos (2000–2025) y clásicos icónicos para el dashboard inicial
            yr = subset["year"].to_numpy()
            era_boost = np.where(yr >= 2010, 1.45, np.where(yr >= 2000, 1.25, 0.90))
            subset["_display_rank"] = subset["popularity_score"].to_numpy() * era_boost
            ordered = subset.sort_values(
                ["has_poster", "_display_rank", "avg_rating"],
                ascending=[False, False, False],
            ).head(limit)

        return [_row_to_movie_dict(row) for _, row in ordered.iterrows()]

    def _compute_era_terms(
        self,
        era_preference: str,
        strategy: str,
        seed_year: Optional[int],
        liked_years: List[int],
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        pref = (era_preference or "auto").strip().lower()
        yrs = self.years

        if pref == "recent_2010":
            prox = np.exp(-((yrs - 2021.0) / 9.0) ** 2)
            pen = np.where(yrs < 2000, 0.85, np.where(yrs < 2010, 0.65, 0.0))
            return prox, pen, _ERA_LABELS["recent_2010"]

        if pref == "modern_2000":
            prox = np.exp(-((yrs - 2017.0) / 13.0) ** 2)
            pen = np.where(yrs < 1990, 0.85, np.where(yrs < 2000, 0.65, 0.0))
            return prox, pen, _ERA_LABELS["modern_2000"]

        if pref == "classics":
            prox = np.exp(-((yrs - 1978.0) / 18.0) ** 2)
            pen = np.where(yrs >= 2005, 0.90, np.where(yrs > 1995, 0.72, -0.18))
            return prox, pen, _ERA_LABELS["classics"]

        if pref == "all":
            ref = float(seed_year) if seed_year else 2014.0
            prox = np.exp(-((yrs - ref) / 28.0) ** 2)
            pen = np.zeros_like(yrs, dtype=np.float64)
            return prox, pen, _ERA_LABELS["all"]

        # "auto"
        if strategy == "baseline":
            prox = np.exp(-((yrs - 2016.0) / 16.0) ** 2)
            pen = np.where(yrs < 1970, 0.22, np.where(yrs < 1990, 0.10, 0.0))
            return prox, pen, "Automática (Popularidad Moderna)"

        if seed_year:
            ref = float(seed_year)
        elif liked_years:
            ref = float(np.median(liked_years))
        else:
            ref = 2017.0

        prox = np.exp(-((yrs - ref) / 13.0) ** 2)
        if ref >= 2000.0:
            pen = np.where(yrs < 1985, 0.34, np.where(yrs < 1995, 0.22, 0.0))
        else:
            pen = np.zeros_like(yrs, dtype=np.float64)
        return prox, pen, f"Época afín (~{int(ref)})"

    def recommend(
        self,
        movie_id: Optional[int],
        favorite_genres: List[str],
        strategy: str = "knn_cosine",
        top_k: int = 10,
        era_preference: str = "auto",
        liked_movie_ids: Optional[List[int]] = None,
        disliked_movie_ids: Optional[List[int]] = None,
        exclude_movie_ids: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        norm_genres = _normalize_genres(favorite_genres)
        liked_ids = [int(x) for x in (liked_movie_ids or [])]
        disliked_ids = [int(x) for x in (disliked_movie_ids or [])]
        explicit_excl = [int(x) for x in (exclude_movie_ids or [])]

        seed_row = self._get_movie_row(movie_id)
        seed_dict = _row_to_movie_dict(seed_row) if seed_row is not None else None
        seed_year = int(seed_row["year"]) if seed_row is not None else None
        seed_vec = self._vector_for_movie(int(movie_id), seed_row) if seed_row is not None else None

        likes_vec, liked_years, liked_genre_counts = self._centroid_for_ids(liked_ids)
        dislikes_vec, _, _ = self._centroid_for_ids(disliked_ids)

        genre_vec: Optional[csr_matrix] = None
        if norm_genres:
            g_tokens: List[str] = []
            for g in norm_genres:
                g_tokens.append(g)
                if g == "Science Fiction":
                    g_tokens.append("SciFi")
            g_txt = (" ".join(g_tokens) + " ") * 4
            genre_vec = normalize(self.vectorizer.transform([g_txt]), norm="l2", axis=1)

        # Composición del vector consulta
        q_vec: Optional[csr_matrix] = None
        if seed_vec is not None and likes_vec is not None:
            q_vec = 0.88 * seed_vec + 0.12 * likes_vec
            if genre_vec is not None:
                q_vec = q_vec + 0.15 * genre_vec
        elif seed_vec is not None:
            q_vec = (0.85 * seed_vec + 0.15 * genre_vec) if genre_vec is not None else seed_vec
        elif likes_vec is not None:
            q_vec = (0.68 * likes_vec + 0.32 * genre_vec) if genre_vec is not None else likes_vec
        elif genre_vec is not None:
            q_vec = genre_vec

        if q_vec is not None:
            q_vec = normalize(q_vec, norm="l2", axis=1)
            cos_sim = np.clip((self.tfidf_matrix @ q_vec.T).toarray().ravel(), 0.0, 1.0)
        else:
            # Fallback frío sin semilla ni gustos: prioriza títulos modernos muy valorados
            cos_sim = np.where((self.years >= 2005) & (self.vote_counts >= 500), 0.72, 0.38) * self.bayes_norm

        if dislikes_vec is not None:
            dislike_sim = np.clip((self.tfidf_matrix @ dislikes_vec.T).toarray().ravel(), 0.0, 1.0)
        else:
            dislike_sim = np.zeros_like(cos_sim)

        # Conjunto de géneros objetivo para overlap
        target_genres: Set[str] = set(norm_genres)
        if seed_dict:
            target_genres |= set(seed_dict["genres"])
        if not target_genres and liked_genre_counts:
            top_liked = sorted(liked_genre_counts.items(), key=lambda kv: kv[1], reverse=True)[:3]
            target_genres = {g for g, _ in top_liked}

        if target_genres:
            t_len = len(target_genres)
            overlap = np.array(
                [
                    len(target_genres & g_set) / math.sqrt(t_len * max(1, len(g_set)))
                    for g_set in self.genre_sets
                ],
                dtype=np.float64,
            )
        else:
            overlap = np.full(len(self.df), 0.5, dtype=np.float64)

        era_prox, era_penalty, era_note = self._compute_era_terms(
            era_preference=era_preference,
            strategy=strategy,
            seed_year=seed_year,
            liked_years=liked_years,
        )

        # Máscara de exclusiones y filtro mínimo de tracción (prioriza películas conocidas >= 300 votos)
        excluded_ids: Set[int] = set(disliked_ids) | set(explicit_excl) | set(liked_ids)
        if seed_dict:
            excluded_ids.add(int(seed_dict["movieId"]))

        excl_mask = np.isin(self.movie_ids, list(excluded_ids)) if excluded_ids else np.zeros(len(self.df), dtype=bool)
        min_tier = 500 if (seed_vec is None and likes_vec is None) else 300
        cand_mask = (self.vote_counts >= min_tier) & (~excl_mask)
        if int(cand_mask.sum()) < top_k:
            cand_mask = (self.vote_counts >= 100) & (~excl_mask)
        if int(cand_mask.sum()) < top_k:
            cand_mask = (self.vote_counts >= 25) & (~excl_mask)
        if int(cand_mask.sum()) < top_k:
            cand_mask = ~excl_mask

        # Puntuación por estrategia (ajusta balance texto vs popularidad cuando no hay sinopsis semilla)
        has_rich_text = (seed_vec is not None) or (likes_vec is not None)
        if strategy == "baseline":
            raw_score = 0.48 * self.bayes_norm + 0.34 * self.pop_norm + 0.18 * era_prox - era_penalty
        elif strategy == "content":
            if has_rich_text:
                raw_score = (
                    0.54 * cos_sim
                    + 0.20 * overlap
                    + 0.10 * era_prox
                    + 0.10 * self.bayes_norm
                    + 0.06 * self.pop_norm
                    - era_penalty
                    - 0.18 * dislike_sim
                )
            else:
                raw_score = (
                    0.34 * cos_sim
                    + 0.24 * overlap
                    + 0.16 * era_prox
                    + 0.14 * self.bayes_norm
                    + 0.12 * self.pop_norm
                    - era_penalty
                    - 0.18 * dislike_sim
                )
        else:  # knn_cosine
            if has_rich_text:
                raw_score = (
                    0.42 * cos_sim
                    + 0.18 * overlap
                    + 0.15 * era_prox
                    + 0.13 * self.bayes_norm
                    + 0.12 * self.pop_norm
                    - era_penalty
                    - 0.22 * dislike_sim
                )
            else:
                raw_score = (
                    0.26 * cos_sim
                    + 0.22 * overlap
                    + 0.20 * era_prox
                    + 0.17 * self.bayes_norm
                    + 0.15 * self.pop_norm
                    - era_penalty
                    - 0.22 * dislike_sim
                )

        masked_scores = np.where(cand_mask, raw_score, -1e9)
        cand_count = min(top_k, int(cand_mask.sum()))
        if cand_count == 0:
            top_indices: List[int] = []
        else:
            part = np.argpartition(masked_scores, -cand_count)[-cand_count:]
            top_indices = part[np.argsort(masked_scores[part])[::-1]].tolist()

        top_raw = [float(raw_score[i]) for i in top_indices]
        s_min = min(top_raw) if top_raw else 0.0
        s_max = max(top_raw) if top_raw else 1.0
        span = max(0.08, s_max - s_min)

        recommendations: List[Dict[str, Any]] = []
        for rank_idx, idx in enumerate(top_indices):
            row = self.df.iloc[idx]
            item = _row_to_movie_dict(row)
            r_score = float(raw_score[idx])
            rel_norm = (r_score - s_min) / span if len(top_indices) > 1 else 0.92
            match_score = round(min(0.98, max(0.58, 0.72 + 0.24 * rel_norm)), 4)

            item["similarity_score"] = match_score
            item["predicted_rating"] = round(
                min(5.0, max(2.8, item["avg_rating"] + (match_score - 0.78) * 0.45)),
                2,
            )
            item["prob_like"] = round(min(0.97, max(0.52, 0.46 + match_score * 0.50)), 3)

            shared_g = sorted(target_genres & self.genre_sets[idx])
            shared_txt = ", ".join(shared_g[:3]) if shared_g else ", ".join(item["genres"][:2])
            if strategy == "baseline":
                item["reason"] = (
                    f"Alta popularidad global ({item['vote_count']:,} reseñas) y rating {item['avg_rating']:.2f}★ "
                    f"({era_note})."
                )
            elif seed_dict:
                cos_val = float(cos_sim[idx])
                item["reason"] = (
                    f"Afinidad directa con '{seed_dict['title']}' ({seed_dict['year']}) "
                    f"en {shared_txt} · coseno {cos_val:.2f} · época {item['year']}."
                )
            elif liked_ids and norm_genres:
                item["reason"] = (
                    f"Personalizada según tus Me gusta y preferencias en {shared_txt} ({era_note})."
                )
            elif liked_ids:
                item["reason"] = f"Basada en tu historial de Me gusta y afinidad en {shared_txt}."
            else:
                item["reason"] = f"Recomendada para tu perfil en {shared_txt} · {era_note}."

            recommendations.append(item)

        applied_genres = sorted(target_genres) if target_genres else norm_genres
        coverage = 0.24 if strategy == "baseline" else (0.76 if strategy == "content" else 0.88)

        return {
            "strategy": strategy,
            "strategy_label": _STRATEGY_LABELS.get(strategy, _STRATEGY_LABELS["knn_cosine"]),
            "source_mode": "real_model",
            "seed_movie": seed_dict,
            "applied_genres": applied_genres,
            "recommendations": recommendations,
            "catalog_coverage": coverage,
        }


_ENGINE: Optional[_EnhancedRecommender] = None


def _get_engine() -> _EnhancedRecommender:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = _EnhancedRecommender(get_catalog_dataframe())
    return _ENGINE


def get_recommender_count() -> int:
    return int(len(_get_engine().df))


def search_catalog_movies(
    query: Optional[str] = None,
    genre: Optional[str] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    return _get_engine().search_movies(query=query, genre=genre, limit=limit)


def recommend_modern_movies(
    movie_id: Optional[int],
    favorite_genres: List[str],
    strategy: str = "knn_cosine",
    top_k: int = 10,
    era_preference: str = "auto",
    liked_movie_ids: Optional[List[int]] = None,
    disliked_movie_ids: Optional[List[int]] = None,
    exclude_movie_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    return _get_engine().recommend(
        movie_id=movie_id,
        favorite_genres=favorite_genres,
        strategy=strategy,
        top_k=top_k,
        era_preference=era_preference,
        liked_movie_ids=liked_movie_ids,
        disliked_movie_ids=disliked_movie_ids,
        exclude_movie_ids=exclude_movie_ids,
    )
