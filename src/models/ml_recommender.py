"""
Motor de Recomendación (Proyecto 7) y Modelo Predictivo ML (Entregable 2 - Juan Manuel).

Conecta automáticamente con `backend/services/ml_adapter.py` usando los datasets limpios
en `data/processed/` (movies_clean.csv, ratings_clean.csv, links_clean.csv).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"


def _parse_genres(value: Any) -> List[str]:
    if pd.isna(value) or value == "":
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


def _safe_poster_url(row: pd.Series) -> Optional[str]:
    url = row.get("poster_url")
    if pd.notna(url) and str(url).startswith("http"):
        return str(url)
    path = row.get("poster_path")
    if pd.notna(path) and str(path).strip():
        clean = str(path).strip()
        if clean.startswith("http"):
            return clean
        if not clean.startswith("/"):
            clean = f"/{clean}"
        return f"{TMDB_IMAGE_BASE}{clean}"
    return None


class MovieMLEngine:
    def __init__(self, data_dir: Path = DATA_DIR, success_threshold: float = 4.0):
        self.data_dir = Path(data_dir)
        self.success_threshold = success_threshold

        # Datos base
        self.df: pd.DataFrame = pd.DataFrame()
        self.ratings_df: pd.DataFrame = pd.DataFrame()
        self.all_genres: List[str] = []
        self.movie_id_to_idx: Dict[int, int] = {}
        self.tmdb_id_to_idx: Dict[int, int] = {}

        # Recomendadores
        self.baseline_order: np.ndarray = np.array([], dtype=int)
        self.tfidf: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None
        self.num_scaler: Optional[MinMaxScaler] = None
        self.knn_matrix = None
        self.knn_model: Optional[NearestNeighbors] = None

        # Modelos predictivos supervisados
        self.reg_model: Optional[LinearRegression] = None
        self.clf_model: Optional[DecisionTreeClassifier] = None
        self.feature_columns: List[str] = []
        self.known_primary_genres: List[str] = []
        self.genre_prior_map: Dict[str, float] = {}
        self.global_prior_rating: float = 3.5
        self.reg_rmse: float = 0.5
        self.evaluation_metrics: Dict[str, Any] = {}

        self._load_data()
        self._build_baseline()
        self._build_recommenders()
        reg_metrics, clf_metrics = self._train_predictive_models()
        ranking_metrics = self._evaluate_recommenders(k=10, max_users=150)

        self.evaluation_metrics = {
            "source_mode": "real_model",
            "ranking_comparison": ranking_metrics,
            "regression_metrics": reg_metrics,
            "confusion_matrix": clf_metrics,
            "model_notes": {
                "best_recommender": "KNN con Similitud Coseno (TF-IDF + variables normalizadas)",
                "best_classifier": "Árbol de Decisión (max_depth=5, criterio Gini, balanceado)",
                "best_regressor": "Regresión Lineal Múltiple (género + log votos + año + rating previo)",
            },
        }

    # ------------------------------------------------------------------
    # 1. CARGA Y UNIÓN DEL CATÁLOGO (TMDB + MOVIELENS)
    # ------------------------------------------------------------------
    def _load_data(self) -> None:
        movies = pd.read_csv(self.data_dir / "movies_clean.csv")
        ratings = pd.read_csv(self.data_dir / "ratings_clean.csv")
        self.ratings_df = ratings

        # Agregar estadísticas reales de MovieLens (escala 0.5 - 5.0) por tmdb_id
        ml_stats = (
            ratings.groupby("tmdb_id", as_index=False)
            .agg(
                movieId=("movielens_movie_id", "first"),
                avg_rating=("rating", "mean"),
                ml_vote_count=("rating", "count"),
            )
        )

        merged = movies.merge(ml_stats, left_on="id", right_on="tmdb_id", how="inner")
        merged = merged.drop_duplicates(subset=["movieId"]).reset_index(drop=True)

        merged["movieId"] = merged["movieId"].astype(int)
        merged["tmdbId"] = merged["id"].astype(int)
        merged["title"] = merged["title"].fillna("Sin título").astype(str)
        merged["overview"] = merged["overview"].fillna("").astype(str)
        merged["genres_list"] = merged["genres"].apply(_parse_genres)
        merged["genres_text"] = merged["genres_list"].apply(lambda gs: " ".join(gs))
        merged["primary_genre"] = merged["genres_list"].apply(lambda gs: gs[0] if gs else "Other")

        year_series = pd.to_numeric(merged["release_year"], errors="coerce")
        median_year = int(year_series.median()) if pd.notna(year_series.median()) else 2000
        merged["year"] = year_series.fillna(median_year).clip(1900, 2030).astype(int)

        merged["avg_rating"] = (
            pd.to_numeric(merged["avg_rating"], errors="coerce")
            .fillna(3.0)
            .clip(0.5, 5.0)
            .astype(float)
        )
        merged["vote_count"] = (
            pd.to_numeric(merged["ml_vote_count"], errors="coerce")
            .fillna(0)
            .clip(lower=0)
            .astype(int)
        )
        merged["poster_url"] = merged.apply(_safe_poster_url, axis=1)

        self.df = merged
        self.movie_id_to_idx = {int(mid): i for i, mid in enumerate(self.df["movieId"])}
        self.tmdb_id_to_idx = {int(tid): i for i, tid in enumerate(self.df["tmdbId"])}

        unique_genres = sorted({g for gs in self.df["genres_list"] for g in gs})
        self.all_genres = unique_genres

    # ------------------------------------------------------------------
    # 2. BASELINE DE POPULARIDAD (RATING PONDERADO TIPO IMDb)
    # ------------------------------------------------------------------
    def _build_baseline(self) -> None:
        c_mean = float(self.df["avg_rating"].mean())
        m_min = float(self.df["vote_count"].quantile(0.75))
        v = self.df["vote_count"].astype(float)
        r = self.df["avg_rating"].astype(float)

        self.df["weighted_rating"] = np.where(
            (v + m_min) > 0,
            (v / (v + m_min)) * r + (m_min / (v + m_min)) * c_mean,
            c_mean,
        )
        self.baseline_order = np.argsort(self.df["weighted_rating"].values)[::-1]

    # ------------------------------------------------------------------
    # 3. FILTRADO POR CONTENIDO (TF-IDF) Y KNN (SIMILITUD COSENO)
    # ------------------------------------------------------------------
    def _build_recommenders(self) -> None:
        # Mayor peso a los géneros + contexto de sinopsis
        soup = (
            self.df["genres_text"] + " " + self.df["genres_text"] + " " + self.df["overview"]
        ).str.strip()

        self.tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
        self.tfidf_matrix = self.tfidf.fit_transform(soup)

        num_df = pd.DataFrame(
            {
                "avg_rating": self.df["avg_rating"].values,
                "log_votes": np.log1p(self.df["vote_count"].values),
                "year": self.df["year"].values,
            }
        )
        self.num_scaler = MinMaxScaler()
        scaled_num = self.num_scaler.fit_transform(num_df)

        # Matriz híbrida para KNN (peso 0.35 a numéricas para mantener dominio semántico)
        self.knn_matrix = hstack([self.tfidf_matrix, csr_matrix(scaled_num * 0.35)]).tocsr()
        self.knn_model = NearestNeighbors(metric="cosine", algorithm="brute")
        self.knn_model.fit(self.knn_matrix)

    # ------------------------------------------------------------------
    # 4. MODELOS PREDICTIVOS SUPERVISADOS (REGRESIÓN LINEAL + ÁRBOL)
    # ------------------------------------------------------------------
    def _build_feature_row(
        self, genre: str, year: int, vote_count: int, prior_rating: float
    ) -> pd.DataFrame:
        row: Dict[str, float] = {
            "year": float(year),
            "log_vote_count": float(math.log1p(max(0, vote_count))),
            "prior_rating": float(prior_rating),
        }
        genre_lower = genre.strip().lower()
        for g in self.known_primary_genres:
            row[f"genre_{g}"] = 1.0 if g.lower() == genre_lower else 0.0
        return pd.DataFrame([row], columns=self.feature_columns)

    def _train_predictive_models(self) -> Tuple[Dict[str, float], Dict[str, Any]]:
        # Entrenar con películas que tienen al menos 5 reseñas para evitar ruido extremo
        train_source = self.df[self.df["vote_count"] >= 5].copy()
        if len(train_source) < 100:
            train_source = self.df.copy()

        y_reg = train_source["avg_rating"].values.astype(float)
        y_clf = (y_reg >= self.success_threshold).astype(int)

        idx_train, idx_test = train_test_split(
            np.arange(len(train_source)),
            test_size=0.2,
            random_state=42,
            stratify=y_clf if len(np.unique(y_clf)) > 1 else None,
        )

        df_train = train_source.iloc[idx_train].copy()
        df_test = train_source.iloc[idx_test].copy()

        # Calcular prior_rating de cada género usando solo el conjunto de entrenamiento
        self.global_prior_rating = float(df_train["avg_rating"].mean())
        self.genre_prior_map = (
            df_train.groupby("primary_genre")["avg_rating"].mean().to_dict()
        )
        self.known_primary_genres = sorted(df_train["primary_genre"].unique().tolist())

        def _make_features(frame: pd.DataFrame) -> pd.DataFrame:
            feats = pd.DataFrame(
                {
                    "year": frame["year"].values.astype(float),
                    "log_vote_count": np.log1p(frame["vote_count"].values.astype(float)),
                    "prior_rating": frame["primary_genre"]
                    .map(self.genre_prior_map)
                    .fillna(self.global_prior_rating)
                    .values.astype(float),
                }
            )
            for g in self.known_primary_genres:
                feats[f"genre_{g}"] = (frame["primary_genre"].values == g).astype(float)
            return feats

        X_train = _make_features(df_train)
        X_test = _make_features(df_test)
        self.feature_columns = list(X_train.columns)

        y_reg_train, y_reg_test = y_reg[idx_train], y_reg[idx_test]
        y_clf_train, y_clf_test = y_clf[idx_train], y_clf[idx_test]

        # Regresión Lineal Múltiple
        self.reg_model = LinearRegression()
        self.reg_model.fit(X_train, y_reg_train)
        y_reg_pred = np.clip(self.reg_model.predict(X_test), 0.5, 5.0)

        rmse = float(root_mean_squared_error(y_reg_test, y_reg_pred))
        mae = float(mean_absolute_error(y_reg_test, y_reg_pred))
        r2 = float(r2_score(y_reg_test, y_reg_pred))
        baseline_preds = np.full_like(y_reg_test, float(np.mean(y_reg_train)))
        baseline_rmse = float(root_mean_squared_error(y_reg_test, baseline_preds))
        self.reg_rmse = rmse

        reg_metrics = {
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "r2_score": round(r2, 4),
            "baseline_rmse": round(baseline_rmse, 4),
        }

        # Árbol de Decisión (clasificación binaria de éxito >= 4.0)
        self.clf_model = DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=15,
            class_weight="balanced",
            random_state=42,
        )
        self.clf_model.fit(X_train, y_clf_train)
        y_clf_pred = self.clf_model.predict(X_test)

        cm = confusion_matrix(y_clf_test, y_clf_pred, labels=[0, 1])
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

        clf_metrics = {
            "labels": ["No Recomendada (<4.0)", "Recomendada (≥4.0)"],
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "accuracy": round(float(accuracy_score(y_clf_test, y_clf_pred)), 4),
            "precision": round(float(precision_score(y_clf_test, y_clf_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_clf_test, y_clf_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_clf_test, y_clf_pred, zero_division=0)), 4),
        }

        return reg_metrics, clf_metrics

    # ------------------------------------------------------------------
    # 5. EVALUACIÓN DE RANKING SOBRE USUARIOS REALES (Precision@K, Recall@K, HitRate@K, Cobertura)
    # ------------------------------------------------------------------
    def _get_top_indices(self, strategy: str, seed_idx: int, k: int) -> List[int]:
        if strategy == "baseline":
            return [int(i) for i in self.baseline_order if int(i) != seed_idx][:k]

        if strategy == "content":
            sims = cosine_similarity(self.tfidf_matrix[seed_idx], self.tfidf_matrix).ravel()
            sims[seed_idx] = -1.0
            top = np.argpartition(sims, -k)[-k:]
            top = top[np.argsort(sims[top])[::-1]]
            return [int(i) for i in top]

        # knn_cosine
        n_neighbors = min(k + 1, len(self.df))
        _, indices = self.knn_model.kneighbors(self.knn_matrix[seed_idx], n_neighbors=n_neighbors)
        return [int(i) for i in indices[0] if int(i) != seed_idx][:k]

    def _evaluate_recommenders(self, k: int = 10, max_users: int = 150) -> Dict[str, Any]:
        # Filtrar valoraciones positivas reales (rating >= 4.0) en el catálogo activo
        pos = self.ratings_df[
            (self.ratings_df["rating"] >= 4.0)
            & (self.ratings_df["movielens_movie_id"].isin(self.movie_id_to_idx))
        ].sort_values(["user_id", "timestamp"])

        user_groups = pos.groupby("user_id")["movielens_movie_id"].apply(list)
        eligible_users = user_groups[user_groups.map(len) >= 6]

        rng = np.random.default_rng(42)
        if len(eligible_users) > max_users:
            chosen_users = rng.choice(eligible_users.index.values, size=max_users, replace=False)
            eligible_users = eligible_users.loc[chosen_users]

        total_catalog = max(1, len(self.df))
        strategies = {
            "baseline_popularity": "baseline",
            "content_based": "content",
            "knn_cosine": "knn_cosine",
        }

        results: Dict[str, Any] = {
            "labels": [f"Precision@{k}", f"Recall@{k}", f"Hit Rate@{k}", "Cobertura Catálogo"]
        }

        for key, strat in strategies.items():
            precisions, recalls, hits = [], [], []
            unique_rec_indices = set()

            for liked_mids in eligible_users:
                seed_mid = int(liked_mids[0])
                seed_idx = self.movie_id_to_idx[seed_mid]
                relevant_idxs = {self.movie_id_to_idx[int(m)] for m in liked_mids[1:]}
                if not relevant_idxs:
                    continue

                rec_idxs = self._get_top_indices(strat, seed_idx, k)
                unique_rec_indices.update(rec_idxs)

                rel_hits = sum(1 for r in rec_idxs if r in relevant_idxs)
                precisions.append(rel_hits / k)
                recalls.append(rel_hits / min(len(relevant_idxs), k))
                hits.append(1.0 if rel_hits > 0 else 0.0)

            p_k = round(float(np.mean(precisions)) if precisions else 0.0, 4)
            r_k = round(float(np.mean(recalls)) if recalls else 0.0, 4)
            hr_k = round(float(np.mean(hits)) if hits else 0.0, 4)
            cov = round(len(unique_rec_indices) / total_catalog, 4)
            results[key] = [p_k, r_k, hr_k, cov]

        return results

    # ------------------------------------------------------------------
    # 6. FORMATO Y CONTRATOS PARA FASTAPI (ml_adapter.py)
    # ------------------------------------------------------------------
    def _row_to_movie_item(
        self,
        row: pd.Series,
        similarity_score: Optional[float] = None,
        reason: Optional[str] = None,
        include_predictions: bool = False,
    ) -> Dict[str, Any]:
        item: Dict[str, Any] = {
            "movieId": int(row["movieId"]),
            "title": str(row["title"]),
            "year": int(row["year"]),
            "genres": list(row["genres_list"]),
            "avg_rating": round(float(np.clip(row["avg_rating"], 0.0, 5.0)), 2),
            "vote_count": int(row["vote_count"]),
            "tmdbId": int(row["tmdbId"]),
            "poster_url": row["poster_url"],
            "synopsis": str(row["overview"]) if row["overview"] else None,
        }

        if similarity_score is not None:
            item["similarity_score"] = round(float(np.clip(similarity_score, 0.0, 1.0)), 4)

        if include_predictions:
            prior = self.genre_prior_map.get(row["primary_genre"], self.global_prior_rating)
            X_row = self._build_feature_row(
                genre=row["primary_genre"],
                year=int(row["year"]),
                vote_count=int(row["vote_count"]),
                prior_rating=prior,
            )
            pred_r = float(np.clip(self.reg_model.predict(X_row)[0], 0.5, 5.0))
            proba = self.clf_model.predict_proba(X_row)[0]
            prob_like = float(proba[1]) if len(proba) > 1 else float(proba[0])
            item["predicted_rating"] = round(pred_r, 2)
            item["prob_like"] = round(float(np.clip(prob_like, 0.0, 1.0)), 3)

        if reason is not None:
            item["reason"] = reason

        return item

    def get_catalog(
        self, query: Optional[str] = None, genre: Optional[str] = None, limit: int = 50
    ) -> List[Dict[str, Any]]:
        ordered = self.df.iloc[self.baseline_order]

        if query:
            q = query.strip().lower()
            mask_q = (
                ordered["title"].str.lower().str.contains(q, regex=False)
                | ordered["year"].astype(str).str.contains(q, regex=False)
            )
            ordered = ordered[mask_q]

        if genre and genre != "Todos":
            mask_g = ordered["genres_list"].apply(lambda gs: genre in gs)
            ordered = ordered[mask_g]

        return [self._row_to_movie_item(row) for _, row in ordered.head(limit).iterrows()]

    def get_recommendations(
        self,
        movie_id: Optional[int] = None,
        genres: Optional[List[str]] = None,
        strategy: str = "knn_cosine",
        top_k: int = 10,
    ) -> Dict[str, Any]:
        strategy_map = {
            "knn_cosine": "KNN con Similitud Coseno (Personalizado)",
            "content": "Filtrado Basado en Contenido (TF-IDF + Coseno)",
            "baseline": "Baseline de Popularidad (Rating Ponderado IMDb)",
        }
        strat = strategy if strategy in strategy_map else "knn_cosine"
        strategy_label = strategy_map[strat]

        seed_idx: Optional[int] = None
        if movie_id is not None:
            seed_idx = self.movie_id_to_idx.get(int(movie_id))
            if seed_idx is None:
                seed_idx = self.tmdb_id_to_idx.get(int(movie_id))

        seed_row = self.df.iloc[seed_idx] if seed_idx is not None else None
        seed_movie = self._row_to_movie_item(seed_row) if seed_row is not None else None

        target_genres = list(genres or [])
        if seed_row is not None:
            target_genres = list(dict.fromkeys(list(seed_row["genres_list"]) + target_genres))

        recommendations: List[Dict[str, Any]] = []

        if strat == "baseline":
            idxs = [int(i) for i in self.baseline_order if i != seed_idx][:top_k]
            for i in idxs:
                row = self.df.iloc[i]
                score = float(np.clip(row["weighted_rating"] / 5.0, 0.0, 1.0))
                reason = (
                    f"Alta popularidad global ({int(row['vote_count'])} reseñas) "
                    f"y rating ponderado IMDb de {row['weighted_rating']:.2f}★."
                )
                recommendations.append(
                    self._row_to_movie_item(row, similarity_score=score, reason=reason, include_predictions=True)
                )

        elif strat == "content":
            if seed_idx is not None:
                query_vec = self.tfidf_matrix[seed_idx]
                sims = cosine_similarity(query_vec, self.tfidf_matrix).ravel()
                sims[seed_idx] = -1.0
            elif target_genres:
                query_text = " ".join(target_genres)
                query_vec = self.tfidf.transform([query_text])
                sims = cosine_similarity(query_vec, self.tfidf_matrix).ravel()
            else:
                sims = (self.df["weighted_rating"].values / 5.0).copy()

            top_idxs = np.argsort(sims)[::-1][:top_k]
            for i in top_idxs:
                row = self.df.iloc[int(i)]
                sim = float(np.clip(sims[int(i)], 0.0, 1.0))
                shared = sorted(set(target_genres).intersection(row["genres_list"]))
                shared_txt = ", ".join(shared) if shared else "perfil temático de sinopsis"
                reason = f"Similitud TF-IDF coseno ({sim:.2f}) en contenido y géneros: {shared_txt}."
                recommendations.append(
                    self._row_to_movie_item(row, similarity_score=sim, reason=reason, include_predictions=True)
                )

        else:  # knn_cosine
            if seed_idx is not None:
                query_knn = self.knn_matrix[seed_idx]
                n_neighbors = min(top_k + 1, len(self.df))
                distances, indices = self.knn_model.kneighbors(query_knn, n_neighbors=n_neighbors)
                pairs = [
                    (int(idx), float(1.0 - dist))
                    for dist, idx in zip(distances[0], indices[0])
                    if int(idx) != seed_idx
                ][:top_k]
            elif target_genres:
                query_text = " ".join(target_genres) + " " + " ".join(target_genres)
                q_tfidf = self.tfidf.transform([query_text])
                q_num = self.num_scaler.transform(
                    pd.DataFrame([{"avg_rating": 4.2, "log_votes": math.log1p(100), "year": 2008}])
                )
                query_knn = hstack([q_tfidf, csr_matrix(q_num * 0.35)]).tocsr()
                distances, indices = self.knn_model.kneighbors(
                    query_knn, n_neighbors=min(top_k, len(self.df))
                )
                pairs = [(int(idx), float(1.0 - dist)) for dist, idx in zip(distances[0], indices[0])]
            else:
                idxs = [int(i) for i in self.baseline_order[:top_k]]
                pairs = [(i, float(self.df.iloc[i]["weighted_rating"] / 5.0)) for i in idxs]

            for i, sim in pairs:
                row = self.df.iloc[i]
                sim_clamped = float(np.clip(sim, 0.0, 1.0))
                if seed_row is not None:
                    reason = (
                        f"Vecino más cercano KNN (coseno={sim_clamped:.2f}) respecto a "
                        f"'{seed_row['title']}' por contenido, popularidad y época."
                    )
                else:
                    reason = (
                        f"Vecino más cercano KNN (coseno={sim_clamped:.2f}) alineado con tus "
                        f"géneros preferidos y desempeño histórico."
                    )
                recommendations.append(
                    self._row_to_movie_item(row, similarity_score=sim_clamped, reason=reason, include_predictions=True)
                )

        cov_key = {
            "baseline": "baseline_popularity",
            "content": "content_based",
            "knn_cosine": "knn_cosine",
        }[strat]
        coverage = float(self.evaluation_metrics["ranking_comparison"][cov_key][3])

        return {
            "strategy": strat,
            "strategy_label": strategy_label,
            "source_mode": "real_model",
            "seed_movie": seed_movie,
            "applied_genres": target_genres,
            "recommendations": recommendations,
            "catalog_coverage": coverage,
        }

    def _extract_tree_path(self, X_input: pd.DataFrame, pred_class: int) -> List[str]:
        tree = self.clf_model.tree_
        node_indicator = self.clf_model.decision_path(X_input)
        leaf_id = int(self.clf_model.apply(X_input)[0])
        node_indices = node_indicator.indices[node_indicator.indptr[0] : node_indicator.indptr[1]]

        friendly_names = {
            "year": "año_estreno",
            "log_vote_count": "log1p(votos)",
            "prior_rating": "rating_previo_género",
        }

        rules: List[str] = []
        for step_num, node_id in enumerate(node_indices, start=1):
            if node_id == leaf_id:
                label = (
                    "Éxito / Altamente Recomendada (≥ 4.0★)"
                    if pred_class == 1
                    else "Calificación Estándar (< 4.0★)"
                )
                rules.append(f"Hoja Final → Clase: {label}")
                break

            feat_idx = int(tree.feature[node_id])
            feat_name = self.feature_columns[feat_idx]
            display_name = friendly_names.get(feat_name, feat_name.replace("genre_", "género="))
            threshold = float(tree.threshold[node_id])
            val = float(X_input.iloc[0, feat_idx])
            op = "≤" if val <= threshold else ">"
            rules.append(f"Nivel {step_num}: {display_name} ({val:.2f}) {op} {threshold:.2f}")

        return rules

    def predict_movie_outcome(
        self, genre: str, year: int, vote_count: int, prior_rating: float
    ) -> Dict[str, Any]:
        X_input = self._build_feature_row(
            genre=genre,
            year=year,
            vote_count=vote_count,
            prior_rating=prior_rating,
        )

        pred_rating = float(np.clip(self.reg_model.predict(X_input)[0], 0.5, 5.0))
        pred_class = int(self.clf_model.predict(X_input)[0])
        proba = self.clf_model.predict_proba(X_input)[0]
        prob_selected = float(proba[pred_class]) if len(proba) > pred_class else 0.5

        low = round(max(0.5, pred_rating - self.reg_rmse), 2)
        high = round(min(5.0, pred_rating + self.reg_rmse), 2)

        return {
            "source_mode": "real_model",
            "predicted_rating": round(pred_rating, 2),
            "predicted_class": (
                "Éxito / Altamente Recomendada" if pred_class == 1 else "Calificación Estándar"
            ),
            "class_probability": round(float(np.clip(prob_selected, 0.0, 1.0)), 3),
            "confidence_interval": [low, high],
            "decision_rule_path": self._extract_tree_path(X_input, pred_class),
            "model_used": "Regresión Lineal Múltiple + Árbol de Decisión (Scikit-Learn)",
        }


# Instancia singleton para reutilizar en FastAPI sin reentrenar en cada petición
_ENGINE: Optional[MovieMLEngine] = None


def _get_engine() -> MovieMLEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = MovieMLEngine()
    return _ENGINE


def get_catalog(
    query: Optional[str] = None, genre: Optional[str] = None, limit: int = 50
) -> List[Dict[str, Any]]:
    return _get_engine().get_catalog(query=query, genre=genre, limit=limit)


def get_genres() -> List[str]:
    return list(_get_engine().all_genres)


def get_recommendations(
    movie_id: Optional[int] = None,
    genres: Optional[List[str]] = None,
    strategy: str = "knn_cosine",
    top_k: int = 10,
) -> Dict[str, Any]:
    return _get_engine().get_recommendations(
        movie_id=movie_id, genres=genres, strategy=strategy, top_k=top_k
    )


def get_evaluation_metrics() -> Dict[str, Any]:
    return dict(_get_engine().evaluation_metrics)


def predict_movie_outcome(
    genre: str, year: int, vote_count: int, prior_rating: float
) -> Dict[str, Any]:
    return _get_engine().predict_movie_outcome(
        genre=genre, year=year, vote_count=vote_count, prior_rating=prior_rating
    )


if __name__ == "__main__":
    eng = _get_engine()
    print("Catálogo cargado:", len(eng.df), "películas | Géneros:", len(eng.all_genres))
    print("Métricas de evaluación:")
    print(json.dumps(get_evaluation_metrics(), indent=2, ensure_ascii=False))
    sample_mid = int(eng.df.iloc[0]["movieId"])
    rec = get_recommendations(movie_id=sample_mid, genres=[], strategy="knn_cosine", top_k=5)
    print("Top 5 KNN para", rec["seed_movie"]["title"], "->", [m["title"] for m in rec["recommendations"]])
    print("Predicción:", json.dumps(predict_movie_outcome("Sci-Fi", 2015, 120, 3.7), indent=2, ensure_ascii=False))