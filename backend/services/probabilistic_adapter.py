"""
Adaptador de integración para el Modelo Probabilístico (Entregable 1 - Cristian).

Prioriza el modelo real entrenado en `backend/probabilistic_model.py` (integrado desde `cris`)
y conserva compatibilidad con `src/models/probabilistic.py` o el motor demostrativo de respaldo.
"""
import json
from pathlib import Path
from typing import Dict, Any, List
from scipy.stats import norm
from backend.services.mock_data import get_mock_probabilistic_summary

_ROOT = Path(__file__).resolve().parents[2]

_CRIS_PREDICTOR = None
_CRIS_SUMMARY = None
_CRIS_EDA = None

try:
    from backend.probabilistic_model import ProbabilisticPredictor, get_model_summary

    _CRIS_PREDICTOR = ProbabilisticPredictor.load(_ROOT)
    _CRIS_SUMMARY = get_model_summary(_ROOT)
    eda_path = _ROOT / "reports/eda/metricas_eda.json"
    if eda_path.exists():
        _CRIS_EDA = json.loads(eda_path.read_text(encoding="utf-8"))
except Exception:
    _CRIS_PREDICTOR = None
    _CRIS_SUMMARY = None
    _CRIS_EDA = None

_REAL_MODULE = None
if _CRIS_PREDICTOR is None:
    try:
        from src.models import probabilistic as _prob_mod  # type: ignore

        if hasattr(_prob_mod, "get_probabilistic_summary") and hasattr(_prob_mod, "infer_probability"):
            _REAL_MODULE = _prob_mod
    except Exception:
        _REAL_MODULE = None

_VOCAB_MAP = {
    "children": "Family",
    "sci-fi": "Science Fiction",
    "scifi": "Science Fiction",
}


def is_probabilistic_connected() -> bool:
    return _CRIS_PREDICTOR is not None or _REAL_MODULE is not None


def _normalize_genre_for_cris(genre: str, vocab: List[str]) -> str:
    cleaned = (genre or "").strip()
    mapped = _VOCAB_MAP.get(cleaned.lower(), cleaned)
    if mapped in vocab:
        return mapped
    lower_lookup = {v.lower(): v for v in vocab}
    if mapped.lower() in lower_lookup:
        return lower_lookup[mapped.lower()]
    return "Drama" if "Drama" in vocab else vocab[0]


def get_summary() -> Dict[str, Any]:
    if _CRIS_SUMMARY is not None:
        metrics = _CRIS_SUMMARY["metrics"]
        stats = _CRIS_SUMMARY["statistics"]
        desc = stats["descriptives"]["vote_average"]
        sample = stats["sample"]
        normal = stats["normal"]
        hist = normal["histogram"]
        edges = hist["edges"]
        counts = hist["counts"]

        max_bin_idx = max(range(len(counts)), key=lambda i: counts[i])
        mode_rating = round((edges[max_bin_idx] + edges[max_bin_idx + 1]) / 2.0, 1)

        # Recortar contenedores vacíos [0.0–2.0) para una visualización nítida en Chart.js
        start_idx = 4 if len(counts) > 6 and sum(counts[:4]) == 0 else 0
        bin_width = edges[1] - edges[0] if len(edges) > 1 else 0.5
        n_total = normal["n"]
        mu = normal["mean"]
        sigma = normal["sigma"]

        labels = [f"{edges[i]:.1f}" for i in range(start_idx, len(counts))]
        observed_counts = counts[start_idx:]
        normal_pdf_scaled = [
            round(n_total * bin_width * float(norm.pdf((edges[i] + edges[i + 1]) / 2.0, loc=mu, scale=sigma)), 1)
            for i in range(start_idx, len(counts))
        ]

        wt = stats["welch_test"]
        mean_a = wt["group_a_summary"]["mean"]
        mean_b = wt["group_b_summary"]["mean"]
        diff_ab = wt["mean_difference_a_minus_b"]
        hedges_g = wt["hedges_g_descriptive"]

        genre_tests = stats["genre_tests"]
        sig_tests = [g for g in genre_tests if g.get("reject_after_holm")]
        top_test = max(genre_tests, key=lambda g: g.get("statistic", 0.0))

        if _CRIS_EDA and isinstance(_CRIS_EDA.get("generos"), list):
            eligible_genres = [g for g in _CRIS_EDA["generos"] if g.get("peliculas", 0) >= 200 and g.get("media_tmdb") is not None]
            top_genres = sorted(eligible_genres, key=lambda g: g["media_tmdb"], reverse=True)[:12]
            genre_avg_ratings = [
                {"genre": g["genero"], "avg": round(float(g["media_tmdb"]), 2), "count": int(g["peliculas"])}
                for g in top_genres
            ]
        else:
            genre_avg_ratings = [
                {"genre": c["genre"], "avg": round(float(c["posterior_mean"]) * 10.0, 2), "count": int(c["n"])}
                for c in sorted(stats["conditional_probabilities"], key=lambda x: x["posterior_mean"], reverse=True)[:12]
            ]

        cat = _CRIS_EDA.get("catalogo", {}) if _CRIS_EDA else {}
        ml_eda = _CRIS_EDA.get("movielens", {}) if _CRIS_EDA else {}

        return {
            "source_mode": "real_model",
            "model_id": metrics.get("model_id"),
            "dataset_info": {
                "name": "TMDB + MovieLens (Dataset Integrado)",
                "total_movies": int(cat.get("peliculas", metrics.get("cohort", {}).get("catalogue_rows", 45433))),
                "total_ratings": int(ml_eda.get("valoraciones", 99810)),
                "total_users": int(ml_eda.get("usuarios", 671)),
                "sparsity_pct": round(float(ml_eda.get("esparsidad_matriz_observada_pct", 98.35)), 2),
            },
            "descriptive_stats": {
                "mean_rating": round(float(desc["mean"]), 2),
                "median_rating": round(float(desc["median"]), 2),
                "mode_rating": mode_rating,
                "std_rating": round(float(desc["std_sample"]), 2),
                "iqr_rating": round(float(desc["q75"] - desc["q25"]), 2),
                "min_rating": round(float(desc["min"]), 2),
                "max_rating": round(float(desc["max"]), 2),
                "prob_rating_ge_4": round(float(sample["high_rating_frequency"]), 4),
                "high_rating_threshold": float(sample.get("high_rating_threshold", 7.0)),
                "rating_scale": "0-10 (TMDB)",
            },
            "rating_distribution": {
                "labels": labels,
                "observed_counts": observed_counts,
                "normal_pdf_scaled": normal_pdf_scaled,
            },
            "hypothesis_test": {
                "title": "Prueba t de Welch (Action vs. Drama)",
                "question": wt["hypothesis_null"],
                "h0": "H₀: μ(Action sin Drama) = μ(Drama sin Action)",
                "h1": "H₁: μ(Action sin Drama) ≠ μ(Drama sin Action)",
                "t_statistic": round(float(wt["statistic_t"]), 2),
                "p_value": f"{wt['p_value']:.2e}",
                "alpha": float(wt["alpha"]),
                "reject_h0": bool(wt["reject_at_alpha"]),
                "mean_group_a": round(float(mean_a), 2),
                "mean_group_b": round(float(mean_b), 2),
                "decision_summary": (
                    f"Se rechaza H₀ (p < 0.05). Las películas de Drama sin Action promedian {mean_b:.2f} "
                    f"frente a {mean_a:.2f} en Action sin Drama (diferencia {diff_ab:+.2f}, g de Hedges = {hedges_g:.2f})."
                ),
            },
            "chi_square_test": {
                "title": "Prueba Chi-Cuadrado de Independencia (Holm)",
                "question": "¿Existe asociación entre el género y alcanzar nota alta TMDB (≥ 7.0)?",
                "chi2_stat": round(float(top_test["statistic"]), 2),
                "p_value": f"{top_test['p_value_holm']:.2e}",
                "reject_h0": bool(top_test.get("reject_after_holm", True)),
                "decision_summary": (
                    f"Asociación confirmada tras corrección Holm en {len(sig_tests)} de {len(genre_tests)} géneros. "
                    f"El mayor contraste ocurre en {top_test['genre']} (χ² = {top_test['statistic']:.2f}, "
                    f"V de Cramér = {top_test['cramers_v']:.3f})."
                ),
            },
            "genre_avg_ratings": genre_avg_ratings,
        }

    if _REAL_MODULE is not None:
        data = _REAL_MODULE.get_probabilistic_summary()
        data["source_mode"] = "real_model"
        return data

    return get_mock_probabilistic_summary()


def run_inference(genre: str, decade: str, popularity_tier: str, user_affinity: str) -> Dict[str, Any]:
    if _CRIS_PREDICTOR is not None:
        vocab = list(_CRIS_PREDICTOR.encoder.specification["genres"])
        mapped_genre = _normalize_genre_for_cris(genre, vocab)

        pop_val = {"Alta": 18.0, "Media": 7.5, "Baja": 2.5}.get(popularity_tier, 7.5)
        runtime_val = {
            "Clásica (<1990)": 112.0,
            "1990s": 115.0,
            "2000s": 108.0,
            "2010s": 118.0,
            "2020s": 124.0,
        }.get(decade, 110.0)
        budget_val = {"Alta": 45_000_000.0, "Media": 18_000_000.0, "Baja": 4_000_000.0}.get(user_affinity, None)

        res = _CRIS_PREDICTOR.predict(
            {
                "genre": mapped_genre,
                "runtime": runtime_val,
                "popularity": pop_val,
                "budget": budget_val,
            }
        )

        # Calcular contribuciones marginales reales por ablación secuencial
        base_prior = float(res["training_prevalence"])
        p_genre = float(
            _CRIS_PREDICTOR.predict(
                {"genre": mapped_genre, "runtime": None, "popularity": None, "budget": None}
            )["probability_high_rating"]
        )
        p_pop = float(
            _CRIS_PREDICTOR.predict(
                {"genre": mapped_genre, "runtime": None, "popularity": pop_val, "budget": None}
            )["probability_high_rating"]
        )
        p_runtime = float(
            _CRIS_PREDICTOR.predict(
                {"genre": mapped_genre, "runtime": runtime_val, "popularity": pop_val, "budget": None}
            )["probability_high_rating"]
        )
        prob = round(float(res["probability_high_rating"]), 4)
        prob_no = round(1.0 - prob, 4)

        if prob >= 0.50:
            decision_label = "Alta Probabilidad (≥ 7.0 TMDB)"
            decision_level = "high"
        elif prob >= 0.30:
            decision_label = "Probabilidad Moderada"
            decision_level = "medium"
        else:
            decision_label = "Baja Probabilidad (< 7.0 TMDB)"
            decision_level = "low"

        explanation = (
            f"El modelo Naive Bayes calibrado ({res['model_id']}) estima {prob * 100:.1f}% de probabilidad "
            f"de calificación alta histórica TMDB (≥ {res['target_rating_threshold']:.1f}/10) para {mapped_genre} "
            f"con popularidad {popularity_tier.lower()}. Nota: representa calificación agregada histórica, no afinidad individual."
        )

        return {
            "source_mode": "real_model",
            "evidence": {
                "genre": genre,
                "decade": decade,
                "popularity_tier": popularity_tier,
                "user_affinity": user_affinity,
            },
            "prob_high_rating": prob,
            "prob_recommended": prob,
            "prob_not_recommended": prob_no,
            "decision_label": decision_label,
            "decision_level": decision_level,
            "explanation": explanation,
            "factor_contributions": [
                {"factor": "Prevalencia Base (≥7.0)", "impact": round(base_prior * 100, 1)},
                {"factor": f"Género ({mapped_genre})", "impact": round((p_genre - base_prior) * 100, 1)},
                {"factor": f"Popularidad ({popularity_tier})", "impact": round((p_pop - p_genre) * 100, 1)},
                {"factor": f"Duración / Era ({decade})", "impact": round((p_runtime - p_pop) * 100, 1)},
                {"factor": f"Escala Presupuesto ({user_affinity})", "impact": round((prob - p_runtime) * 100, 1)},
            ],
        }

    if _REAL_MODULE is not None:
        res = _REAL_MODULE.infer_probability(
            genre=genre,
            decade=decade,
            popularity_tier=popularity_tier,
            user_affinity=user_affinity,
        )
        res["source_mode"] = "real_model"
        return res

    # Motor bayesiano demostrativo determinista (fallback)
    genre_weights = {
        "Drama": 0.10, "Crime": 0.11, "War": 0.12, "Documentary": 0.11,
        "Animation": 0.09, "Mystery": 0.08, "Sci-Fi": 0.07, "Thriller": 0.05,
        "Adventure": 0.05, "Action": 0.04, "Fantasy": 0.04, "Romance": 0.03,
        "Comedy": 0.01, "Children": 0.00, "Horror": -0.06
    }
    decade_weights = {
        "Clásica (<1990)": 0.07,
        "1990s": 0.09,
        "2000s": 0.06,
        "2010s": 0.04,
        "2020s": 0.03
    }
    pop_weights = {"Alta": 0.14, "Media": 0.05, "Baja": -0.07}
    affinity_weights = {"Alta": 0.18, "Media": 0.04, "Baja": -0.14}

    base_prior = 0.48
    g_w = genre_weights.get(genre, 0.04)
    d_w = decade_weights.get(decade, 0.04)
    p_w = pop_weights.get(popularity_tier, 0.0)
    a_w = affinity_weights.get(user_affinity, 0.0)

    prob_rec = max(0.08, min(0.96, round(base_prior + g_w + d_w + p_w + a_w, 4)))
    prob_high = max(0.06, min(0.94, round(prob_rec - 0.04, 4)))
    prob_no = round(1.0 - prob_rec, 4)

    if prob_rec >= 0.72:
        decision_label = "Altamente Recomendable"
        decision_level = "high"
        explanation = (
            f"Dada la evidencia seleccionada ({genre}, {decade}, popularidad {popularity_tier.lower()}), "
            f"la Red Bayesiana estima un {prob_rec*100:.1f}% de probabilidad de satisfacción positiva."
        )
    elif prob_rec >= 0.50:
        decision_label = "Recomendación Moderada"
        decision_level = "medium"
        explanation = (
            f"Existe una probabilidad intermedia ({prob_rec*100:.1f}%) de valoración positiva. "
            f"Conviene complementar con similitud coseno (KNN) para afinar afinidad."
        )
    else:
        decision_label = "Baja Probabilidad de Afinidad"
        decision_level = "low"
        explanation = (
            f"Con la combinación actual, la probabilidad condicional desciende a {prob_rec*100:.1f}%. "
            f"El perfil sugiere explorar géneros o décadas con mayor afinidad histórica."
        )

    return {
        "source_mode": "mock_demo",
        "evidence": {
            "genre": genre,
            "decade": decade,
            "popularity_tier": popularity_tier,
            "user_affinity": user_affinity
        },
        "prob_high_rating": prob_high,
        "prob_recommended": prob_rec,
        "prob_not_recommended": prob_no,
        "decision_label": decision_label,
        "decision_level": decision_level,
        "explanation": explanation,
        "factor_contributions": [
            {"factor": "Prior Base del Catálogo", "impact": round(base_prior * 100, 1)},
            {"factor": f"Género ({genre})", "impact": round(g_w * 100, 1)},
            {"factor": f"Década ({decade})", "impact": round(d_w * 100, 1)},
            {"factor": f"Popularidad ({popularity_tier})", "impact": round(p_w * 100, 1)},
            {"factor": f"Afinidad Usuario ({user_affinity})", "impact": round(a_w * 100, 1)},
        ]
    }
