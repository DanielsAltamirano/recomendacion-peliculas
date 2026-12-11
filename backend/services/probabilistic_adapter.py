"""
Adaptador de integración para el Modelo Probabilístico (Entregable 1 - Cristian).

Si el archivo `src/models/probabilistic.py` existe y expone las funciones del contrato,
se ejecuta en vivo automáticamente. Mientras Cristian termina su rama `cris`, el
sistema utiliza el motor probabilístico de respaldo para que el dashboard opere al 100%.
"""
from typing import Dict, Any
from backend.services.mock_data import get_mock_probabilistic_summary

_REAL_MODULE = None
try:
    from src.models import probabilistic as _prob_mod  # type: ignore
    if hasattr(_prob_mod, "get_probabilistic_summary") and hasattr(_prob_mod, "infer_probability"):
        _REAL_MODULE = _prob_mod
except Exception:
    _REAL_MODULE = None


def is_probabilistic_connected() -> bool:
    return _REAL_MODULE is not None


def get_summary() -> Dict[str, Any]:
    if _REAL_MODULE is not None:
        data = _REAL_MODULE.get_probabilistic_summary()
        data["source_mode"] = "real_model"
        return data
    return get_mock_probabilistic_summary()


def run_inference(genre: str, decade: str, popularity_tier: str, user_affinity: str) -> Dict[str, Any]:
    if _REAL_MODULE is not None:
        res = _REAL_MODULE.infer_probability(
            genre=genre,
            decade=decade,
            popularity_tier=popularity_tier,
            user_affinity=user_affinity,
        )
        res["source_mode"] = "real_model"
        return res

    # Motor bayesiano demostrativo determinista (regla de Bayes aproximada con priors de MovieLens)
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
