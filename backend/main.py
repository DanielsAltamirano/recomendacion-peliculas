from pathlib import Path
from typing import Optional
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from backend.schemas import (
    RecommendationRequest,
    RecommendationResponse,
    ProbabilisticInferenceRequest,
    ProbabilisticInferenceResponse,
    MLPredictionRequest,
    MLPredictionResponse,
)
from backend.services.ml_adapter import (
    is_ml_connected,
    get_catalog_count,
    list_catalog,
    list_genres,
    recommend_movies,
    get_evaluation,
    predict_outcome,
)
from backend.services.probabilistic_adapter import (
    is_probabilistic_connected,
    get_summary,
    run_inference,
)
from backend.services.tmdb_service import (
    enrich_movies_with_tmdb,
    is_tmdb_configured,
)

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(
    title="Cine Plus · API de Recomendación de Películas",
    description="API de recomendación inteligente de películas, análisis probabilístico y predicción ML.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health_check():
    """Informa al dashboard qué módulos reales están ya integrados desde las ramas del equipo."""
    return {
        "status": "ok",
        "modules": {
            "frontend_api": {"owner": "Daniels", "branch": "daniels", "connected": True},
            "probabilistic_model": {"owner": "Cristian", "branch": "cris", "connected": is_probabilistic_connected()},
            "ml_recommender": {"owner": "Juan Manuel", "branch": "juanma", "connected": is_ml_connected()},
            "tmdb_posters": {"configured": is_tmdb_configured(), "fallback_active": not is_tmdb_configured()},
        },
    }


@app.get("/api/genres")
async def get_genres():
    return {"genres": list_genres()}


@app.get("/api/movies")
async def get_movies(
    q: Optional[str] = Query(None, description="Búsqueda por título o año"),
    genre: Optional[str] = Query(None, description="Filtrar por género"),
    limit: int = Query(30, ge=1, le=200),
):
    movies = list_catalog(query=q, genre=genre, limit=limit)
    movies = await enrich_movies_with_tmdb(movies)
    return {"count": len(movies), "total_catalog": get_catalog_count(), "movies": movies}


@app.post("/api/recommendations", response_model=RecommendationResponse)
async def create_recommendations(payload: RecommendationRequest):
    result = recommend_movies(
        movie_id=payload.movie_id,
        favorite_genres=payload.favorite_genres,
        strategy=payload.strategy,
        top_k=payload.top_k,
    )
    result["recommendations"] = await enrich_movies_with_tmdb(result["recommendations"])
    if result.get("seed_movie"):
        enriched_seed = await enrich_movies_with_tmdb([result["seed_movie"]])
        result["seed_movie"] = enriched_seed[0]
    return result


@app.get("/api/probabilistic/summary")
async def probabilistic_summary():
    return get_summary()


@app.post("/api/probabilistic/infer", response_model=ProbabilisticInferenceResponse)
async def probabilistic_infer(payload: ProbabilisticInferenceRequest):
    return run_inference(
        genre=payload.genre,
        decade=payload.decade,
        popularity_tier=payload.popularity_tier,
        user_affinity=payload.user_affinity,
    )


@app.get("/api/ml/evaluation")
async def ml_evaluation():
    return get_evaluation()


@app.post("/api/ml/predict", response_model=MLPredictionResponse)
async def ml_predict(payload: MLPredictionRequest):
    return predict_outcome(
        genre=payload.genre,
        year=payload.year,
        vote_count=payload.vote_count,
        avg_genre_rating=payload.avg_genre_rating,
    )


# Servir archivos estáticos del frontend
if FRONTEND_DIR.exists():
    app.mount("/css", StaticFiles(directory=FRONTEND_DIR / "css"), name="css")
    app.mount("/js", StaticFiles(directory=FRONTEND_DIR / "js"), name="js")


@app.get("/")
async def serve_index():
    return FileResponse(FRONTEND_DIR / "index.html")
