from pathlib import Path
from typing import Optional
from fastapi import FastAPI, Query, Request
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
    TranslateRequest,
    TranslateResponse,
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
from backend.services.catalog_service import (
    get_full_catalog_count,
    query_catalog,
)
from backend.services.probabilistic_adapter import (
    is_probabilistic_connected,
    get_summary,
    run_inference,
)
from backend.services.tmdb_service import (
    enrich_movies_with_tmdb,
    is_tmdb_configured,
    resolve_live_poster,
)
from backend.services.translation_service import translate_text_es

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


@app.middleware("http")
async def no_cache_frontend_assets(request: Request, call_next):
    """Evita que el navegador sirva versiones cacheadas de módulos JS, CSS o HTML."""
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith("/js/") or path.startswith("/css/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return response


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
    return {"count": len(movies), "total_catalog": get_full_catalog_count(), "movies": movies}


@app.get("/api/catalog")
async def get_full_catalog(
    q: Optional[str] = Query(None, description="Búsqueda por título o año"),
    genre: Optional[str] = Query(None, description="Filtrar por categoría/género"),
    sort: str = Query(
        "popular_desc",
        description="Orden: popular_desc | rating_desc | rating_asc | alpha_asc | alpha_desc | year_desc",
    ),
    watch_filter: str = Query("all", description="Filtro vistas: all | watched | unwatched"),
    watched_ids: Optional[str] = Query(None, description="IDs vistos separados por coma"),
    page: int = Query(1, ge=1),
    page_size: int = Query(30, ge=10, le=60),
):
    parsed_watched = []
    if watched_ids:
        for part in watched_ids.split(","):
            part = part.strip()
            if part.lstrip("-").isdigit():
                parsed_watched.append(int(part))

    res = query_catalog(
        q=q,
        genre=genre,
        sort=sort,
        watch_filter=watch_filter,
        watched_ids=parsed_watched,
        page=page,
        page_size=page_size,
    )
    res["movies"] = await enrich_movies_with_tmdb(res["movies"])
    return res


@app.get("/api/poster")
async def get_live_poster(
    title: str = Query(..., min_length=1),
    tmdb_id: Optional[int] = Query(None),
    imdb_id: Optional[str] = Query(None),
    year: Optional[int] = Query(None),
):
    url = await resolve_live_poster(tmdb_id=tmdb_id, title=title, year=year, imdb_id=imdb_id)
    return {"poster_url": url}


@app.post("/api/recommendations", response_model=RecommendationResponse)
async def create_recommendations(payload: RecommendationRequest):
    result = recommend_movies(
        movie_id=payload.movie_id,
        favorite_genres=payload.favorite_genres,
        strategy=payload.strategy,
        top_k=payload.top_k,
        era_preference=payload.era_preference,
        liked_movie_ids=payload.liked_movie_ids,
        disliked_movie_ids=payload.disliked_movie_ids,
        exclude_movie_ids=payload.exclude_movie_ids,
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


@app.post("/api/translate", response_model=TranslateResponse)
async def translate_synopsis(payload: TranslateRequest):
    return await translate_text_es(
        text=payload.text,
        source_lang=payload.source_lang,
        target_lang=payload.target_lang,
    )


# Servir archivos estáticos del frontend
if FRONTEND_DIR.exists():
    app.mount("/css", StaticFiles(directory=FRONTEND_DIR / "css"), name="css")
    app.mount("/js", StaticFiles(directory=FRONTEND_DIR / "js"), name="js")


@app.get("/")
async def serve_index():
    return FileResponse(FRONTEND_DIR / "index.html")
