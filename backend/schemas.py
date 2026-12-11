from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class MovieItem(BaseModel):
    movieId: int
    title: str
    year: int
    genres: List[str]
    avg_rating: float = Field(..., ge=0.0, le=5.0)
    vote_count: int = Field(..., ge=0)
    tmdbId: Optional[int] = None
    imdbId: Optional[str] = None
    poster_url: Optional[str] = None
    synopsis: Optional[str] = None
    similarity_score: Optional[float] = Field(None, ge=0.0, le=1.0)
    predicted_rating: Optional[float] = Field(None, ge=0.0, le=5.0)
    prob_like: Optional[float] = Field(None, ge=0.0, le=1.0)
    reason: Optional[str] = None


class RecommendationRequest(BaseModel):
    movie_id: Optional[int] = Field(None, description="ID de película base seleccionada por el usuario")
    favorite_genres: List[str] = Field(default_factory=list, description="Lista de géneros preferidos")
    strategy: str = Field("knn_cosine", description="Estrategia: knn_cosine | content | baseline")
    top_k: int = Field(10, ge=5, le=20, description="Cantidad de recomendaciones (5 a 20)")
    era_preference: str = Field(
        "auto",
        description="Preferencia de época: auto | modern_2000 | recent_2010 | classics | all",
    )
    liked_movie_ids: List[int] = Field(
        default_factory=list,
        description="IDs marcados con Me gusta por el perfil activo",
    )
    disliked_movie_ids: List[int] = Field(
        default_factory=list,
        description="IDs marcados con No me gusta por el perfil activo",
    )
    exclude_movie_ids: List[int] = Field(
        default_factory=list,
        description="IDs adicionales a excluir (ej. películas ya vistas)",
    )


class RecommendationResponse(BaseModel):
    strategy: str
    strategy_label: str
    source_mode: str
    seed_movie: Optional[MovieItem] = None
    applied_genres: List[str] = Field(default_factory=list)
    recommendations: List[MovieItem]
    catalog_coverage: float


class ProbabilisticInferenceRequest(BaseModel):
    genre: str = Field(..., description="Género principal (ej. Sci-Fi, Drama, Action)")
    decade: str = Field(..., description="Década (ej. 1990s, 2000s, 2010s, Clásica)")
    popularity_tier: str = Field(..., description="Nivel de popularidad: Alta | Media | Baja")
    user_affinity: str = Field("Alta", description="Afinidad histórica del usuario: Alta | Media | Baja")


class ProbabilisticInferenceResponse(BaseModel):
    source_mode: str
    evidence: Dict[str, str]
    prob_high_rating: float
    prob_recommended: float
    prob_not_recommended: float
    decision_label: str
    decision_level: str  # high | medium | low
    explanation: str
    factor_contributions: List[Dict[str, Any]]


class MLPredictionRequest(BaseModel):
    genre: str = Field(..., description="Género principal de la película")
    year: int = Field(2015, ge=1920, le=2030)
    vote_count: int = Field(120, ge=1, le=50000)
    avg_genre_rating: float = Field(3.7, ge=0.5, le=5.0)


class MLPredictionResponse(BaseModel):
    source_mode: str
    predicted_rating: float
    predicted_class: str
    class_probability: float
    confidence_interval: List[float]
    decision_rule_path: List[str]
    model_used: str


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2500, description="Texto o sinopsis a traducir")
    source_lang: str = Field("en", description="Idioma origen")
    target_lang: str = Field("es", description="Idioma destino")


class TranslateResponse(BaseModel):
    translated_text: str
    cached: bool
    provider: str
    ok: bool
