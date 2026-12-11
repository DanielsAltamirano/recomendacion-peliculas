"""
Paquete de modelos de Ciencia de Datos.

Contratos esperados para integración automática con el backend:
- Cristian (`cris`): src/models/probabilistic.py
  * get_probabilistic_summary() -> dict
  * infer_probability(genre: str, decade: str, popularity_tier: str, user_affinity: str) -> dict

- Juan Manuel (`juanma`): src/models/ml_recommender.py
  * get_catalog(query: str | None = None, genre: str | None = None, limit: int = 50) -> list[dict]
  * get_recommendations(movie_id: int | None, genres: list[str], strategy: str, top_k: int) -> dict
  * get_evaluation_metrics() -> dict
  * predict_movie_outcome(genre: str, year: int, vote_count: int, prior_rating: float) -> dict
"""
