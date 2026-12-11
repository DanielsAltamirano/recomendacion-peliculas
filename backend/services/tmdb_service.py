import asyncio
import os
from typing import Optional, Dict, Any
import httpx
from dotenv import load_dotenv

load_dotenv()

TMDB_API_KEY = os.getenv("TMDB_API_KEY", "").strip()
TMDB_IMG_BASE = "https://image.tmdb.org/t/p/w500"
_POSTER_CACHE: Dict[int, Dict[str, Optional[str]]] = {}


async def fetch_tmdb_metadata(tmdb_id: Optional[int]) -> Dict[str, Optional[str]]:
    """
    Obtiene póster y sinopsis desde TMDB API si TMDB_API_KEY está configurada.
    Si no existe API Key o hay error de red, devuelve valores None para que
    el frontend active el respaldo visual automático (carátula SVG cinematográfica).
    """
    if not tmdb_id or not TMDB_API_KEY:
        return {"poster_url": None, "synopsis": None}

    if tmdb_id in _POSTER_CACHE:
        return _POSTER_CACHE[tmdb_id]

    url = f"https://api.themoviedb.org/3/movie/{tmdb_id}"
    params = {"api_key": TMDB_API_KEY, "language": "es-MX"}

    try:
        async with httpx.AsyncClient(timeout=3.5) as client:
            resp = await client.get(url, params=params)
            if resp.status_code == 200:
                data = resp.json()
                poster_path = data.get("poster_path")
                overview = data.get("overview") or None
                result = {
                    "poster_url": f"{TMDB_IMG_BASE}{poster_path}" if poster_path else None,
                    "synopsis": overview,
                }
                _POSTER_CACHE[tmdb_id] = result
                return result
    except Exception:
        pass

    fallback = {"poster_url": None, "synopsis": None}
    _POSTER_CACHE[tmdb_id] = fallback
    return fallback


async def enrich_movies_with_tmdb(movies: list[Dict[str, Any]]) -> list[Dict[str, Any]]:
    """Enriquece una lista de películas con metadata TMDB sin bloquear ni lanzar errores."""
    enriched: list[Dict[str, Any]] = []
    pending_indices: list[int] = []

    for idx, m in enumerate(movies):
        item = dict(m)
        if not item.get("poster_url") and item.get("poster_path"):
            poster_path = str(item["poster_path"]).strip()
            if poster_path.startswith(("http://", "https://")):
                item["poster_url"] = poster_path
            elif poster_path:
                normalized = poster_path if poster_path.startswith("/") else f"/{poster_path}"
                item["poster_url"] = f"{TMDB_IMG_BASE}{normalized}"

        enriched.append(item)
        if TMDB_API_KEY and item.get("tmdbId") and not item.get("poster_url"):
            pending_indices.append(idx)

    if not TMDB_API_KEY or not pending_indices:
        return enriched

    sem = asyncio.Semaphore(8)

    async def _enrich_item(index: int) -> None:
        item = enriched[index]
        async with sem:
            meta = await fetch_tmdb_metadata(int(item["tmdbId"]))
        if meta.get("poster_url"):
            item["poster_url"] = meta["poster_url"]
        if meta.get("synopsis") and not item.get("synopsis"):
            item["synopsis"] = meta["synopsis"]

    await asyncio.gather(*(_enrich_item(idx) for idx in pending_indices))
    return enriched


def is_tmdb_configured() -> bool:
    return bool(TMDB_API_KEY)
