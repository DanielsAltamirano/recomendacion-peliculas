import asyncio
import os
import re
from typing import Optional, Dict, Any
import httpx
from dotenv import load_dotenv

load_dotenv()

TMDB_API_KEY = os.getenv("TMDB_API_KEY", "").strip()
TMDB_IMG_BASE = "https://image.tmdb.org/t/p/w500"
_POSTER_CACHE: Dict[int, Dict[str, Optional[str]]] = {}
_RESOLVED_POSTER_CACHE: Dict[str, Optional[str]] = {}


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


def _clean_title_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


async def resolve_live_poster(
    tmdb_id: Optional[int],
    title: str,
    year: Optional[int] = None,
    imdb_id: Optional[str] = None,
) -> Optional[str]:
    """
    Recupera una carátula vigente cuando la URL histórica de 2017 falla (404).
    Prioridad: 1) TMDB API v3 (si hay TMDB_API_KEY), 2) Lookup exacto 1-a-1 por imdb_id,
    3) Búsqueda por título + año en el índice público de IMDb/Amazon CDN (sin llave).
    """
    clean_title = (title or "").strip()
    if not clean_title and not imdb_id:
        return None

    clean_imdb = (imdb_id or "").strip() if imdb_id else None
    if not clean_imdb and tmdb_id:
        try:
            from backend.services.catalog_service import get_imdb_id_by_tmdb

            clean_imdb = get_imdb_id_by_tmdb(int(tmdb_id))
        except Exception:
            clean_imdb = None

    cache_key = f"{clean_imdb or ''}|{tmdb_id or ''}|{clean_title.lower()}|{year or ''}"
    if cache_key in _RESOLVED_POSTER_CACHE:
        return _RESOLVED_POSTER_CACHE[cache_key]

    if TMDB_API_KEY and tmdb_id:
        meta = await fetch_tmdb_metadata(int(tmdb_id))
        if meta.get("poster_url"):
            _RESOLVED_POSTER_CACHE[cache_key] = meta["poster_url"]
            return meta["poster_url"]

    resolved: Optional[str] = None
    try:
        async with httpx.AsyncClient(timeout=4.5) as client:
            # Lookup exacto por imdb_id (tt...)
            if clean_imdb and clean_imdb.startswith("tt"):
                imdb_url = f"https://v3.sg.media-imdb.com/suggestion/{clean_imdb[0]}/{clean_imdb}.json"
                resp = await client.get(imdb_url)
                if resp.status_code == 200:
                    items = resp.json().get("d", [])
                    exact = next(
                        (
                            item
                            for item in items
                            if str(item.get("id") or "") == clean_imdb and (item.get("i") or {}).get("imageUrl")
                        ),
                        None,
                    )
                    if exact is None and items:
                        exact = next((item for item in items if (item.get("i") or {}).get("imageUrl")), None)
                    if exact:
                        resolved = str(exact["i"]["imageUrl"]).replace("._V1_.", "._V1_QL75_UX500_.")

            # Respaldo por título + año si no hubo match directo por imdb_id
            if not resolved and clean_title:
                slug = re.sub(r"[^a-z0-9]+", "_", clean_title.lower()).strip("_")[:45]
                if slug:
                    url = f"https://v3.sg.media-imdb.com/suggestion/{slug[0]}/{slug}.json"
                    resp = await client.get(url)
                    if resp.status_code == 200:
                        items = resp.json().get("d", [])
                        target_tokens = _clean_title_tokens(clean_title)
                        best_score = -1.0
                        best_img: Optional[str] = None

                        for item in items:
                            item_id = str(item.get("id") or "")
                            if not item_id.startswith("tt"):
                                continue
                            img_url = (item.get("i") or {}).get("imageUrl")
                            cand_title = str(item.get("l") or "")
                            if not img_url or not cand_title:
                                continue

                            cand_tokens = _clean_title_tokens(cand_title)
                            if not cand_tokens or not target_tokens:
                                continue
                            overlap = len(target_tokens & cand_tokens) / max(len(target_tokens), len(cand_tokens))
                            if overlap < 0.45:
                                continue

                            score = overlap * 10.0
                            if cand_title.lower() == clean_title.lower():
                                score += 5.0
                            if str(item.get("qid") or "") in {"movie", "tvMovie", "video"}:
                                score += 2.0

                            cand_year = item.get("y")
                            if year and isinstance(cand_year, int):
                                diff = abs(cand_year - int(year))
                                if diff == 0:
                                    score += 5.0
                                elif diff <= 2:
                                    score += 2.5
                                elif diff > 8:
                                    score -= 3.5

                            if score > best_score:
                                best_score = score
                                best_img = str(img_url)

                        if best_img and best_score >= 6.0:
                            resolved = best_img.replace("._V1_.", "._V1_QL75_UX500_.")
    except Exception:
        resolved = None

    _RESOLVED_POSTER_CACHE[cache_key] = resolved
    return resolved


def is_tmdb_configured() -> bool:
    return bool(TMDB_API_KEY)
