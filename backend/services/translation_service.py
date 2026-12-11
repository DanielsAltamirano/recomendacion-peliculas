"""
Servicio asíncrono de traducción de sinopsis EN -> ES con caché en memoria
y respaldo automático entre proveedores gratuitos sin llave.
"""
from __future__ import annotations

from typing import Any, Dict

import httpx

_TRANSLATION_CACHE: Dict[str, str] = {}


async def translate_text_es(
    text: str,
    source_lang: str = "en",
    target_lang: str = "es",
) -> Dict[str, Any]:
    """Traduce un texto al español usando Google GTX y respaldo MyMemory, con caché en memoria."""
    clean_text = (text or "").strip()
    if not clean_text:
        return {
            "translated_text": "",
            "cached": False,
            "provider": "fallback",
            "ok": False,
        }

    src = (source_lang or "en").strip().lower()
    tgt = (target_lang or "es").strip().lower()
    cache_key = f"{src}|{tgt}|{clean_text}"

    if cache_key in _TRANSLATION_CACHE:
        return {
            "translated_text": _TRANSLATION_CACHE[cache_key],
            "cached": True,
            "provider": "cache",
            "ok": True,
        }

    # Proveedor primario: Google Translate GTX público
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(
                "https://translate.googleapis.com/translate_a/single",
                params={
                    "client": "gtx",
                    "sl": src,
                    "tl": tgt,
                    "dt": "t",
                    "q": clean_text,
                },
            )
            if resp.status_code == 200:
                payload = resp.json()
                if isinstance(payload, list) and payload and isinstance(payload[0], list):
                    translated = "".join(
                        str(part[0]) for part in payload[0] if isinstance(part, list) and part and part[0]
                    ).strip()
                    if translated:
                        _TRANSLATION_CACHE[cache_key] = translated
                        return {
                            "translated_text": translated,
                            "cached": False,
                            "provider": "google_gtx",
                            "ok": True,
                        }
    except Exception:
        pass

    # Respaldo automático: MyMemory
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(
                "https://api.mymemory.translated.net/get",
                params={
                    "q": clean_text[:500],
                    "langpair": f"{src}|{tgt}",
                },
            )
            if resp.status_code == 200:
                payload = resp.json()
                translated = str((payload.get("responseData") or {}).get("translatedText") or "").strip()
                if translated and translated.upper() != "QUERY LENGTH LIMIT EXCEEDED":
                    _TRANSLATION_CACHE[cache_key] = translated
                    return {
                        "translated_text": translated,
                        "cached": False,
                        "provider": "mymemory",
                        "ok": True,
                    }
    except Exception:
        pass

    return {
        "translated_text": clean_text,
        "cached": False,
        "provider": "fallback",
        "ok": False,
    }
