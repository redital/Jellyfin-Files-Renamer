"""Sorgenti locali (/update-db) e identificazione sul dump titoli di AniDB."""
from __future__ import annotations

import gzip
import os
import re
import time
import unicodedata
import xml.etree.ElementTree as ET
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx

from .config import DATA_DIR, logger
from .models import ParsedMedia

DB_DIR = DATA_DIR / "db"
TITLES_FILE = DB_DIR / "anime-titles.xml"
MAPPING_FILE = DB_DIR / "anime-list.xml"
SOURCES = {
    TITLES_FILE: os.getenv("ANIDB_TITLES_URL", "http://anidb.net/api/anime-titles.xml.gz"),
    MAPPING_FILE: os.getenv(
        "ANIME_LIST_URL",
        "https://raw.githubusercontent.com/Anime-Lists/anime-lists/master/anime-list.xml",
    ),
}
# AniDB blocca chi scarica il dump troppo spesso: al massimo una volta al giorno
MIN_AGE_SECONDS = 24 * 3600


async def update_sources() -> dict[str, str]:
    """Aggiorna i file locali. In caso di errore resta l'ultima copia valida."""
    DB_DIR.mkdir(parents=True, exist_ok=True)
    result: dict[str, str] = {}
    async with httpx.AsyncClient(timeout=120, follow_redirects=True) as client:
        for path, url in SOURCES.items():
            if path.exists() and time.time() - path.stat().st_mtime < MIN_AGE_SECONDS:
                result[path.name] = "recente, non riscaricato"
                continue
            try:
                resp = await client.get(url, headers={"User-Agent": "anime-renamer/1.0"})
                resp.raise_for_status()
                data = resp.content
                if data[:2] == b"\x1f\x8b":
                    data = gzip.decompress(data)
                if len(ET.fromstring(data)) == 0:
                    raise ValueError("file vuoto")
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(data)
                tmp.replace(path)
                result[path.name] = "aggiornato"
            except (httpx.HTTPError, OSError, ET.ParseError, ValueError) as exc:
                logger.error("Aggiornamento di %s fallito: %s", path.name, exc)
                result[path.name] = f"errore: {exc}"
    return result


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).casefold()
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.sub(r"[\W_]+", " ", text).split())


@lru_cache(maxsize=1)
def _load_index(mtime: float) -> tuple[dict[str, set[int]], dict[str, set[str]], dict[int, str]]:
    titles: dict[str, set[int]] = {}
    tokens: dict[str, set[str]] = {}
    main: dict[int, str] = {}
    for anime in ET.parse(TITLES_FILE).getroot():
        aid = int(anime.get("aid"))
        for item in anime:
            if item.get("type") == "main":
                main[aid] = item.text or ""
            key = normalize(item.text or "")
            if not key:
                continue
            titles.setdefault(key, set()).add(aid)
            for token in key.split():
                tokens.setdefault(token, set()).add(key)
    return titles, tokens, main


def _ordinal(n: int) -> str:
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n, 'th')}"


def suffix_variants(query: str) -> list[str]:
    """'titolo 2' -> '2nd season', 'season 2', 'ii'; 'parte' -> 'part'."""
    query = re.sub(r"\bparte\b", "part", query)
    variants = [query]
    match = re.match(r"^(.+?) ([2-9])( part \d+)?$", query)
    if match:
        base, n, part = match.group(1), int(match.group(2)), match.group(3) or ""
        roman = ["ii", "iii", "iv", "v", "vi", "vii", "viii", "ix"][n - 2]
        variants += [f"{base} {s}{part}" for s in (f"{_ordinal(n)} season", f"season {n}", roman)]
    return variants


@lru_cache(maxsize=4096)
def search(query: str, mtime: float, variants: bool, min_score: float, min_gap: float) -> tuple:
    """Restituisce (stato, anidb_id, punteggio, candidati)."""
    titles, tokens, main = _load_index(mtime)
    norm = normalize(query)
    queries = suffix_variants(norm) if variants else [norm]

    def names(aids) -> tuple[str, ...]:
        return tuple(f"{aid}: {main.get(aid, '?')}" for aid in list(aids)[:3])

    for candidate in queries:
        aids = titles.get(candidate)
        if aids:
            if len(aids) == 1:
                return ("ok", next(iter(aids)), 1.0, names(aids))
            return ("da_confermare", None, 1.0, names(sorted(aids)))

    # Ricerca approssimata, limitata ai titoli che condividono le parole piu' rare
    words = sorted((w for w in set(norm.split()) if w in tokens), key=lambda w: len(tokens[w]))
    pool = set().union(*(tokens[w] for w in words[:3])) if words else set()
    best: dict[int, tuple[float, str]] = {}
    for title in pool:
        score = max(SequenceMatcher(None, q, title).ratio() for q in queries)
        for aid in titles[title]:
            if score > best.get(aid, (0.0, ""))[0]:
                best[aid] = (score, title)
    ranked = sorted(best.items(), key=lambda item: -item[1][0])
    if not ranked or ranked[0][1][0] < 0.6:
        return ("assente", None, 0.0, ())

    aid, (score, title) = ranked[0]
    second = ranked[1][1][0] if len(ranked) > 1 else 0.0
    # Numeri diversi = quasi sempre un'altra stagione: mai accettare in automatico
    same_numbers = any(re.findall(r"\d+", q) == re.findall(r"\d+", title) for q in queries)
    sure = score >= min_score and score - second >= min_gap and same_numbers
    return (
        "ok" if sure else "da_confermare",
        aid if sure else None,
        round(score, 3),
        names(a for a, _ in ranked[:3]),
    )


def identify(parsed: ParsedMedia, cfg: dict[str, Any]) -> ParsedMedia:
    if not TITLES_FILE.exists():
        logger.warning("Dump AniDB assente: esegui POST /update-db")
        return parsed
    status, aid, score, candidates = search(
        parsed.query_title or parsed.titolo,
        TITLES_FILE.stat().st_mtime,
        bool(cfg.get("enable_suffix_variants", True)),
        float(cfg.get("min_score", 0.9)),
        float(cfg.get("min_gap", 0.05)),
    )
    return parsed.model_copy(
        update={
            "anidb_id": aid,
            "match_status": status,
            "match_score": score,
            "match_candidates": list(candidates),
        }
    )
