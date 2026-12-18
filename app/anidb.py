"""Sorgenti locali (/update-db) e identificazione sul dump titoli + mapping AniDB."""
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
from typing import Any, Awaitable, Callable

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

# Priorità dei tipi di titolo nel dump AniDB (main > official > synonym > short)
TITLE_TYPE_WEIGHT = {
    "main": 3,
    "official": 2,
    "syn": 1,
    "short": 0,
}

# Callback LLM: async def fn(parsed, candidates) -> tuple[int | None, str | None]
LLMResolver = Callable[[ParsedMedia, list[str]], Awaitable[tuple[int | None, str | None]]]


async def update_sources() -> dict[str, str]:
    """Aggiorna i file locali. In caso di errore resta l'ultima copia valida."""
    DB_DIR.mkdir(parents=True, exist_ok=True)
    result: dict[str, str] = {}
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:133.0) Gecko/20100101 Firefox/133.0"
    }
    async with httpx.AsyncClient(timeout=120, follow_redirects=True, headers=headers) as client:
        for path, url in SOURCES.items():
            if path.exists() and time.time() - path.stat().st_mtime < MIN_AGE_SECONDS:
                result[path.name] = "recente, non riscaricato"
                continue
            try:
                resp = await client.get(url)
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
def _load_mapping(mtime: float) -> dict[int, dict[str, Any]]:
    """
    Legge anime-list.xml e indicizza per anidbid:
      {aid: {"tvdbid": str|None, "tmdbid": str|None, "season": int|None, "offset": int}}
    """
    if not MAPPING_FILE.exists():
        return {}
    mapping: dict[int, dict[str, Any]] = {}
    for anime in ET.parse(MAPPING_FILE).getroot():
        aid_raw = anime.get("anidbid")
        if not aid_raw or not aid_raw.isdigit():
            continue
        aid = int(aid_raw)
        season_raw = anime.get("defaulttvdbseason", "")
        season = int(season_raw) if season_raw.isdigit() else None
        offset_raw = anime.get("episodeoffset", "0")
        offset = int(offset_raw) if offset_raw.isdigit() else 0
        mapping[aid] = {
            "tvdbid": anime.get("tvdbid") if anime.get("tvdbid", "").isdigit() else None,
            "tmdbid": anime.get("tmdbid") if anime.get("tmdbid", "").isdigit() else None,
            "season": season,
            "offset": offset,
        }
    return mapping


@lru_cache(maxsize=1)
def _load_index(
    mtime: float,
) -> tuple[dict[str, dict[int, int]], dict[str, set[str]], dict[int, str]]:
    titles: dict[str, dict[int, int]] = {}
    tokens: dict[str, set[str]] = {}
    main: dict[int, str] = {}

    for anime in ET.parse(TITLES_FILE).getroot():
        aid = int(anime.get("aid"))
        for item in anime:
            t_type = item.get("type", "syn")
            if t_type == "main":
                main[aid] = item.text or ""
            key = normalize(item.text or "")
            if not key:
                continue

            weight = TITLE_TYPE_WEIGHT.get(t_type, 1)
            aid_map = titles.setdefault(key, {})
            if weight > aid_map.get(aid, -1):
                aid_map[aid] = weight

            for token in key.split():
                tokens.setdefault(token, set()).add(key)

    return titles, tokens, main


def _ordinal(n: int) -> str:
    suffix = {1: "st", 2: "nd", 3: "rd"}.get(n, "th")
    return f"{n}{suffix}"


def _extract_query_base_and_season(norm_query: str) -> tuple[str, int | None, int | None]:
    """
    Estrae eventuale stagione/parte finale dalla query normalizzata.
    Es: 'attack on titan 4 part 2' -> ('attack on titan', 4, 2)
        'dr stone 2'               -> ('dr stone', 2, None)
        'gintama'                  -> ('gintama', None, None)
    """
    q = re.sub(r"\bparte\b", "part", norm_query)
    # Pattern: "<titolo> <stagione 2-9> [part <parte>]"
    m = re.match(r"^(.+?)\s+(?:season\s+|s)?([2-9])(?:\s+part\s+(\d+))?$", q)
    if m:
        return m.group(1), int(m.group(2)), int(m.group(3)) if m.group(3) else None
    # Pattern: "<titolo> part <parte>" (es. "Jujutsu Kaisen Parte 2")
    m_part = re.match(r"^(.+?)\s+part\s+(\d+)$", q)
    if m_part:
        return m_part.group(1), None, int(m_part.group(2))
    return q, None, None


def suffix_variants(query: str) -> list[str]:
    """'titolo 2' -> '2nd season', 'season 2', 'ii', più il titolo base per agganciare tutte le stagioni via mapping."""
    query = re.sub(r"\bparte\b", "part", query)
    variants = [query]
    match = re.match(r"^(.+?) ([2-9])( part \d+)?$", query)
    if match:
        base, n, part = match.group(1), int(match.group(2)), match.group(3) or ""
        roman = ["ii", "iii", "iv", "v", "vi", "vii", "viii", "ix"][n - 2]
        variants += [f"{base} {s}{part}" for s in (f"{_ordinal(n)} season", f"season {n}", roman)]
        # Aggiunge anche il titolo base senza numero per trovare la serie su anime-list.xml
        if base not in variants:
            variants.append(base)
    return variants


def _compute_similarity(q: str, title: str) -> tuple[float, bool]:
    q_nums = re.findall(r"\d+", q)

    if title.startswith(q + " ") and (len(q.split()) >= 2 or len(q) >= 6):
        remainder = title[len(q) + 1 :]
        rem_nums = re.findall(r"\d+", remainder)
        prefix_score = 0.92 if not rem_nums else 0.85
        same_nums = q_nums == re.findall(r"\d+", title[: len(q)])
        return prefix_score, same_nums

    score = SequenceMatcher(None, q, title).ratio()
    same_nums = q_nums == re.findall(r"\d+", title)
    return score, same_nums


def _format_candidate(aid: int, main: dict[int, str], mapping: dict[int, dict[str, Any]]) -> str:
    title = main.get(aid, "?")
    meta = mapping.get(aid)
    if not meta:
        return f"{aid}: {title}"
    parts = []
    if meta.get("tvdbid"):
        parts.append(f"tvdb:{meta['tvdbid']}")
    if meta.get("season") is not None:
        parts.append(f"S{meta['season']}")
    if meta.get("offset"):
        parts.append(f"offset:{meta['offset']}")
    tag = f" [{' '.join(parts)}]" if parts else ""
    return f"{aid}: {title}{tag}"


@lru_cache(maxsize=4096)
def search(
    query: str,
    mtime: float,
    map_mtime: float,
    variants: bool,
    min_score: float,
    min_gap: float,
) -> tuple:
    """Restituisce (stato, anidb_id, punteggio, candidati)."""
    titles, tokens, main = _load_index(mtime)
    mapping = _load_mapping(map_mtime)
    norm = normalize(query)
    base_q, target_season, target_part = _extract_query_base_and_season(norm)
    queries = suffix_variants(norm) if variants else [norm]

    def fmt(aids) -> tuple[str, ...]:
        return tuple(_format_candidate(a, main, mapping) for a in list(aids)[:6])

    # 1. Ricerca esatta con pesi + disambiguazione tramite anime-list.xml
    for candidate in queries:
        aid_weights = titles.get(candidate)
        if not aid_weights:
            continue

        # Espande tutti gli aid collegati allo stesso tvdbid per pescare la stagione giusta
        expanded_aids = dict(aid_weights)
        if target_season is not None and mapping:
            tvdb_ids = {mapping[a]["tvdbid"] for a in aid_weights if a in mapping and mapping[a]["tvdbid"]}
            if tvdb_ids:
                for m_aid, m_info in mapping.items():
                    if m_info["tvdbid"] in tvdb_ids and m_info["season"] == target_season:
                        expanded_aids.setdefault(m_aid, 3)

        # Filtra per stagione se target_season è esplicito (es. "Demon Slayer 2" -> season=2)
        if target_season is not None and mapping:
            season_matches = [
                a for a in expanded_aids if mapping.get(a, {}).get("season") == target_season
            ]
            if len(season_matches) == 1 and target_part is None:
                return ("ok", season_matches[0], 1.0, fmt(season_matches))
            if len(season_matches) > 1:
                # Più parti nella stessa stagione (es. AoT S4 part 1/2): passa all'LLM con offset
                ordered = sorted(season_matches, key=lambda a: (mapping.get(a, {}).get("offset", 0), a))
                return ("da_confermare", None, 0.99, fmt(ordered))

        # Se era il fallback sul solo titolo base senza stagione trovata, non accettare la S1
        if candidate == base_q and target_season is not None:
            continue

        if len(aid_weights) == 1:
            aid = next(iter(aid_weights))
            return ("ok", aid, 1.0, fmt([aid]))

        ranked_exact = sorted(aid_weights.items(), key=lambda x: (-x[1], x[0]))
        top_aid, top_w = ranked_exact[0]
        second_w = ranked_exact[1][1]

        if top_w > second_w:
            return ("ok", top_aid, 1.0, fmt(a for a, _ in ranked_exact))

        # Tie-breaker per punteggiatura (es. 'Gintama' vs 'Gintama.' / 'Gintama`')
        exact_str = [
            a for a, w in ranked_exact
            if w == top_w and main.get(a, "").casefold() == query.strip().casefold()
        ]
        if len(exact_str) == 1:
            return ("ok", exact_str[0], 1.0, fmt(a for a, _ in ranked_exact))

        return ("da_confermare", None, 1.0, fmt(a for a, _ in ranked_exact))

    # 2. Ricerca fuzzy + prefix match
    words = sorted((w for w in set(norm.split()) if w in tokens), key=lambda w: len(tokens[w]))
    pool = set().union(*(tokens[w] for w in words[:3])) if words else set()

    best: dict[int, tuple[float, int, bool]] = {}
    for title in pool:
        best_q_score = 0.0
        best_q_nums_ok = False
        for q in queries:
            if q == base_q and target_season is not None:
                continue  # Evita che il titolo base senza numero dia falsi positivi sulla S1
            sc, nums_ok = _compute_similarity(q, title)
            if sc > best_q_score or (sc == best_q_score and nums_ok and not best_q_nums_ok):
                best_q_score = sc
                best_q_nums_ok = nums_ok

        for aid, t_weight in titles[title].items():
            prev = best.get(aid, (0.0, -1, False))
            if (best_q_score, t_weight) > (prev[0], prev[1]):
                best[aid] = (best_q_score, t_weight, best_q_nums_ok)

    ranked = sorted(best.items(), key=lambda item: (-item[1][0], -item[1][1], item[0]))
    if not ranked or ranked[0][1][0] < 0.60:
        return ("assente", None, 0.0, ())

    aid, (score, _, same_numbers) = ranked[0]
    second = ranked[1][1][0] if len(ranked) > 1 else 0.0
    sure = score >= min_score and (score - second) >= min_gap and same_numbers

    return (
        "ok" if sure else "da_confermare",
        aid if sure else None,
        round(score, 3),
        fmt(a for a, _ in ranked[:6]),
    )


async def llm_disambiguate(
    parsed: ParsedMedia, candidates: list[str], cfg: dict[str, Any]
) -> tuple[int | None, str | None]:
    """
    Scheletro LLM a due vie:
      - Ritorna (anidb_id, None) se sceglie uno dei candidati
      - Ritorna (None, "Nuovo Titolo") se suggerisce il titolo ufficiale AniDB per un secondo search()
    """
    custom_resolver: LLMResolver | None = cfg.get("llm_resolver")
    if custom_resolver is not None:
        return await custom_resolver(parsed, candidates)

    logger.debug("LLM fallback non configurato per '%s' (candidati: %s)", parsed.titolo, candidates)
    return None, None


async def identify(parsed: ParsedMedia, cfg: dict[str, Any]) -> ParsedMedia:
    if not TITLES_FILE.exists():
        logger.warning("Dump AniDB assente: esegui POST /update-db")
        return parsed

    t_mtime = TITLES_FILE.stat().st_mtime
    m_mtime = MAPPING_FILE.stat().st_mtime if MAPPING_FILE.exists() else 0.0
    variants = bool(cfg.get("enable_suffix_variants", True))
    min_score = float(cfg.get("min_score", 0.90))
    min_gap = float(cfg.get("min_gap", 0.05))

    status, aid, score, candidates = search(
        parsed.query_title or parsed.titolo,
        t_mtime,
        m_mtime,
        variants,
        min_score,
        min_gap,
    )
    cand_list = list(candidates)

    if status != "ok" and cfg.get("enable_llm_fallback", False):
        llm_aid, alt_query = await llm_disambiguate(parsed, cand_list, cfg)
        if llm_aid is not None:
            aid = llm_aid
            status = "ok"
        elif alt_query:
            status2, aid2, score2, cand2 = search(alt_query, t_mtime, m_mtime, variants, min_score, min_gap)
            if status2 == "ok" and aid2 is not None:
                aid, status, score, cand_list = aid2, "ok", score2, list(cand2)
            elif cand2:
                llm_aid2, _ = await llm_disambiguate(parsed, list(cand2), cfg)
                if llm_aid2 is not None:
                    aid, status, score, cand_list = llm_aid2, "ok", score2, list(cand2)

    return parsed.model_copy(
        update={
            "anidb_id": aid,
            "match_status": status,
            "match_score": score,
            "match_candidates": cand_list,
        }
    )
