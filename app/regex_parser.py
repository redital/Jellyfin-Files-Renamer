from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from .config import DEFAULT_REGEX_PARSER_CONFIG
from .media import strip_control_chars
from .models import ParsedMedia

logger = logging.getLogger("anime-renamer.regex")


@lru_cache(maxsize=8)
def _compile_rules(
    file_patterns: tuple[str, ...],
    file_exclude: str,
    folder_pattern: str,
    folder_exclude: str,
) -> tuple[
    tuple[re.Pattern[str], ...],
    re.Pattern[str] | None,
    re.Pattern[str],
    re.Pattern[str] | None,
]:
    compiled_files = tuple(re.compile(p, re.IGNORECASE) for p in file_patterns)
    compiled_file_excl = re.compile(file_exclude, re.IGNORECASE) if file_exclude else None
    compiled_folder = re.compile(folder_pattern, re.IGNORECASE)
    compiled_folder_excl = re.compile(folder_exclude, re.IGNORECASE) if folder_exclude else None
    return compiled_files, compiled_file_excl, compiled_folder, compiled_folder_excl


def _normalize_ver(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = re.sub(r"[_\-]+", " ", raw).strip().upper()
    return cleaned or None


def parse_with_regex(
    category_hint: Literal["serie", "film"],
    src: Path,
    regex_cfg: dict[str, Any] | None = None,
) -> ParsedMedia | None:
    """Restituisce None se il file non corrisponde ai formati supportati."""
    cfg = regex_cfg or DEFAULT_REGEX_PARSER_CONFIG
    if not cfg.get("enabled", True) or category_hint != "serie":
        return None

    try:
        file_patterns, file_excl_re, folder_re, folder_excl_re = _compile_rules(
            tuple(cfg.get("file_patterns") or DEFAULT_REGEX_PARSER_CONFIG["file_patterns"]),
            str(cfg.get("file_exclude_pattern") or ""),
            str(cfg.get("folder_pattern") or DEFAULT_REGEX_PARSER_CONFIG["folder_pattern"]),
            str(cfg.get("folder_exclude_pattern") or ""),
        )
    except re.error as exc:
        logger.error("Regex non valida nella configurazione: %s", exc)
        return None

    if file_excl_re and file_excl_re.search(src.name):
        return None

    file_match: re.Match[str] | None = None
    for pat in file_patterns:
        file_match = pat.match(src.name)
        if file_match:
            break

    if not file_match:
        return None

    folder = strip_control_chars(src.parent.name)
    if folder_excl_re and folder_excl_re.search(folder):
        return None

    folder_match = folder_re.match(folder)
    if not folder_match:
        return None

    groups = folder_match.groupdict()
    f_groups = file_match.groupdict()

    # Priorità stagione: cartella padre -> nome file -> 1
    season_str = groups.get("season") or f_groups.get("file_season")

    # Priorità versione: nome file -> cartella padre -> None
    versione = _normalize_ver(f_groups.get("ver")) or _normalize_ver(groups.get("folder_ver"))

    year_str = groups.get("year")
    anno = int(year_str) if year_str else None

    titolo = (groups.get("title") or "").rstrip(".").strip()
    if not titolo:
        return None

    return ParsedMedia(
        categoria="serie",
        titolo=titolo,
        anno=anno,
        stagione=int(season_str or 1),
        episodio=int(f_groups["ep"]),
        versione=versione,
    )
