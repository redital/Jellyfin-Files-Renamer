from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from .config import DEFAULT_REGEX_PARSER_CONFIG
from .media import folder_query_title, strip_control_chars
from .models import ParsedMedia

logger = logging.getLogger("anime-renamer.regex")


_GENERIC_FOLDER_RE = re.compile(r"^(?:serie|film|(?:season|stagione)\s*\d+)$", re.IGNORECASE)
_ITA_TAG_RE = re.compile(r"\((?:DUB[_\s]?)?ITA\)", re.IGNORECASE)


@lru_cache(maxsize=8)
def _compile_rules(
    file_patterns: tuple[str, ...],
    file_exclude: str,
) -> tuple[tuple[re.Pattern[str], ...], re.Pattern[str] | None]:
    compiled_files = tuple(re.compile(p, re.IGNORECASE) for p in file_patterns)
    compiled_excl = re.compile(file_exclude, re.IGNORECASE) if file_exclude else None
    return compiled_files, compiled_excl


def _normalize_ver(raw: str | None) -> str | None:
    if not raw:
        return None
    return "SUB ITA" if "SUB" in raw.upper() else "ITA"


def parse_with_regex(
    category_hint: Literal["serie", "film"],
    src: Path,
    regex_cfg: dict[str, Any] | None = None,
) -> ParsedMedia | None:
    """Restituisce None se il file non corrisponde ai formati supportati.

    La stagione non viene dedotta: la decidera' il mapping.
    """
    cfg = regex_cfg or DEFAULT_REGEX_PARSER_CONFIG
    if not cfg.get("enabled", True) or category_hint != "serie":
        return None

    try:
        file_patterns, file_excl_re = _compile_rules(
            tuple(cfg.get("file_patterns") or DEFAULT_REGEX_PARSER_CONFIG["file_patterns"]),
            str(cfg.get("file_exclude_pattern") or ""),
        )
    except re.error as exc:
        logger.error("Regex non valida nella configurazione: %s", exc)
        return None

    # "_" conta come lettera per \b: senza sostituirlo "_OVA_" non viene visto
    if file_excl_re and file_excl_re.search(src.name.replace("_", " ")):
        return None

    file_match = next((m for pat in file_patterns if (m := pat.match(src.name))), None)
    if not file_match:
        return None

    title = folder_query_title(src)
    if not title or _GENERIC_FOLDER_RE.match(title):
        return None

    groups = file_match.groupdict()
    ep = int(groups["ep"])
    # Pattern "NN - Titolo": se anche il titolo della serie inizia con quel numero (es. "86"),
    # non e' l'episodio: lascia decidere all'LLM
    if file_match.start("ep") == 0 and re.match(rf"0*{ep}(?!\d)", title):
        return None

    folder_ver = "ITA" if _ITA_TAG_RE.search(strip_control_chars(src.parent.name)) else None

    return ParsedMedia(
        categoria="serie",
        titolo=title,
        query_title=title,
        episodio=ep,
        versione=_normalize_ver(groups.get("ver")) or folder_ver or "SUB ITA",
    )
