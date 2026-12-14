from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from .media import strip_control_chars
from .models import ParsedMedia

# Solo formato downloader (_Ep_01_SUB_ITA) e formato con stagione/spazio (S2 07)
_FILE_RE = re.compile(
    r"^.+?"
    r"(?:_Ep_|[_\s]+S(?P<file_season>\d+)[_\s]+)"
    r"(?P<ep>\d+)"
    r"(?:[_\s]+(?P<ver>SUB[_\s]ITA|ITA))?"
    r"\.(?:mp4|mkv|avi)$",
    re.IGNORECASE,
)

# Cartella "Titolo" oppure "Titolo N" (N = stagione, da 2 a 9)
_FOLDER_RE = re.compile(r"^(?P<title>.+?)(?:(?<!No\.) (?P<season>[2-9]))?$")

# Qualsiasi altra forma di cartella passa all'LLM (inclusi numeri romani non a fine riga e arc/arch)
_UNSUPPORTED_RE = re.compile(
    r"[()\[\]]"
    r"|\b(?:part|parte|cour|season|stagione|ova|oav|ona|special|specials|extra|recap|movie|film|arc|arch)\b"
    r"|\b(?:II|III|IV|V|VI)\b",
    re.IGNORECASE,
)


def parse_with_regex(category_hint: Literal["serie", "film"], src: Path) -> ParsedMedia | None:
    """Restituisce None se il file non corrisponde ai formati supportati."""
    if category_hint != "serie":
        return None

    # Evita falsi positivi su speciali/OAV o episodi doppi/frazionari (es. Ep_1-2, Ep_06.5, OAV)
    if re.search(r"\b(?:oav|ova|special|sp)\b|\d+[-.]\d+", src.name, re.IGNORECASE):
        return None

    file_match = _FILE_RE.match(src.name)
    folder = strip_control_chars(src.parent.name)
    if not file_match or _UNSUPPORTED_RE.search(folder):
        return None

    folder_match = _FOLDER_RE.match(folder)
    if not folder_match:
        return None

    # Priorità al nome cartella, poi al nome file (es. S2), altrimenti 1
    season_str = folder_match.group("season") or file_match.group("file_season")

    raw_ver = file_match.group("ver")
    versione = raw_ver.replace("_", " ").upper() if raw_ver else None

    titolo = folder_match.group("title").rstrip(".").strip()

    return ParsedMedia(
        categoria="serie",
        titolo=titolo,
        stagione=int(season_str or 1),
        episodio=int(file_match.group("ep")),
        versione=versione,
    )
