from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path
from typing import Literal

from .config import FILM_DIR, QUARANTINE_DIR, SERIE_DIR, VIDEO_EXTENSIONS, logger
from .models import ParsedMedia

_FOLDER_TAG_RE = re.compile(
    r"\s*(?:\((?:(?:19|20)\d{2}|SUB[_\s]?ITA|DUB[_\s]?ITA|ITA)\))+$", re.IGNORECASE
)


def folder_query_title(src: Path) -> str:
    """Titolo da cercare: nome cartella ripulito (vedi clean_query_title)."""
    return clean_query_title(src.parent.name)


_AUDIO_TAG_RE = re.compile(r"\b(?:(?:aac|ddp?\+?|dts|ac3|opus)\s?)?[257]\.[01]\b|\b[hx][ .]?26[45]\b", re.IGNORECASE)


def has_episode_hint(src: Path) -> bool:
    """False se il nome non ha ne' cifre (tolti i tag tecnici) ne' un marcatore di special."""
    stem = src.stem.replace("_", " ")
    if _SPECIAL_MARKER_RE.search(stem) or re.search(r"\b(?:epilogue|prologue)\b", stem, re.IGNORECASE):
        return True
    cleaned = _TECH_TOKENS_RE.sub(" ", _AUDIO_TAG_RE.sub(" ", clean_text_for_llm(stem)))
    return any(c.isdigit() for c in cleaned)


def detect_version(src: Path) -> str:
    """ITA se indicato nel file o nella cartella, altrimenti SUB ITA."""
    name = re.sub(r"[_\-.]+", " ", src.stem).upper()
    if re.search(r"\bSUB ?ITA\b", name):
        return "SUB ITA"
    if re.search(r"\bITA\b", name) or re.search(r"\((?:DUB[_\s]?)?ITA\)", src.parent.name, re.IGNORECASE):
        return "ITA"
    return "SUB ITA"


_RELEASE_BRACKET_RE = re.compile(r"\[[^\]]*\]")
_HANDLE_RE = re.compile(r"@\w+")
_TECH_TOKENS_RE = re.compile(
    r"\b(?:1080p|720p|480p|2160p|4k|x264|x265|h264|h265|hevc|"
    r"web-?dl|webrip|bluray|bdrip|aac|flac|10bit|8bit)\b",
    flags=re.IGNORECASE,
)
_SPECIAL_MARKER_RE = re.compile(
    r"\b(?:ova|oav|ona|special|sp|extra|recap|gekijouban)\b",
    flags=re.IGNORECASE,
)
_DECIMAL_EP_RE = re.compile(r"(?<!\d)\d+\.\d+(?!\d)")
_EXPLICIT_EP_RE = re.compile(
    r"(?:\bs\d{1,2}e|\b\d{1,2}x|(?:\b|_)ep[_\s.-]*|\bepisodio[_\s.-]*)0*(\d{1,3})\b",
    flags=re.IGNORECASE,
)
_TRAILING_ATTACHED_NUM_RE = re.compile(
    r"(?:^|[\s._-])([A-Za-z][A-Za-z0-9'\-]*?)0*(\d{1,3})$"
)
_QUARANTINE_FOLDER_NAMES = {"quarantena", "quarantine"}


def strip_control_chars(text: str) -> str:
    cleaned = "".join(
        ch for ch in text
        if ch not in ("\r", "\n", "\t") and unicodedata.category(ch)[0] != "C"
    )
    return re.sub(r"\s+", " ", cleaned).strip()


def clean_text_for_llm(text: str) -> str:
    cleaned = strip_control_chars(text)
    cleaned = _RELEASE_BRACKET_RE.sub(" ", cleaned)
    cleaned = _HANDLE_RE.sub(" ", cleaned)
    cleaned = _TECH_TOKENS_RE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip(" -_")


_QUERY_EP_RE = re.compile(r"\b(?:ep|episodio)[\s._-]*\d+\b", re.IGNORECASE)
_QUERY_RIP_RE = re.compile(r"\b(?:bd|bdmv|dvd)\b", re.IGNORECASE)
# Marcatore di special in coda (anche tra parentesi). Stesse parole di _SPECIAL_MARKER_RE:
# is_special lo ricava clean_parsed_media dal nome cartella originale, quindi non si perde.
_QUERY_TRAILING_SPECIAL_RE = re.compile(
    r"(?<=\S)[\s._-]*[(\[]?\b(?:ova|oav|ona|special|sp|extra|recap|gekijouban)\b[)\]]?\s*$",
    re.IGNORECASE,
)
_CAMEL_RE = re.compile(r"(?<=[a-z])(?=[A-Z])")


def clean_query_title(name: str) -> str:
    """Nome cartella -> titolo da cercare su AniDB.

    Toglie: residui tipo 'Ep 01', tag tecnici e 'BD', anno/lingua finali, marcatori di special in coda
    (OVA, Special...). Separa il CamelCase solo nei nomi attaccati ('PerfectBlue' -> 'Perfect Blue').
    Se la pulizia svuota il nome, restituisce il nome originale.
    """
    base = strip_control_chars(name)
    s = base
    for rx in (_QUERY_EP_RE, _TECH_TOKENS_RE, _QUERY_RIP_RE):
        s = rx.sub(" ", s)
    if s != base:
        s = re.sub(r"\s+", " ", s).strip(" -_.")

    for _ in range(3):
        prev = s
        s = _FOLDER_TAG_RE.sub("", s).rstrip(". ").strip()
        stripped = _QUERY_TRAILING_SPECIAL_RE.sub("", s)
        if stripped != s:
            s = stripped.rstrip(" -_.").strip()
        if s == prev:
            break

    if s and not re.search(r"[\s_.\-]", s):
        s = _CAMEL_RE.sub(" ", s)
    return s or base


def sanitize_name(name: str) -> str:
    cleaned = strip_control_chars(name)
    cleaned = re.sub(r'[\\/:*?"<>|]+', " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned or "Unknown"


def is_in_quarantine(path: Path) -> bool:
    try:
        resolved = path.resolve()
        q_resolved = QUARANTINE_DIR.resolve()
        if resolved == q_resolved or q_resolved in resolved.parents:
            return True
    except OSError:
        pass
    return any(part.lower() in _QUARANTINE_FOLDER_NAMES for part in path.parts)


def discover_media_files() -> list[tuple[Literal["serie", "film"], Path]]:
    discovered: list[tuple[Literal["serie", "film"], Path]] = []
    sources: list[tuple[Literal["serie", "film"], Path]] = [
        ("serie", SERIE_DIR),
        ("film", FILM_DIR),
    ]
    for category, base_dir in sources:
        if not base_dir.exists():
            logger.warning("Directory non trovata (%s): %s", category, base_dir)
            continue
        for root, dirs, files in os.walk(base_dir):
            root_path = Path(root)
            # Esclude la cartella quarantena dalla discesa ricorsiva
            dirs[:] = [
                d for d in sorted(dirs)
                if not is_in_quarantine(root_path / d)
            ]
            if is_in_quarantine(root_path):
                continue
            for fname in sorted(files):
                fpath = root_path / fname
                if is_in_quarantine(fpath):
                    continue
                if fpath.suffix.lower() in VIDEO_EXTENSIONS:
                    discovered.append((category, fpath))
    return discovered


def _infer_episode_from_stem(stem: str, allow_zero: bool = False) -> int | None:
    cleaned_stem = clean_text_for_llm(stem)
    min_ep = 0 if allow_zero else 1

    m_exp = _EXPLICIT_EP_RE.search(cleaned_stem)
    if m_exp:
        val = int(m_exp.group(1))
        if val >= min_ep:
            return val

    dec = _DECIMAL_EP_RE.search(cleaned_stem)
    if dec:
        val = int(float(dec.group(0)))
        if val >= min_ep:
            return val

    no_parens = re.sub(r"\([^)]*\)", " ", cleaned_stem)
    no_lang = re.sub(
        r"\b(?:sub|dub|ita|eng|jap)\b",
        " ",
        no_parens,
        flags=re.IGNORECASE,
    ).strip(" -_")

    candidates: list[int] = []
    for m in re.finditer(r"(?<![A-Za-z0-9])0*(\d{1,3})(?![A-Za-z0-9])", no_lang):
        num = int(m.group(1))
        around = no_lang[max(0, m.start() - 4) : min(len(no_lang), m.end() + 4)]
        if re.search(r"\b(?:19\d\d|20\d\d)\b", around):
            continue
        if num >= min_ep:
            candidates.append(num)

    if candidates:
        return candidates[-1]

    m_att = _TRAILING_ATTACHED_NUM_RE.search(no_lang)
    if m_att:
        num = int(m_att.group(2))
        if num >= min_ep:
            return num

    return None


def clean_parsed_media(
    parsed: ParsedMedia,
    src: Path | None = None,
    category_hint: Literal["serie", "film"] | None = None,
) -> ParsedMedia:
    parsed.titolo = strip_control_chars(parsed.titolo)

    if parsed.categoria == "serie" and src is not None:
        combined_raw = f"{src.parent.name} {src.stem}".replace("_", " ")
        has_special = parsed.is_special or bool(
            _SPECIAL_MARKER_RE.search(combined_raw)
            or _DECIMAL_EP_RE.search(src.stem)
            or re.search(r"\bs\d{1,2}e0{1,2}\b", src.stem, flags=re.IGNORECASE)
        )
        if has_special:
            parsed.stagione = 0

        if parsed.episodio is None:
            inferred = _infer_episode_from_stem(src.stem, allow_zero=has_special)
            if inferred is not None:
                parsed.episodio = inferred
        # Special senza numero (es. "Another Epilogue"): vale come episodio 1
        if has_special and parsed.episodio is None:
            parsed.episodio = 1
        if has_special:
            parsed.stagione = 0
        elif parsed.stagione is None or parsed.stagione < 1:
            parsed.stagione = 1
        parsed.is_special = has_special
        parsed.query_title = parsed.query_title or folder_query_title(src) or None


    return parsed


def build_target_path(category_hint: Literal["serie", "film"], src: Path, parsed: ParsedMedia) -> Path:
    title = sanitize_name(parsed.titolo)
    year_str = f" ({parsed.anno})" if parsed.anno else ""
    version_str = f" [{sanitize_name(parsed.versione)}]" if parsed.versione else ""
    ext = src.suffix.lower()

    if parsed.categoria == "film" or category_hint == "film":
        folder_name = f"{title}{year_str}"
        file_name = f"{title}{year_str}{version_str}{ext}"
        return FILM_DIR / folder_name / file_name

    season = parsed.stagione if parsed.stagione is not None else 1
    episode = parsed.episodio
    if episode is None:
        raise ValueError("Campo 'episodio' mancante per una serie")

    ep_title = f" - {sanitize_name(parsed.titolo_episodio)}" if parsed.titolo_episodio else ""
    show_folder = f"{title}{year_str}"
    season_folder = f"Season {season:02d}"
    file_name = f"{title} - S{season:02d}E{episode:02d}{ep_title}{version_str}{ext}"
    return SERIE_DIR / show_folder / season_folder / file_name