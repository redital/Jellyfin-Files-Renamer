from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path
from typing import Literal

from .config import FILM_DIR, QUARANTINE_DIR, SERIE_DIR, VIDEO_EXTENSIONS, logger
from .models import ParsedMedia

_NOISE_VERSION_VALUES = {
    "MP4",
    "MKV",
    "AVI",
    "M4V",
    "WEBM",
    "1080P",
    "720P",
    "480P",
    "2160P",
    "4K",
    "X264",
    "X265",
    "HEVC",
    "H264",
    "H265",
    "WEB-DL",
    "WEBDL",
    "BLURAY",
    "BDRIP",
    "CR",
    "VVVVID",
    "NF",
    "AMZN",
    "DSNP",
}

_FOLDER_TAG_RE = re.compile(
    r"\s*(?:\((?:(?:19|20)\d{2}|SUB[_\s]?ITA|DUB[_\s]?ITA|ITA)\))+$", re.IGNORECASE
)


def folder_query_title(src: Path) -> str:
    """Titolo da cercare: nome cartella intero, senza solo anno e lingua finali."""
    return _FOLDER_TAG_RE.sub("", strip_control_chars(src.parent.name)).rstrip(". ").strip()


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

    if category_hint == "serie" and src is not None:
        parent_clean = strip_control_chars(src.parent.name)
        if parent_clean and not re.match(r"^(serie|film|season\s*\d+)$", parent_clean, flags=re.IGNORECASE):
            if parsed.titolo.lower() == parent_clean.lower():
                parsed.titolo = parent_clean

    if parsed.titolo_episodio:
        ep_title = strip_control_chars(parsed.titolo_episodio)
        series_lower = parsed.titolo.strip().lower()
        ep_lower = ep_title.lower()
        stem_lower = src.stem.lower() if src else ""

        if (
            not ep_title
            or ep_lower == series_lower
            or (stem_lower and ep_lower == stem_lower)
            or re.search(r"\b\d{1,2}x\d{1,3}\b", ep_lower)
            or re.search(r"\bs\d{1,2}e\d{1,3}\b", ep_lower)
            or re.match(r"^(episodio|episode|ep)[_\s.-]*\d+(?:\.\d+)?(?:\s+end)?$", ep_lower)
            or re.match(r"^[a-z0-9_-]*ep[_\s.-]*\d+(?:\.\d+)?(?:[_\s.-]*(sub|dub|ita|eng|jap))*$", ep_lower)
            or re.match(r"^cafe[_\s.-]*\d+$", ep_lower)
            or ep_lower in {"sub ita", "dub ita", "ita", "ova", "oav", "ona", "13 end"}
        ):
            parsed.titolo_episodio = None
        else:
            parsed.titolo_episodio = ep_title

    if parsed.versione:
        raw_v = strip_control_chars(parsed.versione)
        v = re.sub(r"\s+", " ", raw_v.upper()).strip("[]")
        if v.startswith("@") or "X264" in v or "X265" in v or v in _NOISE_VERSION_VALUES:
            parsed.versione = None
        elif v in {"SUB", "SUB-ITA", "SUB_ITA", "SUB ITA"} or "SUB ITA" in v:
            parsed.versione = "SUB ITA"
        elif v in {"DUB", "DUB-ITA", "DUB_ITA", "DUB ITA"} or "DUB ITA" in v:
            parsed.versione = "DUB ITA"
        elif v in {"ITA", "ENG", "JAP"}:
            parsed.versione = v

    if parsed.categoria == "serie" and src is not None:
        combined_raw = f"{src.parent.name} {src.stem}".replace("_", " ")
        has_special = bool(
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