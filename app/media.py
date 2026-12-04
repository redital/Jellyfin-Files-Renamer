from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

from .config import FILM_DIR, SERIE_DIR, VIDEO_EXTENSIONS, logger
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
}


def sanitize_name(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', " ", name)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned or "Unknown"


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
        for root, _, files in os.walk(base_dir):
            root_path = Path(root)
            for fname in sorted(files):
                fpath = root_path / fname
                if fpath.suffix.lower() in VIDEO_EXTENSIONS:
                    discovered.append((category, fpath))
    return discovered


def _infer_episode_from_stem(stem: str) -> int | None:
    # Cerca pattern espliciti tipo S01E02, 1x02, Ep_02, Ep 2, Episodio 02
    for pat in (
        r"\bs\d{1,2}e(\d{1,3})\b",
        r"\b\d{1,2}x(\d{1,3})\b",
        r"(?:\b|_)ep[_\s.-]*0*(\d{1,3})\b",
        r"\bepisodio[_\s.-]*0*(\d{1,3})\b",
    ):
        m = re.search(pat, stem, flags=re.IGNORECASE)
        if m:
            val = int(m.group(1))
            if val > 0:
                return val

    # Fallback su numero isolato (es. "Haikyuu 20", "Danganronpa 10 SUB ITA", "cafe10")
    cleaned = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", stem)
    cleaned = re.sub(r"@\w+", " ", cleaned)
    cleaned = re.sub(r"\b(1080p|720p|480p|2160p|x264|x265|hevc|sub|ita|dub|eng|jap)\b", " ", cleaned, flags=re.IGNORECASE)

    candidates: list[int] = []
    for m in re.finditer(r"(?<![A-Za-z0-9])0*(\d{1,3})(?![A-Za-z0-9])", cleaned):
        num = int(m.group(1))
        # Evita numeri attaccati subito a un anno a 4 cifre (es. 2023)
        around = cleaned[max(0, m.start() - 4) : min(len(cleaned), m.end() + 4)]
        if re.search(r"\b(19\d\d|20\d\d)\b", around):
            continue
        if num > 0:
            candidates.append(num)

    return candidates[-1] if candidates else None


def clean_parsed_media(parsed: ParsedMedia, src: Path | None = None) -> ParsedMedia:
    if parsed.titolo_episodio:
        ep_title = parsed.titolo_episodio.strip()
        series_lower = parsed.titolo.strip().lower()
        ep_lower = ep_title.lower()
        stem_lower = src.stem.lower() if src else ""

        if (
            not ep_title
            or ep_lower == series_lower
            or (stem_lower and ep_lower == stem_lower)
            or re.search(r"\b\d{1,2}x\d{1,3}\b", ep_lower)
            or re.search(r"\bs\d{1,2}e\d{1,3}\b", ep_lower)
            or re.match(r"^(episodio|episode|ep)[_\s.-]*\d+(?:\s+end)?$", ep_lower)
            or re.match(r"^[a-z0-9_-]*ep[_\s.-]*\d+(?:[_\s.-]*(sub|dub|ita|eng|jap))*$", ep_lower)
            or re.match(r"^cafe[_\s.-]*\d+$", ep_lower)
            or ep_lower in {"sub ita", "dub ita", "ita", "ova", "oav", "13 end"}
        ):
            parsed.titolo_episodio = None

    if parsed.versione:
        raw_v = parsed.versione.strip()
        v = re.sub(r"\s+", " ", raw_v.upper())
        if v.startswith("@") or "X264" in v or "X265" in v or v in _NOISE_VERSION_VALUES:
            parsed.versione = None
        elif v in {"SUB", "SUB-ITA", "SUB_ITA", "SUB ITA"}:
            parsed.versione = "SUB ITA"
        elif v in {"DUB", "DUB-ITA", "DUB_ITA", "DUB ITA"}:
            parsed.versione = "DUB ITA"
        elif "SUB ITA" in v:
            parsed.versione = "SUB ITA"
        elif "DUB ITA" in v:
            parsed.versione = "DUB ITA"

    if parsed.categoria == "serie" and parsed.episodio is None and src is not None:
        inferred = _infer_episode_from_stem(src.stem)
        if inferred is not None:
            parsed.episodio = inferred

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