from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

from .config import FILM_DIR, SERIE_DIR, VIDEO_EXTENSIONS, logger
from .models import ParsedMedia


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


def clean_parsed_media(parsed: ParsedMedia) -> ParsedMedia:
    if parsed.titolo_episodio:
        ep_title = parsed.titolo_episodio.strip()
        series_lower = parsed.titolo.strip().lower()
        ep_lower = ep_title.lower()

        if (
            ep_lower == series_lower
            or re.search(r"\b\d{1,2}x\d{1,3}\b", ep_lower)
            or re.search(r"\bs\d{1,2}e\d{1,3}\b", ep_lower)
            or re.match(r"^(episodio|episode|ep\.?)\s*\d+$", ep_lower)
            or ep_lower in {"sub ita", "dub ita", "ita", "ova", "oav"}
        ):
            parsed.titolo_episodio = None

    if parsed.versione:
        v = parsed.versione.strip().upper()
        if v in {"SUB", "SUB-ITA", "SUB_ITA"}:
            parsed.versione = "SUB ITA"
        elif v in {"DUB", "DUB-ITA", "DUB_ITA"}:
            parsed.versione = "DUB ITA"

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