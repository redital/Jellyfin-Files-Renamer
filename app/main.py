import asyncio
import json
import os
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI
from pydantic import BaseModel

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
SERIE_DIR = Path(os.getenv("SERIE_DIR", "/media/archivio/ANIME/Serie"))
FILM_DIR = Path(os.getenv("FILM_DIR", "/media/archivio/ANIME/Film"))
DRY_RUN = os.getenv("DRY_RUN", "true").lower() in ("1", "true", "yes")
SCAN_INTERVAL_SECONDS = int(os.getenv("SCAN_INTERVAL_SECONDS", "3600"))
DATA_DIR = Path("/app/data")
DATA_DIR.mkdir(parents=True, exist_ok=True)
STATE_FILE = DATA_DIR / "processed.json"
PENDING_FILE = DATA_DIR / "pending_actions.json"

VIDEO_EXTS = {".mkv", ".mp4", ".avi", ".m4v", ".webm"}


class ParsedMedia(BaseModel):
    tipo: Literal["serie", "film"]
    titolo: str
    anno: int | None = None
    stagione: int | None = None
    episodio: int | None = None
    versione: str | None = None


def load_json(path: Path, default):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default
    return default


def save_json(path: Path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def sanitize_name(name: str) -> str:
    invalid = '<>:"/\\|?*'
    for ch in invalid:
        name = name.replace(ch, "")
    return " ".join(name.strip().split())


async def ask_ollama(file_path: Path, hint_type: Literal["serie", "film"]) -> ParsedMedia | None:
    prompt = (
        "Estrai i metadati da questo file anime e rispondi SOLO con un oggetto JSON valido.\n"
        f"Tipo atteso: {hint_type}\n"
        f"Percorso relativo: {file_path}\n"
        "Campi JSON richiesti:\n"
        '- "tipo": "serie" oppure "film"\n'
        '- "titolo": stringa pulita del titolo\n'
        '- "anno": intero o null\n'
        '- "stagione": intero o null (per le serie, default 1 se non indicato ma è una serie)\n'
        '- "episodio": intero o null (per le serie)\n'
        '- "versione": es. "SUB ITA", "DUB ITA" oppure null\n'
    )

    payload = {
        "model": OLLAMA_MODEL,
        "format": "json",
        "stream": False,
        "messages": [
            {"role": "system", "content": "Sei un parser di file multimediali anime. Rispondi solo in JSON."},
            {"role": "user", "content": prompt},
        ],
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
        resp.raise_for_status()
        content = resp.json()["message"]["content"]
        raw = json.loads(content)
        return ParsedMedia.model_validate(raw)


def build_target_path(src: Path, parsed: ParsedMedia) -> Path | None:
    ext = src.suffix.lower()
    title = sanitize_name(parsed.titolo)
    if not title:
        return None
    year_suffix = f" ({parsed.anno})" if parsed.anno else ""

    if parsed.tipo == "film":
        ver_suffix = f" - {sanitize_name(parsed.versione)}" if parsed.versione else ""
        folder = FILM_DIR / f"{title}{year_suffix}"
        filename = f"{title}{year_suffix}{ver_suffix}{ext}"
        return folder / filename

    season = parsed.stagione if parsed.stagione and parsed.stagione > 0 else 1
    if not parsed.episodio or parsed.episodio <= 0:
        return None
    folder = SERIE_DIR / f"{title}{year_suffix}" / f"Season {season:02d}"
    filename = f"{title} - S{season:02d}E{parsed.episodio:02d}{ext}"
    return folder / filename


async def run_scan() -> dict:
    processed = set(load_json(STATE_FILE, []))
    proposed = []
    applied = []
    errors = []

    sources: list[tuple[Path, Literal["serie", "film"]]] = [
        (SERIE_DIR, "serie"),
        (FILM_DIR, "film"),
    ]

    for root_dir, hint_type in sources:
        if not root_dir.exists():
            continue
        for file_path in sorted(root_dir.rglob("*")):
            if not file_path.is_file() or file_path.suffix.lower() not in VIDEO_EXTS:
                continue
            key = str(file_path.resolve())
            if key in processed:
                continue

            try:
                parsed = await ask_ollama(file_path, hint_type)
                if not parsed:
                    errors.append({"file": key, "error": "Parsing vuoto"})
                    continue

                target = build_target_path(file_path, parsed)
                if not target:
                    errors.append({"file": key, "error": f"Impossibile costruire destinazione da {parsed}"})
                    continue

                if file_path.resolve() == target.resolve():
                    processed.add(key)
                    continue

                action = {"from": str(file_path), "to": str(target), "dry_run": DRY_RUN}
                proposed.append(action)

                if not DRY_RUN:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(file_path), str(target))
                    processed.add(str(target.resolve()))
                    applied.append(action)

            except Exception as exc:
                errors.append({"file": key, "error": str(exc)})

    save_json(STATE_FILE, sorted(processed))
    save_json(PENDING_FILE, proposed)

    return {
        "dry_run": DRY_RUN,
        "proposed_count": len(proposed),
        "applied_count": len(applied),
        "errors_count": len(errors),
        "proposed": proposed[:50],
        "errors": errors[:20],
    }


async def periodic_worker():
    if SCAN_INTERVAL_SECONDS <= 0:
        return
    while True:
        try:
            await run_scan()
        except Exception as exc:
            print(f"[SCAN LOOP ERROR] {exc}", flush=True)
        await asyncio.sleep(SCAN_INTERVAL_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(periodic_worker())
    try:
        yield
    finally:
        task.cancel()


app = FastAPI(title="Anime Jellyfin Renamer", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "dry_run": DRY_RUN, "ollama_url": OLLAMA_URL, "model": OLLAMA_MODEL}


@app.get("/pending")
def pending():
    return {"dry_run": DRY_RUN, "items": load_json(PENDING_FILE, [])}


@app.post("/scan")
async def trigger_scan():
    return await run_scan()