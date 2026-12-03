from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import signal
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import yaml

import httpx
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field, ValidationError

CONFIG_FILE = Path(os.getenv("CONFIG_FILE", str(DATA_DIR / "config.yaml")))

DEFAULT_SYSTEM_PROMPT = (
    "Sei un parser di nomi file anime per Jellyfin. Rispondi ESCLUSIVAMENTE con un oggetto JSON valido, "
    "senza testo aggiuntivo o commenti. Schema richiesto:\n"
    '{"categoria":"serie|film","titolo":"string","anno":null,"stagione":1,"episodio":1,'
    '"titolo_episodio":null,"versione":null}'
)

DEFAULT_USER_TEMPLATE = (
    "Categoria cartella: {category_hint}\n"
    "Cartella padre: {parent_folder}\n"
    "Nome file: {file_name}"
)

DEFAULT_OLLAMA_OPTIONS: dict[str, Any] = {
    "temperature": 0.1,
    "top_p": 0.1,
    "num_predict": 120,
}


def load_runtime_config() -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "user_template": DEFAULT_USER_TEMPLATE,
        "few_shot": [],
        "options": dict(DEFAULT_OLLAMA_OPTIONS),
    }

    if not CONFIG_FILE.exists():
        logger.debug("File config YAML non trovato (%s), uso configurazione predefinita.", CONFIG_FILE)
        return cfg

    try:
        with CONFIG_FILE.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    except Exception as exc:
        logger.warning("Errore nel leggere %s (%s), mantengo i default.", CONFIG_FILE, exc)
        return cfg

    if not isinstance(raw, dict):
        logger.warning("Formato non valido in %s (atteso mapping YAML), mantengo i default.", CONFIG_FILE)
        return cfg

    prompt_cfg = raw.get("prompt")
    if isinstance(prompt_cfg, dict):
        if isinstance(prompt_cfg.get("system"), str) and prompt_cfg["system"].strip():
            cfg["system_prompt"] = prompt_cfg["system"].strip()
        if isinstance(prompt_cfg.get("user_template"), str) and prompt_cfg["user_template"].strip():
            cfg["user_template"] = prompt_cfg["user_template"].strip()
        if isinstance(prompt_cfg.get("few_shot"), list):
            cfg["few_shot"] = prompt_cfg["few_shot"]

    ollama_cfg = raw.get("ollama")
    if isinstance(ollama_cfg, dict):
        opts = dict(DEFAULT_OLLAMA_OPTIONS)
        if isinstance(ollama_cfg.get("options"), dict):
            opts.update(ollama_cfg["options"])
        for k in ("temperature", "top_p", "num_predict", "top_k", "repeat_penalty"):
            if k in ollama_cfg and ollama_cfg[k] is not None:
                opts[k] = ollama_cfg[k]
        cfg["options"] = opts

    return cfg

# ---------------------------------------------------------------------------
# Configurazione tramite variabili d'ambiente
# ---------------------------------------------------------------------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_OLLAMA_RESPONSES = os.getenv("LOG_OLLAMA_RESPONSES", "true").lower() in ("1", "true", "yes", "on")
SAVE_EVERY = max(1, int(os.getenv("SAVE_EVERY", "10")))
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "180.0"))

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://192.168.1.26:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

SERIE_DIR = Path(os.getenv("SERIE_DIR", "/media/Archivio/ANIME/Serie"))
FILM_DIR = Path(os.getenv("FILM_DIR", "/media/Archivio/ANIME/Film"))
DATA_DIR = Path(os.getenv("DATA_DIR", "/app/data"))

DRY_RUN = os.getenv("DRY_RUN", "true").lower() in ("1", "true", "yes", "on")
SCAN_INTERVAL_SECONDS = int(os.getenv("SCAN_INTERVAL_SECONDS", "3600"))

VIDEO_EXTENSIONS = {".mkv", ".mp4", ".avi", ".m4v", ".webm"}
PROCESSED_FILE = DATA_DIR / "processed.json"
PENDING_FILE = DATA_DIR / "pending_actions.json"

# ---------------------------------------------------------------------------
# Setup Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("anime-renamer")

# ---------------------------------------------------------------------------
# Modelli dati
# ---------------------------------------------------------------------------
class ParsedMedia(BaseModel):
    categoria: Literal["serie", "film"]
    titolo: str = Field(..., min_length=1)
    anno: int | None = None
    stagione: int | None = Field(default=None, ge=0)
    episodio: int | None = Field(default=None, ge=0)
    titolo_episodio: str | None = None
    versione: str | None = None  # es. "SUB ITA", "DUB ITA", "ITA", ecc.


class ScanStatus(BaseModel):
    running: bool
    started_at: str | None = None
    finished_at: str | None = None
    total_files: int = 0
    processed_in_run: int = 0
    skipped_already_processed: int = 0
    proposed_count: int = 0
    applied_count: int = 0
    errors_count: int = 0
    current_file: str | None = None
    last_error: str | None = None


app = FastAPI(title="Jellyfin Anime Files Renamer", version="0.2.0")

scan_lock = asyncio.Lock()
background_task: asyncio.Task[None] | None = None
stop_event = asyncio.Event()

scan_state = ScanStatus(running=False)
proposed_items: list[dict[str, Any]] = []
errors_items: list[dict[str, Any]] = []
processed_map: dict[str, dict[str, Any]] = {}


# ---------------------------------------------------------------------------
# Funzioni di utilità file e JSON
# ---------------------------------------------------------------------------
def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json_safe(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        logger.warning("Impossibile leggere %s (%s), uso valore predefinito.", path, exc)
        return default


def save_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def file_signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "size": stat.st_size,
        "mtime": stat.st_mtime,
    }


def is_already_processed(path: Path, sig: dict[str, Any]) -> bool:
    entry = processed_map.get(str(path))
    if not entry:
        return False
    return entry.get("size") == sig["size"] and entry.get("mtime") == sig["mtime"]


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


def extract_json_block(raw_text: str) -> str:
    text = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


# ---------------------------------------------------------------------------
# Chiamata a Ollama con logging della risposta
# ---------------------------------------------------------------------------
def clean_parsed_media(parsed: ParsedMedia) -> ParsedMedia:
    """Rimuove falsi titoli episodio che ripetono il titolo della serie o codici tipo 1x02 / S01E02."""
    if parsed.titolo_episodio:
        ep_title = parsed.titolo_episodio.strip()
        series_lower = parsed.titolo.strip().lower()
        ep_lower = ep_title.lower()

        # Scarta se è uguale al titolo della serie o contiene codici episodio grezzi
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


async def ask_ollama(
    client: httpx.AsyncClient,
    category_hint: Literal["serie", "film"],
    src: Path,
    runtime_cfg: dict[str, Any] | None = None,
) -> ParsedMedia:
    cfg = runtime_cfg or load_runtime_config()
    system_prompt: str = cfg["system_prompt"]
    few_shot: list[Any] = cfg.get("few_shot") or []
    options: dict[str, Any] = cfg.get("options") or DEFAULT_OLLAMA_OPTIONS

    user_template: str = cfg.get("user_template") or DEFAULT_USER_TEMPLATE
    template_vars = {
        "category_hint": category_hint,
        "parent_folder": src.parent.name,
        "file_name": src.name,
        "full_path": str(src),
    }
    try:
        user_prompt = user_template.format(**template_vars)
    except KeyError as exc:
        logger.warning("Segnaposto non valido in user_template (%s), uso template predefinito.", exc)
        user_prompt = DEFAULT_USER_TEMPLATE.format(**template_vars)

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for item in few_shot:
        if isinstance(item, dict) and "user" in item and "assistant" in item:
            messages.append({"role": "user", "content": str(item["user"])})
            messages.append({"role": "assistant", "content": str(item["assistant"])})
    messages.append({"role": "user", "content": user_prompt})

    payload: dict[str, Any] = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "format": ParsedMedia.model_json_schema(),
        "options": options,
        "messages": messages,
    }

    resp = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
    resp.raise_for_status()
    data = resp.json()

    content = (data.get("message") or {}).get("content", "")
    if LOG_OLLAMA_RESPONSES:
        logger.info("Ollama raw response per '%s': %s", src.name, content)
    else:
        logger.debug("Ollama raw response per '%s': %s", src.name, content)

    json_str = extract_json_block(content)
    parsed_dict = json.loads(json_str)
    parsed = ParsedMedia.model_validate(parsed_dict)
    parsed = clean_parsed_media(parsed)

    if LOG_OLLAMA_RESPONSES:
        logger.info("Ollama parsed per '%s': %s", src.name, parsed.model_dump())

    return parsed

# ---------------------------------------------------------------------------
# Persistenza incrementale dello stato
# ---------------------------------------------------------------------------
def persist_state(reason: str = "periodic") -> None:
    save_json_atomic(PROCESSED_FILE, processed_map)
    save_json_atomic(
        PENDING_FILE,
        {
            "dry_run": DRY_RUN,
            "updated_at": utc_now_iso(),
            "reason": reason,
            "items": proposed_items,
            "errors": errors_items,
        },
    )
    logger.debug(
        "Stato salvato (%s): processed=%d, pending=%d, errors=%d",
        reason,
        len(processed_map),
        len(proposed_items),
        len(errors_items),
    )


# ---------------------------------------------------------------------------
# Esecuzione scansione
# ---------------------------------------------------------------------------
async def run_scan(trigger: str = "manual") -> None:
    global proposed_items, errors_items

    async with scan_lock:
        logger.info(
            "Avvio scansione (trigger=%s, DRY_RUN=%s, OLLAMA_URL=%s, MODEL=%s, SAVE_EVERY=%d)",
            trigger,
            DRY_RUN,
            OLLAMA_URL,
            OLLAMA_MODEL,
            SAVE_EVERY,
        )

        files = discover_media_files()
        scan_state.running = True
        scan_state.started_at = utc_now_iso()
        scan_state.finished_at = None
        scan_state.total_files = len(files)
        scan_state.processed_in_run = 0
        scan_state.skipped_already_processed = 0
        scan_state.proposed_count = 0
        scan_state.applied_count = 0
        scan_state.errors_count = 0
        scan_state.current_file = None
        scan_state.last_error = None

        # Carica eventuali proposte precedenti se non stiamo resettando
        persist_state("start")

        try:
            async with httpx.AsyncClient(timeout=OLLAMA_TIMEOUT) as client:
                for idx, (category_hint, src) in enumerate(files, start=1):
                    if stop_event.is_set():
                        logger.warning("Interruzione richiesta durante la scansione.")
                        break

                    scan_state.current_file = str(src)

                    if not src.exists():
                        continue

                    sig = file_signature(src)
                    if is_already_processed(src, sig):
                        scan_state.skipped_already_processed += 1
                        continue

                    try:
                        parsed = await ask_ollama(client, category_hint, src)
                        target = build_target_path(category_hint, src, parsed)

                        if target != src:
                            action_record = {
                                "from": str(src),
                                "to": str(target),
                                "dry_run": DRY_RUN,
                                "parsed": parsed.model_dump(),
                                "timestamp": utc_now_iso(),
                            }

                            if DRY_RUN:
                                proposed_items.append(action_record)
                                scan_state.proposed_count += 1
                                logger.info("[DRY_RUN] Proposta: '%s' -> '%s'", src, target)
                            else:
                                target.parent.mkdir(parents=True, exist_ok=True)
                                shutil.move(str(src), str(target))
                                action_record["applied"] = True
                                proposed_items.append(action_record)
                                scan_state.applied_count += 1
                                logger.info("[APPLIED] Spostato: '%s' -> '%s'", src, target)
                                # Aggiorna firma se spostato con successo
                                sig = file_signature(target)
                                processed_map[str(target)] = {
                                    **sig,
                                    "moved_from": str(src),
                                    "processed_at": utc_now_iso(),
                                }
                        else:
                            logger.debug("File già conforme al percorso target: %s", src)

                        processed_map[str(src)] = {
                            **sig,
                            "target": str(target),
                            "processed_at": utc_now_iso(),
                        }
                        scan_state.processed_in_run += 1

                    except (httpx.HTTPError, json.JSONDecodeError, ValidationError, ValueError, OSError) as exc:
                        err_msg = f"{type(exc).__name__}: {exc}"
                        logger.error("Errore su '%s': %s", src, err_msg)
                        scan_state.errors_count += 1
                        scan_state.last_error = err_msg
                        errors_items.append(
                            {
                                "file": str(src),
                                "error": err_msg,
                                "timestamp": utc_now_iso(),
                            }
                        )

                    if idx % SAVE_EVERY == 0:
                        persist_state(f"batch_{idx}")

        finally:
            scan_state.current_file = None
            scan_state.running = False
            scan_state.finished_at = utc_now_iso()
            persist_state("finished")
            logger.info(
                "Scansione terminata: total=%d, processed=%d, skipped=%d, proposed=%d, applied=%d, errors=%d",
                scan_state.total_files,
                scan_state.processed_in_run,
                scan_state.skipped_already_processed,
                scan_state.proposed_count,
                scan_state.applied_count,
                scan_state.errors_count,
            )


async def periodic_scanner_loop() -> None:
    if SCAN_INTERVAL_SECONDS <= 0:
        return
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=SCAN_INTERVAL_SECONDS)
        except asyncio.TimeoutError:
            if not scan_state.running:
                await run_scan(trigger="interval")


# ---------------------------------------------------------------------------
# Lifecycle e segnali di arresto
# ---------------------------------------------------------------------------
@app.on_event("startup")
async def on_startup() -> None:
    global processed_map, proposed_items, errors_items, background_task

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    processed_map = load_json_safe(PROCESSED_FILE, {})
    pending_data = load_json_safe(PENDING_FILE, {})
    if isinstance(pending_data, dict):
        proposed_items = list(pending_data.get("items") or [])
        errors_items = list(pending_data.get("errors") or [])

    logger.info(
        "Avvio servizio completato. Caricati processed=%d, pending=%d",
        len(processed_map),
        len(proposed_items),
    )

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, lambda: asyncio.create_task(handle_shutdown()))
        except NotImplementedError:
            pass

    background_task = asyncio.create_task(periodic_scanner_loop())


async def handle_shutdown() -> None:
    logger.warning("Segnale di arresto ricevuto: salvo lo stato corrente su disco...")
    stop_event.set()
    persist_state("shutdown")


@app.on_event("shutdown")
async def on_shutdown() -> None:
    stop_event.set()
    if background_task and not background_task.done():
        background_task.cancel()
    persist_state("shutdown")


# ---------------------------------------------------------------------------
# Endpoint HTTP
# ---------------------------------------------------------------------------
@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "dry_run": DRY_RUN,
        "ollama_url": OLLAMA_URL,
        "model": OLLAMA_MODEL,
        "log_level": LOG_LEVEL,
        "log_ollama_responses": LOG_OLLAMA_RESPONSES,
        "save_every": SAVE_EVERY,
        "scan": scan_state.model_dump(),
        "processed_count": len(processed_map),
        "pending_count": len(proposed_items),
    }


@app.post("/scan", status_code=status.HTTP_202_ACCEPTED)
async def trigger_scan() -> dict[str, Any]:
    if scan_state.running:
        return {
            "status": "already_running",
            "message": "Una scansione è già in corso in background.",
            "scan": scan_state.model_dump(),
        }

    asyncio.create_task(run_scan(trigger="api"))
    return {
        "status": "started",
        "message": "Scansione avviata in background. Controlla /health o /pending per l'avanzamento.",
        "dry_run": DRY_RUN,
        "save_every": SAVE_EVERY,
    }


@app.get("/pending")
async def get_pending() -> dict[str, Any]:
    return {
        "dry_run": DRY_RUN,
        "scan": scan_state.model_dump(),
        "items": proposed_items,
        "errors": errors_items,
    }


@app.post("/reset-processed")
async def reset_processed() -> dict[str, Any]:
    if scan_state.running:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Impossibile resettare processed.json mentre una scansione è in corso.",
        )
    processed_map.clear()
    persist_state("reset_processed")
    return {"status": "ok", "processed_count": 0}

@app.post("/reset-pending")
async def reset_pending() -> dict[str, Any]:
    if scan_state.running:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Impossibile resettare i pending mentre una scansione è in corso.",
        )
    proposed_items.clear()
    errors_items.clear()
    persist_state("reset_pending")
    return {
        "status": "ok",
        "pending_count": 0,
        "errors_count": 0,
    }


@app.post("/reset-all")
async def reset_all() -> dict[str, Any]:
    if scan_state.running:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Impossibile resettare lo stato mentre una scansione è in corso.",
        )
    processed_map.clear()
    proposed_items.clear()
    errors_items.clear()
    persist_state("reset_all")
    return {
        "status": "ok",
        "processed_count": 0,
        "pending_count": 0,
        "errors_count": 0,
    }

@app.post("/reload-config")
async def reload_config() -> dict[str, Any]:
    cfg = load_runtime_config()
    return {
        "status": "ok",
        "config_file": str(CONFIG_FILE),
        "exists": CONFIG_FILE.exists(),
        "options": cfg["options"],
        "few_shot_count": len(cfg["few_shot"]),
        "system_prompt_preview": cfg["system_prompt"][:160],
    }