from __future__ import annotations

import asyncio
import signal
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, status

from .anidb import update_sources
from .config import (
    CONFIG_FILE,
    DRY_RUN,
    LOG_LEVEL,
    LOG_OLLAMA_RESPONSES,
    OLLAMA_MODEL,
    OLLAMA_URL,
    QUARANTINE_DIR,
    SAVE_EVERY,
    load_runtime_config,
    logger,
)
from .scanner import apply_staged_pending, run_scan, run_verify, scan_state, stop_event
from .storage import (
    errors_items,
    init_storage,
    persist_state,
    processed_map,
    proposed_items,
    prune_missing_records,
    verified_map,
)


async def handle_shutdown() -> None:
    logger.warning("Segnale di arresto ricevuto: salvo lo stato corrente su disco...")
    stop_event.set()
    persist_state("shutdown")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_storage()
    logger.info(
        "Avvio servizio completato. Caricati processed=%d, verified=%d, pending=%d",
        len(processed_map),
        len(verified_map),
        len(proposed_items),
    )

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, lambda: asyncio.create_task(handle_shutdown()))
        except NotImplementedError:
            pass

    yield

    stop_event.set()
    persist_state("shutdown")


app = FastAPI(title="Jellyfin Anime Files Renamer", version="0.4.0", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "dry_run": DRY_RUN,
        "quarantine_dir": str(QUARANTINE_DIR),
        "ollama_url": OLLAMA_URL,
        "model": OLLAMA_MODEL,
        "log_level": LOG_LEVEL,
        "log_ollama_responses": LOG_OLLAMA_RESPONSES,
        "save_every": SAVE_EVERY,
        "scan": scan_state.model_dump(),
        "processed_count": len(processed_map),
        "verified_count": len(verified_map),
        "pending_count": len(proposed_items),
    }


@app.post("/update-db")
async def update_db() -> dict[str, str]:
    return await update_sources()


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
        "message": "Scansione avviata in background.",
        "dry_run": DRY_RUN,
        "quarantine_dir": str(QUARANTINE_DIR),
        "save_every": SAVE_EVERY,
    }


@app.post("/verify", status_code=status.HTTP_202_ACCEPTED)
async def trigger_verify() -> dict[str, Any]:
    if scan_state.running:
        return {
            "status": "already_running",
            "message": "Un'operazione è già in corso in background.",
            "scan": scan_state.model_dump(),
        }

    asyncio.create_task(run_verify(trigger="api"))
    return {
        "status": "started",
        "message": "Verifica avviata in background (TODO: logica verifica da completare).",
        "verified_count": len(verified_map),
    }


@app.get("/verified")
async def get_verified() -> dict[str, Any]:
    return {
        "verified_count": len(verified_map),
        "items": verified_map,
    }


@app.post("/apply-pending", status_code=status.HTTP_202_ACCEPTED)
async def trigger_apply_pending() -> dict[str, Any]:
    if DRY_RUN:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="DRY_RUN è attivo: imposta DRY_RUN=false prima di applicare le proposte.",
        )
    if scan_state.running:
        return {
            "status": "already_running",
            "message": "Un'operazione è già in corso in background.",
            "scan": scan_state.model_dump(),
        }

    asyncio.create_task(apply_staged_pending(trigger="api"))
    return {
        "status": "started",
        "message": "Applicazione delle proposte approvate avviata in background.",
        "pending_count": len([i for i in proposed_items if not i.get("applied")]),
    }


@app.post("/prune-missing")
async def trigger_prune_missing() -> dict[str, Any]:
    if scan_state.running:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Impossibile ripulire mentre una scansione è in corso.",
        )
    stats = prune_missing_records()
    persist_state("prune_missing")
    return {
        "status": "ok",
        **stats,
        "remaining_verified": len(verified_map),
        "remaining_pending": len(proposed_items),
        "remaining_errors": len(errors_items),
    }


@app.post("/scan/stop")
async def stop_scan() -> dict[str, Any]:
    if not scan_state.running:
        return {
            "status": "not_running",
            "message": "Nessuna scansione in corso.",
        }
    stop_event.set()
    return {
        "status": "stopping",
        "message": "Segnale di stop inviato alla scansione in corso.",
    }


@app.get("/pending")
async def get_pending() -> dict[str, Any]:
    return {
        "dry_run": DRY_RUN,
        "quarantine_dir": str(QUARANTINE_DIR),
        "scan": scan_state.model_dump(),
        "items": proposed_items,
        "errors": errors_items,
    }


@app.post("/reset-processed")
async def reset_processed() -> dict[str, Any]:
    if scan_state.running:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Impossibile resettare mentre una scansione è in corso.",
        )
    processed_map.clear()
    persist_state("reset_processed")
    return {"status": "ok", "processed_count": 0}


@app.post("/reset-verified")
async def reset_verified() -> dict[str, Any]:
    if scan_state.running:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Impossibile resettare mentre una scansione è in corso.",
        )
    verified_map.clear()
    persist_state("reset_verified")
    return {"status": "ok", "verified_count": 0}


@app.post("/reset-pending")
async def reset_pending() -> dict[str, Any]:
    if scan_state.running:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Impossibile resettare mentre una scansione è in corso.",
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
            detail="Impossibile resettare mentre una scansione è in corso.",
        )
    processed_map.clear()
    verified_map.clear()
    proposed_items.clear()
    errors_items.clear()
    persist_state("reset_all")
    return {
        "status": "ok",
        "processed_count": 0,
        "verified_count": 0,
        "pending_count": 0,
        "errors_count": 0,
    }


@app.post("/reload-config")
async def reload_config() -> dict[str, Any]:
    cfg = load_runtime_config()
    status_info = cfg.get("config_status") or {}
    loaded = bool(status_info.get("loaded_from_file"))
    return {
        "status": "ok" if loaded else "fallback_default",
        "loaded_from_file": loaded,
        "used_fallback": bool(status_info.get("used_fallback", not loaded)),
        "error": status_info.get("error"),
        "config_file": str(CONFIG_FILE),
        "exists": CONFIG_FILE.exists(),
        "options": cfg["options"],
        "pipeline": cfg["pipeline"],
        "few_shot_count": len(cfg["few_shot"]),
        "few_shot": cfg["few_shot"],
        "system_prompt": cfg["system_prompt"],
        "user_template": cfg["user_template"],
    }
