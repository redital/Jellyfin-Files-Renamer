from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import ValidationError

from .config import (
    DEFAULT_PIPELINE,
    DRY_RUN,
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT,
    OLLAMA_URL,
    SAVE_EVERY,
    load_runtime_config,
    logger,
)

from .media import build_target_path, clean_parsed_media, clean_text_for_llm, discover_media_files
from .models import ParsedMedia, ScanStatus
from .ollama import ask_ollama, refine_for_anidb
from .storage import (
    errors_items,
    file_signature,
    is_already_processed,
    persist_state,
    processed_map,
    proposed_items,
    utc_now_iso,
)

scan_lock = asyncio.Lock()
stop_event = asyncio.Event()
scan_state = ScanStatus()


def _deduplicate_target(target: Path, planned_targets: set[Path], src: Path) -> Path:
    if target == src:
        return target
    if target not in planned_targets and not target.exists():
        planned_targets.add(target)
        return target

    stem = target.stem
    suffix = target.suffix
    parent = target.parent
    counter = 2
    while True:
        candidate = parent / f"{stem} ({counter}){suffix}"
        if candidate not in planned_targets and not candidate.exists():
            planned_targets.add(candidate)
            return candidate
        counter += 1


async def run_scan(trigger: str = "manual") -> None:
    async with scan_lock:
        stop_event.clear()
        runtime_cfg = load_runtime_config()

        logger.info(
            "Avvio scansione (trigger=%s, DRY_RUN=%s, OLLAMA_URL=%s, MODEL=%s, SAVE_EVERY=%d)",
            trigger,
            DRY_RUN,
            OLLAMA_URL,
            OLLAMA_MODEL,
            SAVE_EVERY,
        )

        files = discover_media_files()
        planned_targets: set[Path] = set()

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
                        parsed = await execute_pipeline(client, category_hint, src, runtime_cfg)
                        raw_target = build_target_path(category_hint, src, parsed)
                        target = _deduplicate_target(raw_target, planned_targets, src)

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

async def execute_pipeline(
    client: httpx.AsyncClient,
    category_hint: Literal["serie", "film"],
    src: Path,
    runtime_cfg: dict[str, Any],
) -> ParsedMedia:
    steps: list[dict[str, Any]] = runtime_cfg.get("pipeline") or DEFAULT_PIPELINE
    file_name_for_llm = src.name
    parsed: ParsedMedia | None = None

    for step in steps:
        if not step.get("enabled", True):
            continue
        step_name = step.get("name")

        if step_name == "clean_input":
            file_name_for_llm = clean_text_for_llm(src.name) or src.name
        elif step_name == "llm_parse":
            parsed = await ask_ollama(
                client,
                category_hint,
                src,
                runtime_cfg,
                file_name_override=file_name_for_llm,
                apply_clean=False,
            )
        elif step_name == "anidb_refine":
            if parsed is None:
                raise ValueError("Step 'anidb_refine' configurato prima di 'llm_parse'")
            parsed = await refine_for_anidb(
                client,
                src,
                parsed,
                runtime_cfg,
                category_hint=category_hint,
                apply_clean=False,
            )
        elif step_name == "clean_output":
            if parsed is None:
                raise ValueError("Step 'clean_output' configurato prima di 'llm_parse'")
            parsed = clean_parsed_media(parsed, src=src, category_hint=category_hint)
        else:
            logger.warning("Step pipeline sconosciuto ignorato: %s", step_name)

    if parsed is None:
        raise ValueError("La pipeline non ha prodotto alcun risultato (step 'llm_parse' mancante o disabilitato)")

    return parsed
