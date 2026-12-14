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
    QUARANTINE_DIR,
    SAVE_EVERY,
    load_runtime_config,
    logger,
)

from .media import has_episode_hint, build_target_path, clean_parsed_media, clean_text_for_llm, discover_media_files
from .models import ParsedMedia, ScanStatus
from .anidb import identify
from .ollama import ask_ollama
from .regex_parser import parse_with_regex
from .storage import (
    errors_items,
    file_signature,
    is_already_processed,
    is_verified,
    persist_state,
    processed_map,
    proposed_items,
    prune_missing_records,
    remove_source_records,
    upsert_proposed_item,
    utc_now_iso,
    verified_map,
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


def _find_staged_proposal(src: Path, sig: dict[str, Any]) -> dict[str, Any] | None:
    src_str = str(src)
    for item in proposed_items:
        if item.get("from") == src_str and not item.get("applied"):
            staged_sig = item.get("signature")
            if staged_sig is None or (
                staged_sig.get("size") == sig["size"] and staged_sig.get("mtime") == sig["mtime"]
            ):
                return item
    return None


async def run_verify(trigger: str = "manual") -> None:
    """Scheletro per la verifica dei file (inclusi .nfo) e popolamento di verified_map."""
    async with scan_lock:
        stop_event.clear()
        logger.warning("TODO: implementare logica di verifica file e controllo .nfo (trigger=%s)", trigger)

        prune_missing_records()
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

        persist_state("verify_start")

        try:
            for idx, (_, src) in enumerate(files, start=1):
                if stop_event.is_set():
                    logger.warning("Interruzione richiesta durante la verifica.")
                    break

                scan_state.current_file = str(src)
                if not src.exists():
                    remove_source_records(src, reason="file non trovato durante verifica")
                    continue

                # TODO: valutare file e relativi .nfo; se ok, registrare in verified_map[str(src)]
                # con stessa struttura di processed_map ({**file_signature(src), "verified_at": utc_now_iso()})
                scan_state.processed_in_run += 1

                if idx % SAVE_EVERY == 0:
                    persist_state(f"verify_batch_{idx}")
        finally:
            scan_state.current_file = None
            scan_state.running = False
            scan_state.finished_at = utc_now_iso()
            persist_state("verify_finished")
            logger.info(
                "Verifica terminata (TODO): total=%d, processed=%d, verified_count=%d",
                scan_state.total_files,
                scan_state.processed_in_run,
                len(verified_map),
            )


async def apply_staged_pending(trigger: str = "apply_pending") -> dict[str, int]:
    """Applica direttamente le proposte calcolate in dry-run (solo se DRY_RUN=False), rispettando verified_map."""
    async with scan_lock:
        stop_event.clear()

        if DRY_RUN:
            raise RuntimeError("Impossibile applicare le proposte mentre DRY_RUN=true.")

        pruned = prune_missing_records()
        pending_to_apply = [item for item in list(proposed_items) if not item.get("applied")]

        scan_state.running = True
        scan_state.started_at = utc_now_iso()
        scan_state.finished_at = None
        scan_state.total_files = len(pending_to_apply)
        scan_state.processed_in_run = 0
        scan_state.skipped_already_processed = 0
        scan_state.proposed_count = 0
        scan_state.applied_count = 0
        scan_state.errors_count = 0
        scan_state.current_file = None
        scan_state.last_error = None

        planned_targets: set[Path] = set()
        skipped_missing = pruned["removed_proposed"]

        persist_state("apply_start")

        try:
            for idx, item in enumerate(pending_to_apply, start=1):
                if stop_event.is_set():
                    logger.warning("Interruzione richiesta durante l'applicazione delle proposte.")
                    break

                src = Path(item["from"])
                scan_state.current_file = str(src)

                if not src.exists():
                    remove_source_records(src, reason="file non trovato / spostato in quarantena")
                    skipped_missing += 1
                    continue

                sig = file_signature(src)
                if is_verified(src, sig):
                    logger.info("[VERIFIED/SKIP] File marcato in verified_map (da non toccare): '%s'", src)
                    remove_source_records(src, reason="presente in verified_map")
                    scan_state.skipped_already_processed += 1
                    continue

                if (item.get("parsed") or {}).get("match_status") in ("da_confermare", "assente"):
                    continue
                try:
                    raw_target = Path(item["to"])
                    target = _deduplicate_target(raw_target, planned_targets, src)

                    if target != src:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(src), str(target))
                        item["to"] = str(target)
                        item["dry_run"] = False
                        item["applied"] = True
                        item["applied_at"] = utc_now_iso()
                        upsert_proposed_item(item)

                        new_sig = file_signature(target)
                        processed_map.pop(str(src), None)
                        processed_map[str(target)] = {
                            **new_sig,
                            "status": "applied",
                            "moved_from": str(src),
                            "processed_at": utc_now_iso(),
                        }
                        scan_state.applied_count += 1
                        logger.info("[APPLIED] Spostato da proposta: '%s' -> '%s'", src, target)
                    else:
                        processed_map[str(src)] = {
                            **sig,
                            "status": "applied",
                            "target": str(target),
                            "processed_at": utc_now_iso(),
                        }
                        remove_source_records(src, reason="già conforme")

                    scan_state.processed_in_run += 1

                except OSError as exc:
                    err_msg = f"{type(exc).__name__}: {exc}"
                    logger.error("Errore applicazione proposta su '%s': %s", src, err_msg)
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
                    persist_state(f"apply_batch_{idx}")

        finally:
            scan_state.current_file = None
            scan_state.running = False
            scan_state.finished_at = utc_now_iso()
            persist_state("apply_finished")
            logger.info(
                "Applicazione proposte terminata: total=%d, applied=%d, skipped_missing=%d, errors=%d",
                scan_state.total_files,
                scan_state.applied_count,
                skipped_missing,
                scan_state.errors_count,
            )

        return {
            "total": scan_state.total_files,
            "applied": scan_state.applied_count,
            "skipped_missing": skipped_missing,
            "errors": scan_state.errors_count,
        }


async def run_scan(trigger: str = "manual") -> None:
    async with scan_lock:
        stop_event.clear()
        runtime_cfg = load_runtime_config()

        logger.info(
            "Avvio scansione (trigger=%s, DRY_RUN=%s, QUARANTINE_DIR=%s, OLLAMA_URL=%s, MODEL=%s, SAVE_EVERY=%d)",
            trigger,
            DRY_RUN,
            QUARANTINE_DIR,
            OLLAMA_URL,
            OLLAMA_MODEL,
            SAVE_EVERY,
        )

        # Ripulisce ad ogni scan i file che non esistono più da processed_map / verified_map / pending
        prune_missing_records()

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
                        remove_source_records(src, reason="file non trovato / spostato in quarantena")
                        continue

                    sig = file_signature(src)
                    if is_already_processed(src, sig, dry_run=DRY_RUN):
                        scan_state.skipped_already_processed += 1
                        continue

                    try:
                        staged = None if DRY_RUN else _find_staged_proposal(src, sig)

                        if staged is not None:
                            parsed = ParsedMedia.model_validate(staged["parsed"])
                            raw_target = Path(staged["to"])
                        else:
                            parsed = await execute_pipeline(client, category_hint, src, runtime_cfg)
                            raw_target = build_target_path(category_hint, src, parsed)

                        target = _deduplicate_target(raw_target, planned_targets, src)

                        if target != src:
                            if not DRY_RUN and is_verified(src, sig):
                                logger.info("[VERIFIED/SKIP] File in verified_map, non applico modifica: '%s'", src)
                                remove_source_records(src, reason="presente in verified_map")
                                scan_state.skipped_already_processed += 1
                                continue

                            action_record = {
                                "from": str(src),
                                "to": str(target),
                                "dry_run": DRY_RUN,
                                "signature": sig,
                                "parsed": parsed.model_dump(),
                                "timestamp": utc_now_iso(),
                            }

                            if DRY_RUN:
                                upsert_proposed_item(action_record)
                                scan_state.proposed_count += 1
                                logger.info("[DRY_RUN] Proposta: '%s' -> '%s'", src, target)
                                processed_map[str(src)] = {
                                    **sig,
                                    "status": "dry_run",
                                    "target": str(target),
                                    "processed_at": utc_now_iso(),
                                }
                            else:
                                target.parent.mkdir(parents=True, exist_ok=True)
                                shutil.move(str(src), str(target))
                                action_record["applied"] = True
                                action_record["applied_at"] = utc_now_iso()
                                upsert_proposed_item(action_record)
                                scan_state.applied_count += 1
                                logger.info("[APPLIED] Spostato: '%s' -> '%s'", src, target)

                                new_sig = file_signature(target)
                                processed_map.pop(str(src), None)
                                processed_map[str(target)] = {
                                    **new_sig,
                                    "status": "applied",
                                    "moved_from": str(src),
                                    "processed_at": utc_now_iso(),
                                }
                        else:
                            logger.debug("File già conforme al percorso target: %s", src)
                            remove_source_records(src, reason="già conforme")
                            processed_map[str(src)] = {
                                **sig,
                                "status": "dry_run" if DRY_RUN else "applied",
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
            # Prima la regex, LLM solo se fallisce
            parsed = parse_with_regex(category_hint, src, runtime_cfg.get("regex_parser"))
            if parsed is not None:
                logger.info("Parsing con regex: '%s' -> %s", src.name, parsed.model_dump())
                continue
            # Senza cifre il modello inventerebbe l'episodio: in revisione senza chiamarlo
            prefilter_on = (runtime_cfg.get("prefilter") or {}).get("enabled", True)
            if prefilter_on and category_hint == "serie" and not has_episode_hint(src):
                raise ValueError(f"DA_CONFERMARE: nessun numero di episodio in '{src.name}'")
            parsed = await ask_ollama(
                client,
                category_hint,
                src,
                runtime_cfg,
                file_name_override=file_name_for_llm,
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

    search_cfg = runtime_cfg.get("anidb_search") or {}
    if search_cfg.get("enabled", True):
        parsed = await asyncio.to_thread(identify, parsed, search_cfg)
        logger.info(
            "AniDB '%s' -> %s %s %s",
            parsed.query_title,
            parsed.match_status,
            parsed.anidb_id,
            parsed.match_candidates,
        )
        # Fuori dal dry run un titolo non sicuro non si sposta mai
        if not DRY_RUN and parsed.match_status in ("da_confermare", "assente"):
            raise ValueError(f"{parsed.match_status}: {parsed.query_title} {parsed.match_candidates}")

    return parsed
