from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import DATA_DIR, DRY_RUN, PENDING_FILE, PROCESSED_FILE, VERIFIED_FILE, logger

proposed_items: list[dict[str, Any]] = []
errors_items: list[dict[str, Any]] = []
processed_map: dict[str, dict[str, Any]] = {}
verified_map: dict[str, dict[str, Any]] = {}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json_safe(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        logger.warning("Impossibile leggere %s (%s), uso default.", path, exc)
        return default


def save_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def init_storage() -> None:
    global processed_map, verified_map, proposed_items, errors_items
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    processed_map.clear()
    processed_map.update(load_json_safe(PROCESSED_FILE, {}))

    verified_map.clear()
    verified_map.update(load_json_safe(VERIFIED_FILE, {}))

    pending_data = load_json_safe(PENDING_FILE, {})
    proposed_items.clear()
    errors_items.clear()
    if isinstance(pending_data, dict):
        proposed_items.extend(pending_data.get("items") or [])
        errors_items.extend(pending_data.get("errors") or [])


def persist_state(reason: str = "periodic") -> None:
    save_json_atomic(PROCESSED_FILE, processed_map)
    save_json_atomic(VERIFIED_FILE, verified_map)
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
        "Stato salvato (%s): processed=%d, verified=%d, pending=%d, errors=%d",
        reason,
        len(processed_map),
        len(verified_map),
        len(proposed_items),
        len(errors_items),
    )


def file_signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"size": stat.st_size, "mtime": stat.st_mtime}


def _signature_matches(entry: dict[str, Any] | None, sig: dict[str, Any]) -> bool:
    if not entry:
        return False
    return entry.get("size") == sig["size"] and entry.get("mtime") == sig["mtime"]


def is_verified(path: Path, sig: dict[str, Any]) -> bool:
    """Controlla solo verified_map (file verificato / da non toccare)."""
    return _signature_matches(verified_map.get(str(path)), sig)


def is_already_processed(path: Path, sig: dict[str, Any], dry_run: bool = DRY_RUN) -> bool:
    """Controlla l'unione di processed_map e verified_map per decidere cosa escludere."""
    if is_verified(path, sig):
        return True

    entry = processed_map.get(str(path))
    if not _signature_matches(entry, sig):
        return False
    if not dry_run and entry.get("status") == "dry_run":
        return False
    return True


def upsert_proposed_item(record: dict[str, Any]) -> None:
    src_str = record.get("from")
    for idx, existing in enumerate(proposed_items):
        if existing.get("from") == src_str:
            proposed_items[idx] = record
            return
    proposed_items.append(record)


def remove_source_records(src: Path | str, reason: str = "missing") -> bool:
    src_str = str(src)
    removed = False

    if src_str in processed_map:
        del processed_map[src_str]
        removed = True

    before_items = len(proposed_items)
    proposed_items[:] = [item for item in proposed_items if item.get("from") != src_str]
    if len(proposed_items) != before_items:
        removed = True

    before_errors = len(errors_items)
    errors_items[:] = [err for err in errors_items if err.get("file") != src_str]
    if len(errors_items) != before_errors:
        removed = True

    if removed:
        logger.info("Ripulita proposta/stato per '%s' (motivo: %s)", src_str, reason)

    return removed


def prune_missing_records() -> dict[str, int]:
    removed_proposed = 0
    removed_errors = 0
    removed_processed = 0
    removed_verified = 0

    kept_items: list[dict[str, Any]] = []
    for item in proposed_items:
        if item.get("applied"):
            kept_items.append(item)
            continue
        src_str = item.get("from")
        if src_str and not Path(src_str).exists():
            removed_proposed += 1
            logger.info("Rimossa proposta pendente (file assente/in quarantena): '%s'", src_str)
        else:
            kept_items.append(item)
    proposed_items[:] = kept_items

    kept_errors: list[dict[str, Any]] = []
    for err in errors_items:
        file_str = err.get("file")
        if file_str and not Path(file_str).exists():
            removed_errors += 1
            logger.info("Rimosso errore pendente (file assente/in quarantena): '%s'", file_str)
        else:
            kept_errors.append(err)
    errors_items[:] = kept_errors

    for path_str in list(processed_map.keys()):
        if not Path(path_str).exists():
            del processed_map[path_str]
            removed_processed += 1

    for path_str in list(verified_map.keys()):
        if not Path(path_str).exists():
            del verified_map[path_str]
            removed_verified += 1

    return {
        "removed_proposed": removed_proposed,
        "removed_errors": removed_errors,
        "removed_processed": removed_processed,
        "removed_verified": removed_verified,
    }