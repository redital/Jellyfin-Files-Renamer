from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import DATA_DIR, DRY_RUN, PENDING_FILE, PROCESSED_FILE, logger

proposed_items: list[dict[str, Any]] = []
errors_items: list[dict[str, Any]] = []
processed_map: dict[str, dict[str, Any]] = {}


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
    global processed_map, proposed_items, errors_items
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    processed_map.clear()
    processed_map.update(load_json_safe(PROCESSED_FILE, {}))
    
    pending_data = load_json_safe(PENDING_FILE, {})
    proposed_items.clear()
    errors_items.clear()
    if isinstance(pending_data, dict):
        proposed_items.extend(pending_data.get("items") or [])
        errors_items.extend(pending_data.get("errors") or [])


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


def file_signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"size": stat.st_size, "mtime": stat.st_mtime}


def is_already_processed(path: Path, sig: dict[str, Any]) -> bool:
    entry = processed_map.get(str(path))
    if not entry:
        return False
    return entry.get("size") == sig["size"] and entry.get("mtime") == sig["mtime"]