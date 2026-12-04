from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import yaml

# Variabili d'ambiente
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_OLLAMA_RESPONSES = os.getenv("LOG_OLLAMA_RESPONSES", "true").lower() in ("1", "true", "yes", "on")
SAVE_EVERY = max(1, int(os.getenv("SAVE_EVERY", "10")))
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "180.0"))

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://192.168.1.26:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_TIMEOUT_RETRIES = max(0, int(os.getenv("OLLAMA_TIMEOUT_RETRIES", "2")))
OLLAMA_RETRY_DELAY = max(0.0, float(os.getenv("OLLAMA_RETRY_DELAY", "2.0")))

SERIE_DIR = Path(os.getenv("SERIE_DIR", "/media/Archivio/ANIME/Serie"))
FILM_DIR = Path(os.getenv("FILM_DIR", "/media/Archivio/ANIME/Film"))
DATA_DIR = Path(os.getenv("DATA_DIR", "/app/data"))
CONFIG_FILE = Path(os.getenv("CONFIG_FILE", str(DATA_DIR / "config.yaml")))

DRY_RUN = os.getenv("DRY_RUN", "true").lower() in ("1", "true", "yes", "on")

VIDEO_EXTENSIONS = {".mkv", ".mp4", ".avi", ".m4v", ".webm"}
PROCESSED_FILE = DATA_DIR / "processed.json"
PENDING_FILE = DATA_DIR / "pending_actions.json"

# Setup Logging centralizzato
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("anime-renamer")

# Default YAML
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
        logger.debug("File config YAML non trovato (%s), uso default.", CONFIG_FILE)
        return cfg

    try:
        with CONFIG_FILE.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    except Exception as exc:
        logger.warning("Errore lettura %s (%s), mantengo i default.", CONFIG_FILE, exc)
        return cfg

    if not isinstance(raw, dict):
        logger.warning("Formato non valido in %s (atteso dict), mantengo i default.", CONFIG_FILE)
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

        if "timeout_retries" in ollama_cfg and ollama_cfg["timeout_retries"] is not None:
            cfg["timeout_retries"] = max(0, int(ollama_cfg["timeout_retries"]))
        else:
            cfg["timeout_retries"] = OLLAMA_TIMEOUT_RETRIES

        if "retry_delay" in ollama_cfg and ollama_cfg["retry_delay"] is not None:
            cfg["retry_delay"] = max(0.0, float(ollama_cfg["retry_delay"]))
        else:
            cfg["retry_delay"] = OLLAMA_RETRY_DELAY
    else:
        cfg["timeout_retries"] = OLLAMA_TIMEOUT_RETRIES
        cfg["retry_delay"] = OLLAMA_RETRY_DELAY
    return cfg