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
QUARANTINE_DIR = Path(os.getenv("QUARANTINE_DIR", "/media/Archivio/ANIME/Quarantena"))
DATA_DIR = Path(os.getenv("DATA_DIR", "/app/data"))
CONFIG_FILE = Path(os.getenv("CONFIG_FILE", str(DATA_DIR / "config.yaml")))

DRY_RUN = os.getenv("DRY_RUN", "true").lower() in ("1", "true", "yes", "on")

VIDEO_EXTENSIONS = {".mkv", ".mp4", ".avi", ".m4v", ".webm"}
PROCESSED_FILE = DATA_DIR / "processed.json"
VERIFIED_FILE = DATA_DIR / "verified.json"
PENDING_FILE = DATA_DIR / "pending_actions.json"

ANIDB_STEP_ENABLED = os.getenv("ANIDB_STEP_ENABLED", "true").lower() in ("1", "true", "yes", "on")
ANIDB_STEP_MODEL = os.getenv("ANIDB_STEP_MODEL", OLLAMA_MODEL)
ANIDB_STEP_TEMPERATURE = float(os.getenv("ANIDB_STEP_TEMPERATURE", "0.1"))
ANIDB_STEP_TOP_P = float(os.getenv("ANIDB_STEP_TOP_P", "0.1"))
ANIDB_STEP_NUM_PREDICT = int(os.getenv("ANIDB_STEP_NUM_PREDICT", "80"))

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

DEFAULT_ANIDB_SYSTEM_PROMPT = (
    "Sei un assistente per il riconoscimento su AniDB. "
    "Rispondi ESCLUSIVAMENTE con un oggetto JSON valido con i soli campi richiesti: "
    '{"categoria":"serie|film","titolo":"string","stagione":1,"episodio":1}. '
    "Non toccare altri dati. Usa la cartella padre come riferimento principale per il titolo "
    "(0 per OVA/Special, null per stagione/episodio solo se film)."
)
DEFAULT_ANIDB_USER_TEMPLATE = (
    "Cartella padre: {parent_folder}\n"
    "Nome file: {file_name}\n"
    "Attuali: categoria={categoria}, titolo={titolo}, stagione={stagione}, episodio={episodio}"
)

DEFAULT_REGEX_PARSER_CONFIG: dict[str, Any] = {
    "enabled": True,
    "file_patterns": [
        r"^.+?_Ep_(?P<ep>\d+)(?:[_\s]+(?P<ver>SUB[_\s]ITA|DUB[_\s]ITA|ITA))?\.(?:mp4|mkv|avi|m4v|webm)$",
        r"^.+?[_\s\.\-\]]S(?P<file_season>\d{1,2})E(?P<ep>\d{1,3})(?:[_\s\.\-\[]+(?P<ver>SUB[_\s\-]ITA|DUB[_\s\-]ITA|ITA))?.*?\.(?:mp4|mkv|avi|m4v|webm)$",
        r"^.+?[_\s]+S(?P<file_season>\d{1,2})[_\s]+(?P<ep>\d{1,3})(?:[_\s]+(?P<ver>SUB[_\s]ITA|DUB[_\s]ITA|ITA))?\.(?:mp4|mkv|avi|m4v|webm)$",
    ],
    "file_exclude_pattern": r"\b(?:oav|ova|special|sp|epilogue|prologue)\b|\d+[-.]\d+",
    "folder_pattern": r"^(?P<title>.+?)(?:(?<!No\.) (?P<season>[2-9]))?(?:\s*\((?P<year>(?:19|20)\d{2})\))?(?:\s*\((?P<folder_ver>SUB[_\s]?ITA|DUB[_\s]?ITA|ITA)\))?$",
    "folder_exclude_pattern": r"[\[\]]|\b(?:part|parte|cour|season|stagione|ova|oav|ona|special|specials|extra|recap|movie|film|arc|arch|final)\b|\b(?:II|III|IV|V|VI)\b",
}


DEFAULT_PIPELINE: list[dict[str, Any]] = [
    {"name": "clean_input", "enabled": True},
    {"name": "llm_parse", "enabled": True},
    {"name": "anidb_refine", "enabled": ANIDB_STEP_ENABLED},
    {"name": "clean_output", "enabled": True},
]


def _default_config_status() -> dict[str, Any]:
    return {
        "file": str(CONFIG_FILE),
        "exists": CONFIG_FILE.exists(),
        "loaded_from_file": False,
        "used_fallback": True,
        "error": None,
    }


def load_runtime_config() -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "user_template": DEFAULT_USER_TEMPLATE,
        "few_shot": [],
        "options": dict(DEFAULT_OLLAMA_OPTIONS),
        "regex_parser": dict(DEFAULT_REGEX_PARSER_CONFIG),
        "pipeline": [dict(step) for step in DEFAULT_PIPELINE],
        "config_status": _default_config_status(),
    }

    if not CONFIG_FILE.exists():
        logger.debug("File config YAML non trovato (%s), uso default.", CONFIG_FILE)
        cfg["config_status"]["error"] = f"File non trovato: {CONFIG_FILE}"
        return cfg

    try:
        with CONFIG_FILE.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    except Exception as exc:
        err_detail = f"{type(exc).__name__}: {exc}"
        logger.warning("Errore lettura %s (%s), mantengo i default.", CONFIG_FILE, err_detail)
        cfg["config_status"]["error"] = err_detail
        return cfg

    if not isinstance(raw, dict):
        err_detail = f"Formato non valido in {CONFIG_FILE}: atteso dict, ricevuto {type(raw).__name__}"
        logger.warning("%s, mantengo i default.", err_detail)
        cfg["config_status"]["error"] = err_detail
        return cfg

    cfg["config_status"]["loaded_from_file"] = True
    cfg["config_status"]["used_fallback"] = False
    cfg["config_status"]["error"] = None

    regex_cfg = raw.get("regex_parser")
    if isinstance(regex_cfg, dict):
        if "enabled" in regex_cfg and regex_cfg["enabled"] is not None:
            cfg["regex_parser"]["enabled"] = bool(regex_cfg["enabled"])
        if isinstance(regex_cfg.get("file_patterns"), list):
            patterns = [p.strip() for p in regex_cfg["file_patterns"] if isinstance(p, str) and p.strip()]
            if patterns:
                cfg["regex_parser"]["file_patterns"] = patterns
        for key in ("file_exclude_pattern", "folder_pattern", "folder_exclude_pattern"):
            if isinstance(regex_cfg.get(key), str) and regex_cfg[key].strip():
                cfg["regex_parser"][key] = regex_cfg[key].strip()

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

    cfg["anidb_step"] = {
        "enabled": ANIDB_STEP_ENABLED,
        "model": ANIDB_STEP_MODEL,
        "system_prompt": DEFAULT_ANIDB_SYSTEM_PROMPT,
        "user_template": DEFAULT_ANIDB_USER_TEMPLATE,
        "options": {
            "temperature": ANIDB_STEP_TEMPERATURE,
            "top_p": ANIDB_STEP_TOP_P,
            "num_predict": ANIDB_STEP_NUM_PREDICT,
        },
    }

    anidb_cfg = raw.get("anidb_step")
    if isinstance(anidb_cfg, dict):
        if "enabled" in anidb_cfg and anidb_cfg["enabled"] is not None:
            cfg["anidb_step"]["enabled"] = bool(anidb_cfg["enabled"])
        if isinstance(anidb_cfg.get("model"), str) and anidb_cfg["model"].strip():
            cfg["anidb_step"]["model"] = anidb_cfg["model"].strip()
        if isinstance(anidb_cfg.get("system_prompt"), str) and anidb_cfg["system_prompt"].strip():
            cfg["anidb_step"]["system_prompt"] = anidb_cfg["system_prompt"].strip()
        if isinstance(anidb_cfg.get("user_template"), str) and anidb_cfg["user_template"].strip():
            cfg["anidb_step"]["user_template"] = anidb_cfg["user_template"].strip()
        if isinstance(anidb_cfg.get("options"), dict):
            for opt_key in ("temperature", "top_p", "num_predict", "top_k", "repeat_penalty"):
                if opt_key in anidb_cfg["options"] and anidb_cfg["options"][opt_key] is not None:
                    cfg["anidb_step"]["options"][opt_key] = anidb_cfg["options"][opt_key]
        for opt_key in ("temperature", "top_p", "num_predict"):
            if opt_key in anidb_cfg and anidb_cfg[opt_key] is not None:
                cfg["anidb_step"]["options"][opt_key] = anidb_cfg[opt_key]

    raw_pipeline = raw.get("pipeline")
    if isinstance(raw_pipeline, list):
        steps: list[dict[str, Any]] = []
        for item in raw_pipeline:
            if isinstance(item, str) and item.strip():
                steps.append({"name": item.strip(), "enabled": True})
            elif isinstance(item, dict) and isinstance(item.get("name"), str) and item["name"].strip():
                step_entry = {k: v for k, v in item.items() if k != "enabled"}
                step_entry["name"] = item["name"].strip()
                step_entry["enabled"] = True if item.get("enabled") is None else bool(item["enabled"])
                steps.append(step_entry)
        if steps:
            cfg["pipeline"] = steps

    if isinstance(anidb_cfg, dict) and "enabled" in anidb_cfg and anidb_cfg["enabled"] is not None:
        has_explicit_pipeline_anidb = any(
            isinstance(x, dict) and x.get("name") == "anidb_refine" and "enabled" in x and x["enabled"] is not None
            for x in (raw_pipeline or [])
        )
        if not has_explicit_pipeline_anidb:
            for step in cfg["pipeline"]:
                if step.get("name") == "anidb_refine":
                    step["enabled"] = bool(anidb_cfg["enabled"])

    return cfg
