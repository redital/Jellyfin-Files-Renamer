from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any, Literal

import httpx

from .config import (
    DEFAULT_OLLAMA_OPTIONS,
    DEFAULT_USER_TEMPLATE,
    LOG_OLLAMA_RESPONSES,
    OLLAMA_MODEL,
    OLLAMA_RETRY_DELAY,
    OLLAMA_TIMEOUT_RETRIES,
    OLLAMA_URL,
    load_runtime_config,
    logger,
)
from .media import clean_parsed_media
from .models import ParsedMedia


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
        logger.warning("Segnaposto non valido in user_template (%s), uso default.", exc)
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

    max_retries = int(cfg.get("timeout_retries", OLLAMA_TIMEOUT_RETRIES))
    base_delay = float(cfg.get("retry_delay", OLLAMA_RETRY_DELAY))

    resp: httpx.Response | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
            resp.raise_for_status()
            break
        except httpx.TimeoutException as exc:
            if attempt >= max_retries:
                raise
            delay = base_delay * (attempt + 1)
            logger.warning(
                "Timeout Ollama su '%s' (%s), tentativo %d/%d tra %.1fs...",
                src.name,
                type(exc).__name__,
                attempt + 1,
                max_retries,
                delay,
            )
            await asyncio.sleep(delay)

    assert resp is not None
    data = resp.json()

    content = (data.get("message") or {}).get("content", "")
    if LOG_OLLAMA_RESPONSES:
        logger.info("Ollama raw response per '%s': %s", src.name, content)
    else:
        logger.debug("Ollama raw response per '%s': %s", src.name, content)

    json_str = extract_json_block(content)
    parsed_dict = json.loads(json_str)
    parsed = ParsedMedia.model_validate(parsed_dict)
    parsed = clean_parsed_media(parsed, src=src)

    if LOG_OLLAMA_RESPONSES:
        logger.info("Ollama parsed per '%s': %s", src.name, parsed.model_dump())

    return parsed