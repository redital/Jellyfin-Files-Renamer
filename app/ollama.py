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
    ANIDB_STEP_ENABLED,
    ANIDB_STEP_MODEL,
    ANIDB_STEP_TEMPERATURE,
    ANIDB_STEP_TOP_P,
    ANIDB_STEP_NUM_PREDICT,
    DEFAULT_ANIDB_SYSTEM_PROMPT,
    DEFAULT_ANIDB_USER_TEMPLATE,
    load_runtime_config,
    logger,
)
from .media import clean_parsed_media, clean_text_for_llm, strip_control_chars
from .models import AniDBParsed, ParsedMedia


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
    file_name_override: str | None = None,
    apply_clean: bool = True,
) -> ParsedMedia:
    cfg = runtime_cfg or load_runtime_config()
    system_prompt: str = cfg["system_prompt"]
    few_shot: list[Any] = cfg.get("few_shot") or []
    options: dict[str, Any] = cfg.get("options") or DEFAULT_OLLAMA_OPTIONS

    effective_file_name = (
        file_name_override
        if file_name_override is not None
        else (clean_text_for_llm(src.name) or src.name)
    )

    user_template: str = cfg.get("user_template") or DEFAULT_USER_TEMPLATE
    template_vars = {
        "category_hint": category_hint,
        "parent_folder": strip_control_chars(src.parent.name),
        "file_name": effective_file_name,
        "full_path": strip_control_chars(str(src)),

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
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500:
                raise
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
    if apply_clean:
        parsed = clean_parsed_media(parsed, src=src, category_hint=category_hint)

    if LOG_OLLAMA_RESPONSES:
        logger.info("Ollama parsed per '%s': %s", src.name, parsed.model_dump())

    return parsed


async def refine_for_anidb(
    client: httpx.AsyncClient,
    src: Path,
    parsed: ParsedMedia,
    runtime_cfg: dict[str, Any] | None = None,
    category_hint: Literal["serie", "film"] | None = None,
    apply_clean: bool = True,
) -> ParsedMedia:
    cfg = runtime_cfg or load_runtime_config()
    step_cfg: dict[str, Any] = cfg.get("anidb_step") or {}
    if not step_cfg.get("enabled", ANIDB_STEP_ENABLED):
        return parsed

    model: str = step_cfg.get("model", ANIDB_STEP_MODEL) or OLLAMA_MODEL
    system_prompt: str = step_cfg.get("system_prompt", DEFAULT_ANIDB_SYSTEM_PROMPT)
    user_template: str = (
        step_cfg.get("user_template", DEFAULT_ANIDB_USER_TEMPLATE)
        or "Cartella padre: {parent_folder}\nNome file: {file_name}\n"
        "Attuali: categoria={categoria}, titolo={titolo}, stagione={stagione}, episodio={episodio}"
    )
    options: dict[str, Any] = step_cfg.get("options") or {
        "temperature": ANIDB_STEP_TEMPERATURE,
        "top_p": ANIDB_STEP_TOP_P,
        "num_predict": ANIDB_STEP_NUM_PREDICT,
    }

    user_prompt = user_template.format(
        parent_folder=src.parent.name,
        file_name=src.name,
        categoria=parsed.categoria,
        titolo=parsed.titolo,
        stagione=parsed.stagione,
        episodio=parsed.episodio,
    )

    payload: dict[str, Any] = {
        "model": model,
        "stream": False,
        "format": AniDBParsed.model_json_schema(),
        "options": options,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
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
                logger.warning("Step AniDB in timeout su '%s', mantengo parsing base.", src.name)
                return parsed
            delay = base_delay * (attempt + 1)
            logger.warning(
                "Timeout step AniDB su '%s' (%s), tentativo %d/%d tra %.1fs...",
                src.name,
                type(exc).__name__,
                attempt + 1,
                max_retries,
                delay,
            )
            await asyncio.sleep(delay)

    assert resp is not None
    content = (resp.json().get("message") or {}).get("content", "")
    if LOG_OLLAMA_RESPONSES:
        logger.info("AniDB step raw response per '%s': %s", src.name, content)
    else:
        logger.debug("AniDB step raw response per '%s': %s", src.name, content)

    anidb_data = AniDBParsed.model_validate(json.loads(extract_json_block(content)))
    merged = parsed.model_copy(
        update={
            "categoria": anidb_data.categoria,
            "titolo": anidb_data.titolo,
            "stagione": anidb_data.stagione,
            "episodio": anidb_data.episodio,
        }
    )
    if apply_clean:
        merged = clean_parsed_media(merged, src=src, category_hint=category_hint)

    if LOG_OLLAMA_RESPONSES:
        logger.info("AniDB step merged per '%s': %s", src.name, merged.model_dump())

    return merged