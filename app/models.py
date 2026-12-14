from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class ParsedMedia(BaseModel):
    categoria: Literal["serie", "film"]
    titolo: str = Field(..., min_length=1)
    anno: int | None = None
    stagione: int | None = Field(default=None, ge=0)
    episodio: int | None = Field(default=None, ge=0)
    titolo_episodio: str | None = None
    versione: str | None = None
    query_title: str | None = None
    is_special: bool = False


class ScanStatus(BaseModel):
    running: bool = False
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

class AniDBParsed(BaseModel):
    categoria: Literal["serie", "film"]
    titolo: str = Field(..., min_length=1)
    stagione: int | None = Field(default=None, ge=0)
    episodio: int | None = Field(default=None, ge=0)