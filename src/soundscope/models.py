"""Core data schemas and validation rules for SoundScope."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

NUMERIC_FEATURE_NAMES: tuple[str, ...] = (
    "tempo",
    "energy",
    "valence",
    "acousticness",
    "duration_sec",
)
MIN_FEATURES_FOR_RANKING: int = 2


def _normalize_text(value: Any, field_name: str) -> str:
    """Trim and collapse internal whitespace; reject missing or empty strings."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a non-empty string")
    cleaned = " ".join(value.split())
    if not cleaned:
        raise ValueError(f"{field_name} cannot be empty")
    return cleaned


def _parse_genres(value: Any) -> list[str]:
    """Normalize delimited string or sequence of genre/tag names."""
    if value is None:
        return []
    if isinstance(value, str):
        raw_items = re.split(r"[,;]", value)
    elif isinstance(value, (list, tuple, set)):
        raw_items = [str(item) for item in value]
    else:
        raise ValueError("genres must be a delimited string or list of strings")

    seen: set[str] = set()
    normalized: list[str] = []
    for item in raw_items:
        tag = " ".join(item.lower().split())
        if tag and tag not in seen:
            seen.add(tag)
            normalized.append(tag)
    return normalized


def _blank_to_none(value: Any) -> Any:
    """Treat blank strings from CSV/JSON cells as missing (None), never 0.0."""
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return value


class Track(BaseModel):
    """Canonical validated track record.

    Missing numeric features are stored explicitly as ``None`` rather than
    imputed with zeros so downstream similarity logic only compares available data.
    """

    track_id: str | None = None
    title: str
    artist: str
    genres: list[str] = Field(default_factory=list)
    tempo: float | None = Field(default=None, ge=20.0, le=300.0)
    energy: float | None = Field(default=None, ge=0.0, le=1.0)
    valence: float | None = Field(default=None, ge=0.0, le=1.0)
    acousticness: float | None = Field(default=None, ge=0.0, le=1.0)
    duration_sec: float | None = Field(default=None, ge=10.0, le=3600.0)

    @field_validator("title", mode="before")
    @classmethod
    def validate_title(cls, value: Any) -> str:
        return _normalize_text(value, "title")

    @field_validator("artist", mode="before")
    @classmethod
    def validate_artist(cls, value: Any) -> str:
        return _normalize_text(value, "artist")

    @field_validator("genres", mode="before")
    @classmethod
    def validate_genres(cls, value: Any) -> list[str]:
        return _parse_genres(value)

    @field_validator(
        "tempo",
        "energy",
        "valence",
        "acousticness",
        "duration_sec",
        mode="before",
    )
    @classmethod
    def validate_optional_numeric(cls, value: Any) -> Any:
        return _blank_to_none(value)

    @field_validator("track_id", mode="before")
    @classmethod
    def validate_track_id(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned or None

    @model_validator(mode="after")
    def ensure_track_id(self) -> Track:
        """Generate a deterministic track_id from normalized artist and title if omitted."""
        if not self.track_id:
            digest = hashlib.sha1(
                f"{self.artist.lower()}::{self.title.lower()}".encode("utf-8")
            ).hexdigest()[:12]
            self.track_id = f"trk_{digest}"
        return self

    def available_numeric_features(self) -> list[str]:
        """Return names of numeric features that are present (non-None)."""
        return [
            name for name in NUMERIC_FEATURE_NAMES if getattr(self, name) is not None
        ]

    @property
    def is_complete(self) -> bool:
        """True when all five numeric features are present."""
        return len(self.available_numeric_features()) == len(NUMERIC_FEATURE_NAMES)

    @property
    def is_rankable(self) -> bool:
        """True when enough numeric features exist for baseline similarity."""
        return len(self.available_numeric_features()) >= MIN_FEATURES_FOR_RANKING

    @property
    def dedup_key(self) -> tuple[str, str]:
        """Normalized identity key used to detect duplicate tracks."""
        return (self.artist.lower(), self.title.lower())


class RowError(BaseModel):
    """Actionable error details for a single rejected input row."""

    row_number: int
    reason: str
    raw_title: str | None = None


class ValidationReport(BaseModel):
    """Summary of catalog ingestion and validation outcomes."""

    total_rows: int = 0
    accepted: int = 0
    incomplete: int = 0
    duplicates_skipped: int = 0
    rejected: list[RowError] = Field(default_factory=list)


class SimilarityBreakdown(BaseModel):
    """Transparent per-feature similarity breakdown between seed and candidate."""

    total_score: float
    numeric_score: float
    genre_score: float | None = None
    shared_features: list[str]
    missing_on_seed: list[str] = Field(default_factory=list)
    missing_on_candidate: list[str] = Field(default_factory=list)
    feature_closeness: dict[str, float]
    shared_genres: list[str] = Field(default_factory=list)


class Recommendation(BaseModel):
    """A ranked track recommendation with score, breakdown, and explanation."""

    track: Track
    score: float
    breakdown: SimilarityBreakdown
    explanation: str
