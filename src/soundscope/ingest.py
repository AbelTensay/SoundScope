"""Catalog ingestion, normalization, and validation reporting for SoundScope."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from soundscope.models import RowError, Track, ValidationReport


def _prepare_row(raw_row: dict[str, Any]) -> dict[str, Any]:
    """Normalize input column aliases and units before Track validation."""
    row = dict(raw_row)

    # Support singular 'genre' column as an alias for 'genres'
    if "genres" not in row and "genre" in row:
        row["genres"] = row.pop("genre")

    # Convert duration_ms to duration_sec when duration_sec is absent/blank
    raw_sec = row.get("duration_sec")
    has_sec = raw_sec is not None and str(raw_sec).strip() != ""
    raw_ms = row.get("duration_ms")
    has_ms = raw_ms is not None and str(raw_ms).strip() != ""

    if not has_sec and has_ms:
        try:
            row["duration_sec"] = float(raw_ms) / 1000.0
        except (TypeError, ValueError) as exc:
            raise ValueError(f"duration_ms: invalid numeric value {raw_ms!r}") from exc

    return row


def _read_raw_rows(path: Path) -> list[dict[str, Any]]:
    """Read raw row dictionaries from a CSV or JSON file."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]

    if suffix == ".json":
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, list) or not all(
            isinstance(item, dict) for item in payload
        ):
            raise ValueError("JSON catalog must be a list of track objects")
        return payload

    raise ValueError(f"Unsupported catalog format {suffix!r}; expected .csv or .json")


def _format_validation_error(exc: ValidationError) -> str:
    """Format Pydantic ValidationError into a concise, actionable message."""
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ())) or "row"
        parts.append(f"{loc}: {err.get('msg', 'invalid value')}")
    return "; ".join(parts)


def load_catalog(path: Path | str) -> tuple[list[Track], ValidationReport]:
    """Load, validate, and deduplicate a CSV or JSON track catalog.

    Returns:
        A tuple of ``(accepted_tracks, validation_report)``.
    """
    catalog_path = Path(path)
    if not catalog_path.exists():
        raise FileNotFoundError(f"Catalog file not found: {catalog_path}")

    raw_rows = _read_raw_rows(catalog_path)
    report = ValidationReport(total_rows=len(raw_rows))
    tracks: list[Track] = []
    seen_keys: set[tuple[str, str]] = set()
    seen_ids: set[str] = set()

    for idx, raw_row in enumerate(raw_rows, start=1):
        raw_title = (
            str(raw_row["title"]).strip()
            if raw_row.get("title") is not None
            else None
        )
        try:
            prepared = _prepare_row(raw_row)
            track = Track(**prepared)
        except ValidationError as exc:
            report.rejected.append(
                RowError(
                    row_number=idx,
                    reason=_format_validation_error(exc),
                    raw_title=raw_title,
                )
            )
            continue
        except ValueError as exc:
            report.rejected.append(
                RowError(
                    row_number=idx,
                    reason=str(exc),
                    raw_title=raw_title,
                )
            )
            continue

        if track.dedup_key in seen_keys or (
            track.track_id is not None and track.track_id in seen_ids
        ):
            report.duplicates_skipped += 1
            continue

        seen_keys.add(track.dedup_key)
        if track.track_id is not None:
            seen_ids.add(track.track_id)

        tracks.append(track)
        report.accepted += 1
        if not track.is_complete:
            report.incomplete += 1

    return tracks, report
