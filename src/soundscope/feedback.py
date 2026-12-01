"""Persistent local store for user track feedback (like, dislike, hide)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

FeedbackStatus = Literal["like", "dislike", "hide"]
VALID_FEEDBACK_STATUSES: tuple[str, ...] = ("like", "dislike", "hide")


class FeedbackStore:
    """JSON-backed persistence for per-track user feedback."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._records: dict[str, FeedbackStatus] = self._load()

    def _load(self) -> dict[str, FeedbackStatus]:
        if not self.path.exists():
            return {}
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Feedback file {self.path} must contain a JSON object")
        records: dict[str, FeedbackStatus] = {}
        for track_id, status in data.items():
            if status in VALID_FEEDBACK_STATUSES:
                records[str(track_id)] = status  # type: ignore[assignment]
        return records

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self._records, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def record(self, track_id: str, status: FeedbackStatus) -> None:
        """Save like, dislike, or hide status for a track_id."""
        if status not in VALID_FEEDBACK_STATUSES:
            raise ValueError(
                f"Invalid feedback status {status!r}; expected one of {VALID_FEEDBACK_STATUSES}"
            )
        self._records[track_id] = status
        self._save()

    def clear(self, track_id: str) -> bool:
        """Remove stored feedback for a track_id; returns True if removed."""
        if track_id not in self._records:
            return False
        del self._records[track_id]
        self._save()
        return True

    def get(self, track_id: str) -> FeedbackStatus | None:
        """Return stored feedback status for track_id, if any."""
        return self._records.get(track_id)

    def all(self) -> dict[str, FeedbackStatus]:
        """Return a copy of all stored feedback records."""
        return dict(self._records)

    def excluded_ids(self, include_disliked: bool = True) -> set[str]:
        """Return track_ids that should be excluded from recommendations."""
        excluded_statuses = {"hide", "dislike"} if include_disliked else {"hide"}
        return {
            track_id
            for track_id, status in self._records.items()
            if status in excluded_statuses
        }
