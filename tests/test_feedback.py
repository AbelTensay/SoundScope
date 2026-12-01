"""Unit tests for persistent FeedbackStore."""

from pathlib import Path

import pytest

from soundscope.feedback import FeedbackStore


def test_feedback_record_persist_and_exclude(tmp_path: Path) -> None:
    fb_path = tmp_path / "feedback.json"
    store = FeedbackStore(fb_path)

    store.record("ss_001", "like")
    store.record("ss_002", "dislike")
    store.record("ss_003", "hide")

    reloaded = FeedbackStore(fb_path)
    assert reloaded.get("ss_001") == "like"
    assert reloaded.get("ss_002") == "dislike"
    assert reloaded.get("ss_003") == "hide"
    assert reloaded.excluded_ids(include_disliked=True) == {"ss_002", "ss_003"}
    assert reloaded.excluded_ids(include_disliked=False) == {"ss_003"}

    assert reloaded.clear("ss_002") is True
    assert reloaded.clear("ss_999") is False
    assert reloaded.get("ss_002") is None


def test_feedback_rejects_invalid_status(tmp_path: Path) -> None:
    store = FeedbackStore(tmp_path / "feedback.json")
    with pytest.raises(ValueError, match="Invalid feedback status"):
        store.record("ss_001", "favorite")  # type: ignore[arg-type]
