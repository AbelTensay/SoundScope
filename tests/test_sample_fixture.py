"""Smoke tests verifying the sample_catalog.csv fixture matches the Track schema."""

import csv
from pathlib import Path

from soundscope.models import Track

SAMPLE_CATALOG_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_catalog.csv"


def test_sample_catalog_exists_and_parses_cleanly() -> None:
    assert SAMPLE_CATALOG_PATH.exists()
    with SAMPLE_CATALOG_PATH.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 32
    tracks = [Track(**row) for row in rows]
    incomplete = [t for t in tracks if not t.is_complete]
    assert len(incomplete) == 2
    assert all(t.is_rankable for t in tracks)
