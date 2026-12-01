"""Unit tests for CSV and JSON catalog ingestion and validation reporting."""

import json
from pathlib import Path

import pytest

from soundscope.ingest import load_catalog

SAMPLE_CATALOG_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_catalog.csv"


def test_load_sample_catalog_csv() -> None:
    tracks, report = load_catalog(SAMPLE_CATALOG_PATH)

    assert report.total_rows == 32
    assert report.accepted == 32
    assert report.incomplete == 2
    assert report.duplicates_skipped == 0
    assert report.rejected == []
    assert len(tracks) == 32


def test_load_json_catalog_with_duration_ms_and_genre_alias(tmp_path: Path) -> None:
    json_path = tmp_path / "tracks.json"
    payload = [
        {
            "title": "Sunbeam",
            "artist": "Lumen",
            "genre": "Indie Pop, Dream Pop",
            "tempo": 110,
            "energy": 0.65,
            "valence": 0.72,
            "acousticness": 0.25,
            "duration_ms": 195000,
        }
    ]
    json_path.write_text(json.dumps(payload), encoding="utf-8")

    tracks, report = load_catalog(json_path)

    assert report.total_rows == 1
    assert report.accepted == 1
    assert report.incomplete == 0
    assert tracks[0].genres == ["indie pop", "dream pop"]
    assert tracks[0].duration_sec == 195.0


def test_load_csv_rejects_invalid_rows_and_skips_duplicates(tmp_path: Path) -> None:
    csv_path = tmp_path / "mixed.csv"
    csv_path.write_text(
        "\n".join(
            [
                "title,artist,genres,tempo,energy,valence,acousticness,duration_sec",
                "Neon Horizon,Kairo Pulse,synthwave,120,0.84,0.62,0.05,214",
                "  neon   horizon ,kairo pulse,synthwave,120,0.84,0.62,0.05,214",
                "Bad Energy,Some Artist,pop,120,1.5,0.5,0.1,180",
                "Missing Artist,,rock,130,0.7,0.4,0.1,200",
                "Bad Duration,Another Artist,folk,90,0.3,0.5,0.8,",
            ]
        ),
        encoding="utf-8",
    )

    tracks, report = load_catalog(csv_path)

    assert report.total_rows == 5
    assert report.accepted == 2
    assert report.incomplete == 1  # Row 5 is missing duration_sec
    assert report.duplicates_skipped == 1  # Row 2 duplicates Row 1
    assert len(report.rejected) == 2
    assert report.rejected[0].row_number == 3
    assert "energy" in report.rejected[0].reason
    assert report.rejected[1].row_number == 4
    assert "artist" in report.rejected[1].reason
    assert [t.title for t in tracks] == ["Neon Horizon", "Bad Duration"]


def test_load_catalog_rejects_bad_duration_ms(tmp_path: Path) -> None:
    json_path = tmp_path / "bad_ms.json"
    json_path.write_text(
        json.dumps([{"title": "Track", "artist": "Artist", "duration_ms": "not-a-num"}]),
        encoding="utf-8",
    )

    tracks, report = load_catalog(json_path)

    assert tracks == []
    assert report.accepted == 0
    assert len(report.rejected) == 1
    assert "duration_ms" in report.rejected[0].reason


def test_load_catalog_error_cases(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_catalog(tmp_path / "does_not_exist.csv")

    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported catalog format"):
        load_catalog(txt_path)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text('{"not": "a list"}', encoding="utf-8")
    with pytest.raises(ValueError, match="list of track objects"):
        load_catalog(bad_json)
