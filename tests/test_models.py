"""Unit tests for SoundScope Track and ValidationReport models."""

import pytest
from pydantic import ValidationError

from soundscope.models import Track, ValidationReport


def test_valid_track_normalizes_text_and_genres() -> None:
    track = Track(
        title="  Midnight   Drive ",
        artist="  Neon   Echoes ",
        genres="Synthwave; Electronic, synthwave , ",
        tempo="120.5",
        energy=0.82,
        valence=0.65,
        acousticness=0.05,
        duration_sec=215.0,
    )

    assert track.title == "Midnight Drive"
    assert track.artist == "Neon Echoes"
    assert track.genres == ["synthwave", "electronic"]
    assert track.tempo == 120.5
    assert track.track_id is not None and track.track_id.startswith("trk_")
    assert track.is_complete is True
    assert track.is_rankable is True
    assert track.dedup_key == ("neon echoes", "midnight drive")


def test_deterministic_track_id_matches_across_whitespace_variants() -> None:
    t1 = Track(title="Midnight Drive", artist="Neon Echoes")
    t2 = Track(title="  midnight   drive ", artist="NEON ECHOES")
    # Case-insensitive artist/title produce identical deterministic IDs
    assert t1.track_id == t2.track_id


def test_missing_numeric_fields_stay_none_never_zero() -> None:
    track = Track(
        title="Acoustic Sketch",
        artist="River Pines",
        tempo="",
        energy="   ",
        valence=None,
        acousticness=0.9,
        duration_sec=180,
    )

    assert track.tempo is None
    assert track.energy is None
    assert track.valence is None
    assert track.acousticness == 0.9
    assert track.duration_sec == 180.0
    assert track.available_numeric_features() == ["acousticness", "duration_sec"]
    assert track.is_complete is False
    assert track.is_rankable is True


def test_track_with_fewer_than_two_features_is_not_rankable() -> None:
    track = Track(title="Minimal", artist="Solo", energy=0.4)
    assert track.available_numeric_features() == ["energy"]
    assert track.is_rankable is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"title": "   ", "artist": "Artist"},
        {"title": "Song", "artist": ""},
        {"title": "Song", "artist": "Artist", "energy": 1.2},
        {"title": "Song", "artist": "Artist", "valence": -0.1},
        {"title": "Song", "artist": "Artist", "acousticness": 1.01},
        {"title": "Song", "artist": "Artist", "tempo": 0},
        {"title": "Song", "artist": "Artist", "tempo": 350},
        {"title": "Song", "artist": "Artist", "duration_sec": 5},
        {"title": "Song", "artist": "Artist", "tempo": "fast"},
    ],
)
def test_invalid_track_raises_validation_error(kwargs: dict) -> None:
    with pytest.raises(ValidationError):
        Track(**kwargs)


def test_validation_report_defaults() -> None:
    report = ValidationReport()
    assert report.total_rows == 0
    assert report.accepted == 0
    assert report.incomplete == 0
    assert report.duplicates_skipped == 0
    assert report.rejected == []
