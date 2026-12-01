"""Unit tests for Catalog search and filtering."""

from pathlib import Path

from soundscope.catalog import Catalog
from soundscope.ingest import load_catalog
from soundscope.models import Track

SAMPLE_CATALOG_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_catalog.csv"


def test_catalog_lookup_and_text_search() -> None:
    tracks, _ = load_catalog(SAMPLE_CATALOG_PATH)
    catalog = Catalog(tracks)

    assert len(catalog) == 32
    assert catalog.get("ss_001") is not None
    assert catalog.get("ss_001").title == "Neon Horizon"
    assert catalog.get("missing") is None

    by_title = catalog.search(query="neon")
    assert [t.track_id for t in by_title] == ["ss_001"]

    by_artist = catalog.search(query="kairo pulse")
    assert {t.track_id for t in by_artist} == {"ss_001", "ss_002"}


def test_catalog_genre_and_numeric_range_filters() -> None:
    tracks, _ = load_catalog(SAMPLE_CATALOG_PATH)
    catalog = Catalog(tracks)

    synth = catalog.search(genre="SYNTHWAVE", min_tempo=120, max_energy=0.88)
    assert synth
    assert all("synthwave" in t.genres for t in synth)
    assert all(t.tempo is not None and t.tempo >= 120 for t in synth)
    assert all(t.energy is not None and t.energy <= 0.88 for t in synth)


def test_numeric_filter_excludes_tracks_with_missing_feature() -> None:
    tracks = [
        Track(track_id="a", title="Complete", artist="A", energy=0.5, tempo=100),
        Track(track_id="b", title="Missing Energy", artist="B", tempo=100),
    ]
    catalog = Catalog(tracks)

    # Unfiltered returns both; filtering by energy excludes 'b' honestly
    assert len(catalog.search()) == 2
    assert [t.track_id for t in catalog.search(min_energy=0.0)] == ["a"]


def test_rankable_only_filter() -> None:
    tracks = [
        Track(track_id="a", title="Rankable", artist="A", energy=0.5, tempo=100),
        Track(track_id="b", title="Unrankable", artist="B", energy=0.5),
    ]
    catalog = Catalog(tracks)

    assert [t.track_id for t in catalog.search(rankable_only=True)] == ["a"]
