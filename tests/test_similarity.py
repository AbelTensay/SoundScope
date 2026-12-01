"""Unit tests for FeatureScaler and baseline similarity ranking."""

from pathlib import Path

import pytest

from soundscope.catalog import Catalog
from soundscope.ingest import load_catalog
from soundscope.models import Track
from soundscope.similarity import FeatureScaler, recommend_similar, score_pair

SAMPLE_CATALOG_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_catalog.csv"


def test_feature_scaler_handles_constant_and_bounded_features() -> None:
    tracks = [
        Track(track_id="a", title="A", artist="X", tempo=100, energy=0.2, duration_sec=200),
        Track(track_id="b", title="B", artist="Y", tempo=200, energy=0.8, duration_sec=200),
    ]
    scaler = FeatureScaler.fit(tracks)

    assert scaler.scale_value("tempo", 100) == 0.0
    assert scaler.scale_value("tempo", 150) == 0.5
    assert scaler.scale_value("tempo", 200) == 1.0
    # Constant duration_sec -> 0.5 midpoint
    assert scaler.scale_value("duration_sec", 200) == 0.5
    # Already bounded feature passes through directly
    assert scaler.scale_value("energy", 0.2) == 0.2


def test_recommend_similar_returns_same_cluster_tracks_first() -> None:
    tracks, _ = load_catalog(SAMPLE_CATALOG_PATH)
    catalog = Catalog(tracks)

    recs = recommend_similar("ss_001", catalog, top_k=5)

    assert len(recs) == 5
    assert all(r.track.track_id != "ss_001" for r in recs)
    # ss_001 is synthwave/electronic; top recommendations should be from the synthwave cluster
    top_ids = {r.track.track_id for r in recs}
    assert top_ids.issubset({"ss_002", "ss_003", "ss_004", "ss_005", "ss_006", "ss_007"})
    # Scores strictly non-increasing
    scores = [r.score for r in recs]
    assert scores == sorted(scores, reverse=True)


def test_recommend_similar_respects_excluded_ids() -> None:
    tracks, _ = load_catalog(SAMPLE_CATALOG_PATH)
    catalog = Catalog(tracks)

    recs = recommend_similar("ss_001", catalog, top_k=5, excluded_ids={"ss_002", "ss_003"})
    rec_ids = {r.track.track_id for r in recs}
    assert "ss_002" not in rec_ids
    assert "ss_003" not in rec_ids


def test_score_pair_requires_minimum_shared_features() -> None:
    seed = Track(track_id="s", title="Seed", artist="A", tempo=120, energy=0.8)
    sparse = Track(track_id="c", title="Sparse", artist="B", tempo=120, acousticness=0.1)
    scaler = FeatureScaler.fit([seed, sparse])

    # Only 'tempo' overlaps (< 2 shared numeric features)
    assert score_pair(seed, sparse, scaler) is None


def test_recommend_similar_error_cases() -> None:
    catalog = Catalog([Track(track_id="only_one", title="Solo", artist="A", energy=0.5)])

    with pytest.raises(KeyError):
        recommend_similar("nonexistent", catalog)

    with pytest.raises(ValueError, match="fewer than"):
        recommend_similar("only_one", catalog)
