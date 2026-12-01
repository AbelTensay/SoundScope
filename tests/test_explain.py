"""Unit tests for recommendation explanation generation."""

from soundscope.explain import build_explanation
from soundscope.models import Track
from soundscope.similarity import FeatureScaler, score_pair


def test_explanation_cites_matching_features_and_shared_genres() -> None:
    seed = Track(
        track_id="s",
        title="Neon Horizon",
        artist="Kairo",
        genres=["synthwave", "electronic"],
        tempo=120,
        energy=0.84,
        valence=0.62,
        acousticness=0.05,
        duration_sec=214,
    )
    cand = Track(
        track_id="c",
        title="Midnight Expressway",
        artist="Kairo",
        genres=["synthwave", "retrowave"],
        tempo=118,
        energy=0.81,
        valence=0.58,
        acousticness=0.07,
        duration_sec=228,
    )
    scaler = FeatureScaler.fit([seed, cand])
    breakdown = score_pair(seed, cand, scaler)
    assert breakdown is not None

    explanation = build_explanation(seed, cand, breakdown)
    assert "Matches " in explanation
    assert "shared genre: synthwave" in explanation
    assert "Note:" not in explanation


def test_explanation_notes_missing_features_honestly() -> None:
    seed = Track(
        track_id="s",
        title="Pine Waltz",
        artist="Rowan",
        genres=["folk"],
        tempo=78,
        energy=0.24,
        valence=0.48,
        acousticness=0.91,
        duration_sec=205,
    )
    cand = Track(
        track_id="c",
        title="Wooden Bridge",
        artist="Alder",
        genres=["folk"],
        tempo=80,
        energy=None,
        valence=0.50,
        acousticness=0.89,
        duration_sec=198,
    )
    scaler = FeatureScaler.fit([seed, cand])
    breakdown = score_pair(seed, cand, scaler)
    assert breakdown is not None

    explanation = build_explanation(seed, cand, breakdown)
    assert "unavailable for candidate: energy" in explanation
