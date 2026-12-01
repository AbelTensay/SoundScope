"""Feature scaling and transparent baseline similarity ranking."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from soundscope.catalog import Catalog
from soundscope.explain import build_explanation
from soundscope.models import (
    MIN_FEATURES_FOR_RANKING,
    NUMERIC_FEATURE_NAMES,
    Recommendation,
    SimilarityBreakdown,
    Track,
)

DEFAULT_WEIGHTS: dict[str, float] = {
    "energy": 0.25,
    "valence": 0.25,
    "tempo": 0.20,
    "acousticness": 0.20,
    "duration_sec": 0.10,
}

# Features that need min-max scaling across the catalog; others are already in [0, 1].
_UNBOUNDED_FEATURES: tuple[str, ...] = ("tempo", "duration_sec")


class FeatureScaler:
    """Min-max scaler for unbounded numeric features (tempo, duration_sec)."""

    def __init__(self, bounds: dict[str, tuple[float, float]] | None = None) -> None:
        self._bounds: dict[str, tuple[float, float]] = bounds or {}

    @classmethod
    def fit(cls, tracks: Iterable[Track]) -> FeatureScaler:
        """Compute observed min/max bounds from a collection of tracks."""
        track_list = list(tracks)
        bounds: dict[str, tuple[float, float]] = {}
        for feat in _UNBOUNDED_FEATURES:
            values = [
                getattr(t, feat) for t in track_list if getattr(t, feat) is not None
            ]
            if values:
                bounds[feat] = (min(values), max(values))
        return cls(bounds=bounds)

    def scale_value(self, feature: str, value: float) -> float:
        """Scale a single non-null feature value into [0, 1]."""
        if feature not in _UNBOUNDED_FEATURES:
            return value
        if feature not in self._bounds:
            return 0.5
        low, high = self._bounds[feature]
        if high <= low:
            return 0.5
        clamped = max(low, min(high, value))
        return (clamped - low) / (high - low)


def _jaccard_similarity(tags_a: list[str], tags_b: list[str]) -> tuple[float | None, list[str]]:
    """Return (jaccard_score, sorted_shared_tags), or (None, []) if both empty."""
    set_a = set(tags_a)
    set_b = set(tags_b)
    if not set_a and not set_b:
        return None, []
    union = set_a | set_b
    shared = sorted(set_a & set_b)
    return len(shared) / len(union), shared


def score_pair(
    seed: Track,
    candidate: Track,
    scaler: FeatureScaler,
    weights: Mapping[str, float] = DEFAULT_WEIGHTS,
    genre_weight: float = 0.15,
) -> SimilarityBreakdown | None:
    """Compute masked weighted similarity between seed and candidate.

    Returns ``None`` if fewer than ``MIN_FEATURES_FOR_RANKING`` numeric features
    are present on both tracks.
    """
    shared_features: list[str] = []
    missing_on_seed: list[str] = []
    missing_on_candidate: list[str] = []

    for feat in NUMERIC_FEATURE_NAMES:
        val_seed = getattr(seed, feat)
        val_cand = getattr(candidate, feat)
        if val_seed is None:
            missing_on_seed.append(feat)
        if val_cand is None:
            missing_on_candidate.append(feat)
        if val_seed is not None and val_cand is not None:
            shared_features.append(feat)

    if len(shared_features) < MIN_FEATURES_FOR_RANKING:
        return None

    feature_closeness: dict[str, float] = {}
    weighted_sum = 0.0
    total_weight = 0.0

    for feat in shared_features:
        w = weights.get(feat, 0.0)
        scaled_seed = scaler.scale_value(feat, getattr(seed, feat))
        scaled_cand = scaler.scale_value(feat, getattr(candidate, feat))
        closeness = max(0.0, 1.0 - abs(scaled_seed - scaled_cand))
        feature_closeness[feat] = round(closeness, 4)
        weighted_sum += w * closeness
        total_weight += w

    numeric_score = (
        weighted_sum / total_weight
        if total_weight > 0
        else sum(feature_closeness.values()) / len(shared_features)
    )

    genre_score, shared_genres = _jaccard_similarity(seed.genres, candidate.genres)
    if genre_score is None:
        total_score = numeric_score
    else:
        total_score = (1.0 - genre_weight) * numeric_score + genre_weight * genre_score

    return SimilarityBreakdown(
        total_score=round(total_score, 4),
        numeric_score=round(numeric_score, 4),
        genre_score=round(genre_score, 4) if genre_score is not None else None,
        shared_features=shared_features,
        missing_on_seed=missing_on_seed,
        missing_on_candidate=missing_on_candidate,
        feature_closeness=feature_closeness,
        shared_genres=shared_genres,
    )


def recommend_similar(
    seed_id: str,
    catalog: Catalog,
    top_k: int = 5,
    excluded_ids: set[str] | None = None,
    weights: Mapping[str, float] | None = None,
) -> list[Recommendation]:
    """Return top-k similar tracks for a seed track with explanations."""
    seed = catalog.get(seed_id)
    if seed is None:
        raise KeyError(f"Seed track {seed_id!r} not found in catalog")
    if not seed.is_rankable:
        raise ValueError(
            f"Seed track {seed_id!r} has fewer than {MIN_FEATURES_FOR_RANKING} numeric features"
        )
    if top_k <= 0:
        return []

    scaler = FeatureScaler.fit(catalog.tracks)
    active_weights = weights if weights is not None else DEFAULT_WEIGHTS
    skip_ids = set(excluded_ids or ())
    skip_ids.add(seed_id)

    scored: list[Recommendation] = []
    for candidate in catalog.tracks:
        if candidate.track_id is None or candidate.track_id in skip_ids:
            continue
        breakdown = score_pair(seed, candidate, scaler, weights=active_weights)
        if breakdown is None:
            continue
        explanation = build_explanation(seed, candidate, breakdown)
        scored.append(
            Recommendation(
                track=candidate,
                score=breakdown.total_score,
                breakdown=breakdown,
                explanation=explanation,
            )
        )

    scored.sort(key=lambda rec: (-rec.score, rec.track.track_id or ""))
    return scored[:top_k]
