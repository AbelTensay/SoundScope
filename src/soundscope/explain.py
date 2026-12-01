"""Human-readable recommendation explanations grounded in matching features."""

from __future__ import annotations

from soundscope.models import SimilarityBreakdown, Track


def _format_feature_pair(feature: str, seed: Track, candidate: Track) -> str:
    """Format a single shared feature comparison with appropriate units."""
    val_seed = getattr(seed, feature)
    val_cand = getattr(candidate, feature)
    if feature == "tempo":
        return f"tempo ({val_cand:.0f} vs {val_seed:.0f} BPM)"
    if feature == "duration_sec":
        return f"duration ({val_cand:.0f}s vs {val_seed:.0f}s)"
    return f"{feature} ({val_cand:.2f} vs {val_seed:.2f})"


def build_explanation(
    seed: Track,
    candidate: Track,
    breakdown: SimilarityBreakdown,
    max_features: int = 3,
) -> str:
    """Generate a concise, honest explanation of why candidate matches seed."""
    ranked_features = sorted(
        breakdown.shared_features,
        key=lambda name: breakdown.feature_closeness[name],
        reverse=True,
    )
    top_features = ranked_features[:max_features]
    feature_phrases = [
        _format_feature_pair(name, seed, candidate) for name in top_features
    ]

    parts: list[str] = []
    if feature_phrases:
        parts.append("Matches " + ", ".join(feature_phrases))

    if breakdown.shared_genres:
        label = "genre" if len(breakdown.shared_genres) == 1 else "genres"
        parts.append(f"shared {label}: {', '.join(breakdown.shared_genres)}")

    sentence = "; ".join(parts) + "." if parts else "Ranked on available metadata."

    notes: list[str] = []
    if breakdown.missing_on_candidate:
        notes.append(
            f"unavailable for candidate: {', '.join(breakdown.missing_on_candidate)}"
        )
    if breakdown.missing_on_seed:
        notes.append(f"unavailable for seed: {', '.join(breakdown.missing_on_seed)}")

    if notes:
        sentence += f" (Note: {'; '.join(notes)}.)"
    return sentence
