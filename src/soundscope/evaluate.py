"""Offline evaluation metrics (precision@k) for SoundScope recommendations."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel

from soundscope.catalog import Catalog
from soundscope.similarity import recommend_similar


class SeedEvaluation(BaseModel):
    """Evaluation result for a single seed track."""

    seed_id: str
    precision_at_k: float
    hits: int
    k: int
    recommended_ids: list[str]


class EvaluationReport(BaseModel):
    """Aggregate precision@k evaluation across a labelled ground-truth set."""

    k: int
    seed_count: int
    mean_precision_at_k: float
    per_seed: list[SeedEvaluation]


def precision_at_k(
    recommended_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Compute precision@k: fraction of top-k recommendations that are relevant."""
    if k <= 0:
        raise ValueError("k must be a positive integer")
    top_k = recommended_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for track_id in top_k if track_id in relevant_ids)
    return hits / len(top_k)


def load_ground_truth(path: Path | str) -> dict[str, list[str]]:
    """Load seed_id -> list of relevant track_ids from JSON."""
    gt_path = Path(path)
    if not gt_path.exists():
        raise FileNotFoundError(f"Ground truth file not found: {gt_path}")
    payload = json.loads(gt_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Ground truth JSON must map seed_id to a list of track_ids")
    return {str(k): [str(item) for item in v] for k, v in payload.items()}


def evaluate_catalog(
    catalog: Catalog,
    ground_truth: Mapping[str, list[str]],
    k: int = 5,
) -> EvaluationReport:
    """Evaluate baseline recommendations against a labelled seed -> relevant map."""
    if k <= 0:
        raise ValueError("k must be a positive integer")

    per_seed: list[SeedEvaluation] = []
    for seed_id, relevant_list in ground_truth.items():
        recs = recommend_similar(seed_id, catalog, top_k=k)
        rec_ids = [r.track.track_id for r in recs if r.track.track_id is not None]
        relevant_set = set(relevant_list)
        hits = sum(1 for track_id in rec_ids[:k] if track_id in relevant_set)
        score = precision_at_k(rec_ids, relevant_set, k)
        per_seed.append(
            SeedEvaluation(
                seed_id=seed_id,
                precision_at_k=round(score, 4),
                hits=hits,
                k=k,
                recommended_ids=rec_ids,
            )
        )

    mean_score = (
        sum(item.precision_at_k for item in per_seed) / len(per_seed)
        if per_seed
        else 0.0
    )
    return EvaluationReport(
        k=k,
        seed_count=len(per_seed),
        mean_precision_at_k=round(mean_score, 4),
        per_seed=per_seed,
    )
