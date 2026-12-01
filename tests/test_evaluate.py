"""Unit tests for precision@k and catalog evaluation."""

from pathlib import Path

import pytest

from soundscope.catalog import Catalog
from soundscope.evaluate import evaluate_catalog, load_ground_truth, precision_at_k
from soundscope.ingest import load_catalog

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_precision_at_k_calculation() -> None:
    assert precision_at_k(["a", "b", "c", "d", "e"], {"a", "c", "x"}, k=5) == 0.4
    assert precision_at_k([], {"a"}, k=5) == 0.0
    with pytest.raises(ValueError):
        precision_at_k(["a"], {"a"}, k=0)


def test_evaluate_sample_catalog_with_ground_truth() -> None:
    tracks, _ = load_catalog(DATA_DIR / "sample_catalog.csv")
    gt = load_ground_truth(DATA_DIR / "eval_ground_truth.json")
    report = evaluate_catalog(Catalog(tracks), gt, k=5)

    assert report.k == 5
    assert report.seed_count == 5
    assert 0.8 <= report.mean_precision_at_k <= 1.0
