# SoundScope

An explainable, metadata-driven music discovery and recommendation engine built in Python.

## MVP Scope

- **Catalog ingestion & validation:** Load lawful CSV/JSON track catalogs, normalize text/tags and units (`duration_ms` → `duration_sec`), deduplicate records, and report `accepted`, `incomplete`, and `rejected` rows with actionable error messages.
- **Honest missing-value handling:** Missing numeric features remain `None` (never zero-imputed). Similarity is computed only across shared non-null features, and tracks need at least 2 shared numeric features to be ranked.
- **Search & filter:** Query by title/artist, genre tag, rankability, and numeric bounds.
- **Explainable baseline similarity:** Min-max scaling on `tempo` and `duration_sec`, masked weighted closeness across shared numeric features, and Jaccard genre overlap, paired with plain-English explanations.
- **Feedback persistence:** Record `like`, `dislike`, or `hide` per track in a local JSON store (`data/feedback.json` by default).
- **Offline evaluation:** `precision@k` against a labelled seed-to-relevant ground-truth file (`data/eval_ground_truth.json`).

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install pydantic numpy pytest
```

Run tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## CLI Quickstart

Set `PYTHONPATH=src` (or install editable with `pip install -e .` if `setuptools` is available):

```powershell
$env:PYTHONPATH="src"

# 1. Import & validate catalog
python -m soundscope.cli import data/sample_catalog.csv

# 2. Search for a seed track
python -m soundscope.cli search data/sample_catalog.csv --genre synthwave --min-tempo 115

# 3. Get top-5 explainable recommendations
python -m soundscope.cli recommend data/sample_catalog.csv ss_001 --top 5

# 4. Record feedback (hide/dislike excludes from future recommendations)
python -m soundscope.cli feedback ss_002 hide

# 5. Evaluate baseline precision@5
python -m soundscope.cli eval data/sample_catalog.csv data/eval_ground_truth.json --k 5

# 6. Launch the interactive web UI (http://127.0.0.1:8000)
python -m soundscope.cli serve data/sample_catalog.csv
```

## Baseline Evaluation & Limitations

On the included 32-track synthetic fixture (`data/sample_catalog.csv`) and 5-seed ground truth (`data/eval_ground_truth.json`):

- **Mean `precision@5`:** `1.0000` (5/5 hits on each of `ss_001`, `ss_008`, `ss_015`, `ss_021`, `ss_027`).

**Documented limitations:**
- `sample_catalog.csv` is a small, well-separated synthetic fixture designed to sanity-check cluster retrieval; real-world catalogs will have noisier, overlapping tags and lower `precision@k`.
- Metadata similarity (tempo, energy, valence, acousticness, duration, genres) is only a proxy for subjective musical similarity.
- In this MVP, `like`/`dislike`/`hide` feedback filters excluded tracks rather than learning personalized weights.
