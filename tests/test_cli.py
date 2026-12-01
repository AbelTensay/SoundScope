"""Integration tests for SoundScope CLI commands."""

from pathlib import Path

from soundscope.cli import main

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CATALOG_CSV = str(DATA_DIR / "sample_catalog.csv")
GROUND_TRUTH_JSON = str(DATA_DIR / "eval_ground_truth.json")


def test_cli_import_and_search(capsys) -> None:
    assert main(["import", CATALOG_CSV]) == 0
    out = capsys.readouterr().out
    assert "32 accepted, 2 incomplete, 0 duplicates skipped, 0 rejected" in out

    assert main(["search", CATALOG_CSV, "--genre", "synthwave"]) == 0
    out = capsys.readouterr().out
    assert "ss_001 | Neon Horizon" in out


def test_cli_feedback_and_recommend(tmp_path: Path, capsys) -> None:
    fb_file = str(tmp_path / "feedback.json")

    assert main(["feedback", "ss_002", "hide", "--feedback-file", fb_file]) == 0
    capsys.readouterr()

    assert main(["recommend", CATALOG_CSV, "ss_001", "--top", "5", "--feedback-file", fb_file]) == 0
    out = capsys.readouterr().out
    assert "Recommendations for ss_001" in out
    assert "Why:" in out
    assert "ss_002" not in out


def test_cli_recommend_unknown_seed_returns_nonzero(tmp_path: Path, capsys) -> None:
    fb_file = str(tmp_path / "feedback.json")
    assert main(["recommend", CATALOG_CSV, "missing_id", "--feedback-file", fb_file]) == 1
    err = capsys.readouterr().err
    assert "not found" in err


def test_cli_eval(capsys) -> None:
    assert main(["eval", CATALOG_CSV, GROUND_TRUTH_JSON, "--k", "5"]) == 0
    out = capsys.readouterr().out
    assert "mean precision@5" in out
