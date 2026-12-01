"""Command-line interface for SoundScope MVP."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from soundscope.catalog import Catalog
from soundscope.evaluate import evaluate_catalog, load_ground_truth
from soundscope.feedback import FeedbackStore
from soundscope.ingest import load_catalog
from soundscope.similarity import recommend_similar
from soundscope.web import run_server

DEFAULT_FEEDBACK_PATH = Path("data/feedback.json")
DEFAULT_GROUND_TRUTH_PATH = Path("data/eval_ground_truth.json")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="soundscope",
        description="SoundScope: explainable metadata-driven music discovery CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # import
    p_import = subparsers.add_parser("import", help="Validate and inspect a CSV/JSON catalog.")
    p_import.add_argument("catalog", help="Path to CSV or JSON catalog file.")

    # search
    p_search = subparsers.add_parser("search", help="Search and filter tracks in a catalog.")
    p_search.add_argument("catalog", help="Path to CSV or JSON catalog file.")
    p_search.add_argument("--query", help="Substring match on title or artist.")
    p_search.add_argument("--genre", help="Exact genre/tag filter.")
    p_search.add_argument("--min-tempo", type=float, help="Minimum BPM.")
    p_search.add_argument("--max-tempo", type=float, help="Maximum BPM.")
    p_search.add_argument("--min-energy", type=float, help="Minimum energy (0-1).")
    p_search.add_argument("--max-energy", type=float, help="Maximum energy (0-1).")
    p_search.add_argument(
        "--rankable-only",
        action="store_true",
        help="Only show tracks with at least 2 numeric features.",
    )

    # recommend
    p_rec = subparsers.add_parser("recommend", help="Recommend similar tracks for a seed.")
    p_rec.add_argument("catalog", help="Path to CSV or JSON catalog file.")
    p_rec.add_argument("seed_id", help="Seed track_id.")
    p_rec.add_argument("--top", type=int, default=5, help="Number of recommendations (default: 5).")
    p_rec.add_argument(
        "--feedback-file",
        default=str(DEFAULT_FEEDBACK_PATH),
        help="Path to feedback JSON file.",
    )
    p_rec.add_argument(
        "--include-disliked",
        action="store_true",
        help="Include disliked tracks (hidden tracks remain excluded).",
    )

    # feedback
    p_fb = subparsers.add_parser("feedback", help="Record like, dislike, or hide for a track.")
    p_fb.add_argument("track_id", help="Target track_id.")
    p_fb.add_argument("status", choices=["like", "dislike", "hide"], help="Feedback status.")
    p_fb.add_argument(
        "--feedback-file",
        default=str(DEFAULT_FEEDBACK_PATH),
        help="Path to feedback JSON file.",
    )

    # eval
    p_eval = subparsers.add_parser("eval", help="Evaluate baseline precision@k on labelled seeds.")
    p_eval.add_argument("catalog", help="Path to CSV or JSON catalog file.")
    p_eval.add_argument("ground_truth", help="Path to ground-truth JSON file.")
    p_eval.add_argument("--k", type=int, default=5, help="Cutoff k for precision@k (default: 5).")

    # serve
    p_serve = subparsers.add_parser("serve", help="Launch the local SoundScope web UI.")
    p_serve.add_argument(
        "catalog",
        nargs="?",
        default="data/sample_catalog.csv",
        help="Path to CSV or JSON catalog file (default: data/sample_catalog.csv).",
    )
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    p_serve.add_argument(
        "--feedback-file",
        default=str(DEFAULT_FEEDBACK_PATH),
        help="Path to feedback JSON file.",
    )
    p_serve.add_argument(
        "--ground-truth",
        default=str(DEFAULT_GROUND_TRUTH_PATH),
        help="Optional ground-truth JSON for the Evaluation tab.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "import":
        _, report = load_catalog(args.catalog)
        print(
            f"Import summary: {report.accepted} accepted, "
            f"{report.incomplete} incomplete, "
            f"{report.duplicates_skipped} duplicates skipped, "
            f"{len(report.rejected)} rejected (out of {report.total_rows} rows)."
        )
        for err in report.rejected:
            title_hint = f" ({err.raw_title})" if err.raw_title else ""
            print(f"  Row {err.row_number}{title_hint}: {err.reason}")
        return 0

    if args.command == "search":
        tracks, _ = load_catalog(args.catalog)
        matches = Catalog(tracks).search(
            query=args.query,
            genre=args.genre,
            min_tempo=args.min_tempo,
            max_tempo=args.max_tempo,
            min_energy=args.min_energy,
            max_energy=args.max_energy,
            rankable_only=args.rankable_only,
        )
        print(f"Found {len(matches)} track(s):")
        for track in matches:
            genres = ", ".join(track.genres) if track.genres else "-"
            print(f"  {track.track_id} | {track.title} — {track.artist} [{genres}]")
        return 0

    if args.command == "recommend":
        tracks, _ = load_catalog(args.catalog)
        catalog = Catalog(tracks)
        store = FeedbackStore(args.feedback_file)
        excluded = store.excluded_ids(include_disliked=not args.include_disliked)
        try:
            recs = recommend_similar(
                args.seed_id,
                catalog,
                top_k=args.top,
                excluded_ids=excluded,
            )
        except (KeyError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        seed = catalog.get(args.seed_id)
        if seed is not None:
            print(f"Recommendations for {seed.track_id}: {seed.title} — {seed.artist}")
        for idx, rec in enumerate(recs, start=1):
            print(
                f"  {idx}. [{rec.score:.3f}] {rec.track.track_id} | "
                f"{rec.track.title} — {rec.track.artist}"
            )
            print(f"     Why: {rec.explanation}")
        return 0

    if args.command == "feedback":
        store = FeedbackStore(args.feedback_file)
        store.record(args.track_id, args.status)
        print(f"Recorded '{args.status}' for {args.track_id} in {store.path}.")
        return 0

    if args.command == "eval":
        tracks, _ = load_catalog(args.catalog)
        gt = load_ground_truth(args.ground_truth)
        report = evaluate_catalog(Catalog(tracks), gt, k=args.k)
        print(
            f"Evaluation (k={report.k}, seeds={report.seed_count}): "
            f"mean precision@{report.k} = {report.mean_precision_at_k:.4f}"
        )
        for item in report.per_seed:
            print(
                f"  {item.seed_id}: precision@{item.k}={item.precision_at_k:.4f} "
                f"({item.hits}/{item.k}) -> {item.recommended_ids}"
            )
        return 0

    if args.command == "serve":
        run_server(
            catalog_path=args.catalog,
            feedback_path=args.feedback_file,
            ground_truth_path=args.ground_truth,
            host=args.host,
            port=args.port,
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
