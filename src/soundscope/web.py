"""Lightweight local HTTP server and JSON API for the SoundScope frontend."""

from __future__ import annotations

import json
import tempfile
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from soundscope.catalog import Catalog
from soundscope.evaluate import evaluate_catalog, load_ground_truth
from soundscope.feedback import FeedbackStore
from soundscope.ingest import load_catalog
from soundscope.models import ValidationReport
from soundscope.similarity import recommend_similar

STATIC_DIR = Path(__file__).resolve().parent / "static"

CSV_TEMPLATE = """title,artist,genres,tempo,energy,valence,acousticness,duration_sec
Midnight Drive,Example Artist,synthwave; electronic,120,0.82,0.60,0.08,210
Quiet Morning,Another Artist,acoustic; folk,78,0.25,0.48,0.90,195
Optional Fields Example,Indie Demo,indie pop,105,0.65,,,180
"""


class AppState:
    """Mutable in-memory server state for catalog, feedback, and evaluation."""

    def __init__(
        self,
        catalog_path: Path,
        feedback_path: Path,
        ground_truth_path: Path | None = None,
    ) -> None:
        self.default_catalog_path = catalog_path
        self.catalog_path = catalog_path
        self.feedback_store = FeedbackStore(feedback_path)
        self.ground_truth_path = ground_truth_path
        self.load_from_path(catalog_path)

    def load_from_path(self, path: Path, display_name: str | None = None) -> None:
        """Load or reload the active catalog from a CSV/JSON path."""
        tracks, report = load_catalog(path)
        self.catalog_path = Path(display_name) if display_name else path
        self.catalog = Catalog(tracks)
        self.report = report


def _parse_float_param(params: dict[str, list[str]], key: str) -> float | None:
    raw = params.get(key, [""])[0].strip()
    return float(raw) if raw else None


class SoundScopeHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving static UI and SoundScope JSON endpoints."""

    def __init__(self, *args: Any, state: AppState, **kwargs: Any) -> None:
        self.state = state
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        # Keep CLI output clean during tests and local runs
        return

    def _send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, path: Path) -> None:
        if not path.exists():
            self._send_json({"error": "Frontend asset not found"}, HTTPStatus.NOT_FOUND)
            return
        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("Request body must be a JSON object")
        return data

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        params = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            self._send_html(STATIC_DIR / "index.html")
            return

        if path == "/api/template.csv":
            body = CSV_TEMPLATE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header(
                "Content-Disposition",
                'attachment; filename="soundscope_template.csv"',
            )
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/catalog":
            genres = sorted({g for t in self.state.catalog.tracks for g in t.genres})
            self._send_json(
                {
                    "catalog_path": str(self.state.catalog_path),
                    "report": self.state.report.model_dump(),
                    "genres": genres,
                    "feedback": self.state.feedback_store.all(),
                }
            )
            return

        if path == "/api/tracks":
            try:
                matches = self.state.catalog.search(
                    query=params.get("query", [None])[0],
                    genre=params.get("genre", [None])[0],
                    min_tempo=_parse_float_param(params, "min_tempo"),
                    max_tempo=_parse_float_param(params, "max_tempo"),
                    min_energy=_parse_float_param(params, "min_energy"),
                    max_energy=_parse_float_param(params, "max_energy"),
                    rankable_only=params.get("rankable_only", ["false"])[0].lower() == "true",
                )
            except ValueError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            fb = self.state.feedback_store.all()
            self._send_json(
                {
                    "tracks": [
                        {
                            **t.model_dump(),
                            "is_complete": t.is_complete,
                            "is_rankable": t.is_rankable,
                            "feedback": fb.get(t.track_id or ""),
                        }
                        for t in matches
                    ]
                }
            )
            return

        if path == "/api/recommend":
            seed_id = params.get("seed_id", [""])[0].strip()
            if not seed_id:
                self._send_json({"error": "seed_id is required"}, HTTPStatus.BAD_REQUEST)
                return
            top_k = int(params.get("top", ["5"])[0])
            include_disliked = params.get("include_disliked", ["false"])[0].lower() == "true"
            excluded = self.state.feedback_store.excluded_ids(
                include_disliked=not include_disliked
            )
            try:
                recs = recommend_similar(
                    seed_id,
                    self.state.catalog,
                    top_k=top_k,
                    excluded_ids=excluded,
                )
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
                return
            except ValueError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            seed = self.state.catalog.get(seed_id)
            fb = self.state.feedback_store.all()
            self._send_json(
                {
                    "seed": seed.model_dump() if seed else None,
                    "recommendations": [
                        {
                            **rec.model_dump(),
                            "feedback": fb.get(rec.track.track_id or ""),
                        }
                        for rec in recs
                    ],
                }
            )
            return

        if path == "/api/eval":
            if not self.state.ground_truth_path or not self.state.ground_truth_path.exists():
                self._send_json(
                    {"error": "No ground-truth file configured"},
                    HTTPStatus.NOT_FOUND,
                )
                return
            k = int(params.get("k", ["5"])[0])
            gt = load_ground_truth(self.state.ground_truth_path)
            report = evaluate_catalog(self.state.catalog, gt, k=k)
            self._send_json(report.model_dump())
            return

        self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/feedback":
            try:
                body = self._read_json_body()
                track_id = str(body.get("track_id", "")).strip()
                status = body.get("status")
                if not track_id:
                    raise ValueError("track_id is required")
                if status is None:
                    self.state.feedback_store.clear(track_id)
                else:
                    self.state.feedback_store.record(track_id, status)
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            self._send_json(
                {
                    "ok": True,
                    "track_id": track_id,
                    "status": self.state.feedback_store.get(track_id),
                    "feedback": self.state.feedback_store.all(),
                }
            )
            return

        if parsed.path == "/api/upload":
            try:
                body = self._read_json_body()
                filename = str(body.get("filename", "catalog.csv")).strip() or "catalog.csv"
                content = body.get("content")
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("Uploaded file content is empty")
                suffix = Path(filename).suffix.lower() or ".csv"
                if suffix not in (".csv", ".json"):
                    raise ValueError("Please upload a .csv or .json file")

                with tempfile.NamedTemporaryFile(
                    mode="w",
                    suffix=suffix,
                    encoding="utf-8",
                    delete=False,
                ) as tmp:
                    tmp.write(content)
                    tmp_path = Path(tmp.name)
                try:
                    self.state.load_from_path(tmp_path, display_name=filename)
                finally:
                    tmp_path.unlink(missing_ok=True)
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            self._send_json(
                {
                    "ok": True,
                    "catalog_path": str(self.state.catalog_path),
                    "report": self.state.report.model_dump(),
                }
            )
            return

        if parsed.path == "/api/reset":
            self.state.load_from_path(self.state.default_catalog_path)
            self._send_json(
                {
                    "ok": True,
                    "catalog_path": str(self.state.catalog_path),
                    "report": self.state.report.model_dump(),
                }
            )
            return

        self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)


def create_server(
    catalog_path: Path | str,
    feedback_path: Path | str,
    ground_truth_path: Path | str | None = None,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer for SoundScope."""
    state = AppState(
        catalog_path=Path(catalog_path),
        feedback_path=Path(feedback_path),
        ground_truth_path=Path(ground_truth_path) if ground_truth_path else None,
    )
    handler = partial(SoundScopeHandler, state=state)
    return ThreadingHTTPServer((host, port), handler)


def run_server(
    catalog_path: Path | str,
    feedback_path: Path | str,
    ground_truth_path: Path | str | None = None,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    """Start the local SoundScope web server and block until interrupted."""
    server = create_server(
        catalog_path=catalog_path,
        feedback_path=feedback_path,
        ground_truth_path=ground_truth_path,
        host=host,
        port=port,
    )
    print(f"SoundScope UI running at http://{host}:{server.server_address[1]}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down SoundScope server.")
    finally:
        server.server_close()
