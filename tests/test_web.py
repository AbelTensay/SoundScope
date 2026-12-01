"""Integration tests for the SoundScope local HTTP server and JSON API."""

import json
import threading
import urllib.request
from pathlib import Path

from soundscope.web import create_server

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _request_json(url: str, method: str = "GET", payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_web_api_end_to_end(tmp_path: Path) -> None:
    server = create_server(
        catalog_path=DATA_DIR / "sample_catalog.csv",
        feedback_path=tmp_path / "feedback.json",
        ground_truth_path=DATA_DIR / "eval_ground_truth.json",
        host="127.0.0.1",
        port=0,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base = f"http://127.0.0.1:{port}"

        # 1. HTML index serves cleanly
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert "SoundScope" in html

        # 2. Catalog summary
        cat = _request_json(f"{base}/api/catalog")
        assert cat["report"]["accepted"] == 32
        assert "synthwave" in cat["genres"]

        # 3. Search tracks
        tracks = _request_json(f"{base}/api/tracks?genre=synthwave")
        assert len(tracks["tracks"]) >= 5

        # 4. Recommend for ss_001
        recs = _request_json(f"{base}/api/recommend?seed_id=ss_001&top=5")
        assert len(recs["recommendations"]) == 5
        first_rec_id = recs["recommendations"][0]["track"]["track_id"]

        # 5. Record hide feedback -> excluded from subsequent recommend call
        fb = _request_json(
            f"{base}/api/feedback",
            method="POST",
            payload={"track_id": first_rec_id, "status": "hide"},
        )
        assert fb["status"] == "hide"

        recs_after = _request_json(f"{base}/api/recommend?seed_id=ss_001&top=5")
        after_ids = {r["track"]["track_id"] for r in recs_after["recommendations"]}
        assert first_rec_id not in after_ids

        # 6. Evaluation endpoint
        ev = _request_json(f"{base}/api/eval?k=5")
        assert ev["seed_count"] == 5
        assert ev["mean_precision_at_k"] == 1.0

        # 7. Downloadable CSV template
        with urllib.request.urlopen(f"{base}/api/template.csv", timeout=5) as resp:
            csv_text = resp.read().decode("utf-8")
            assert "title,artist,genres,tempo,energy,valence,acousticness,duration_sec" in csv_text
            assert "Midnight Drive" in csv_text

        # 8. Upload custom CSV (1 valid, 1 incomplete, 1 rejected)
        custom_csv = "\n".join(
            [
                "title,artist,genres,tempo,energy,valence,acousticness,duration_sec",
                "My Song A,My Artist,indie,100,0.6,0.5,0.4,200",
                "My Song B,My Artist,indie,102,0.62,,,205",
                "Broken Row,My Artist,indie,100,2.5,0.5,0.4,200",
            ]
        )
        up = _request_json(
            f"{base}/api/upload",
            method="POST",
            payload={"filename": "my_music.csv", "content": custom_csv},
        )
        assert up["report"]["accepted"] == 2
        assert up["report"]["incomplete"] == 1
        assert len(up["report"]["rejected"]) == 1

        uploaded_tracks = _request_json(f"{base}/api/tracks")
        assert len(uploaded_tracks["tracks"]) == 2

        # 9. Reset back to default sample catalog
        reset = _request_json(f"{base}/api/reset", method="POST", payload={})
        assert reset["report"]["accepted"] == 32
    finally:
        server.shutdown()
        server.server_close()
