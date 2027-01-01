from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from sandcastles.web import app

FIX = Path(__file__).parent / "fixtures"
client = TestClient(app)


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    """Every test writes uploads and votes to its own temp folder, never the repo."""
    from sandcastles import web

    monkeypatch.setattr(web, "DATA_DIR", tmp_path)


def test_index():
    r = client.get("/")
    assert r.status_code == 200 and "Sandcastles scorer" in r.text


@pytest.mark.parametrize("name,total", [("castle_01", 61), ("castle_02", 50)])
def test_score_photo(name, total):
    with open(FIX / f"{name}.jpg", "rb") as f:
        r = client.post("/api/score", files={"photo": (f"{name}.jpg", f, "image/jpeg")})
    assert r.status_code == 200
    d = r.json()
    assert d["total"] == total
    assert len(d["score_rows"]) == len(d["parts"])
    assert sum(row["points"] for row in d["score_rows"]) == total
    assert d["summary_height"] > 0
    assert d["review"].startswith("data:image/jpeg;base64,")


def test_rejects_non_image():
    r = client.post("/api/score", files={"photo": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_no_castle():
    import cv2
    import numpy as np

    _, buf = cv2.imencode(".jpg", np.full((600, 800, 3), 90, np.uint8))
    r = client.post("/api/score", files={"photo": ("blank.jpg", buf.tobytes(), "image/jpeg")})
    assert r.status_code == 422


def test_feedback_saves_photo_reading_and_provenance(tmp_path, monkeypatch):
    import hashlib
    import json

    from sandcastles import web

    monkeypatch.setattr(web, "DATA_DIR", tmp_path)
    raw = (FIX / "castle_01.jpg").read_bytes()
    r = client.post("/api/feedback", files={"photo": ("IMG_1.JPG", raw, "image/jpeg")},
                    data={"verdict": "bad", "reading": json.dumps({"total": 61, "build": "abc1234"}),
                          "correct_total": "57", "note": "bottom row"},
                    headers={"user-agent": "test-agent"})
    assert r.status_code == 200
    (d,) = (tmp_path / "feedback").iterdir()
    assert d.name.endswith("-bad")
    assert (d / "photo.jpg").stat().st_size > 0 and (d / "review.jpg").stat().st_size > 0
    m = json.loads((d / "meta.json").read_text())
    assert m["schema"] == web.META_SCHEMA
    assert (m["verdict"], m["correct_total"], m["note"], m["scored_total"]) == ("bad", 57, "bottom row", 61)
    assert m["build"]["commit"] and len(m["build"]["commit"]) == 40  # this checkout's commit
    assert m["runtime"]["opencv"] and m["runtime"]["python"]
    assert m["config"]["work_size"] == 2400 and len(m["config_hash"]) == 12
    assert m["photo"]["upload_sha256"] == hashlib.sha256(raw).hexdigest()
    assert m["photo"]["extension"] == ".jpg" and m["photo"]["upload_bytes"] == len(raw)
    assert m["result"]["total"] == 61 and len(m["result"]["tiles"]) == 16
    assert m["result"]["tiles"][0]["detections"] and m["result"]["window_rows"]
    visitor = m["client"].pop("visitor")
    assert m["client"] == {"user_agent": "test-agent", "upload_id": None,
                           "reading": {"total": 61, "build": "abc1234"},
                           "build": "abc1234", "matches_server": True}
    assert visitor["user_agent"] == "test-agent" and len(visitor["ip_ua_hash"]) == 16
    assert m["error"] is None and m["processing_ms"] > 0


def test_feedback_keeps_unreadable_photos(tmp_path, monkeypatch):
    import json

    import cv2
    import numpy as np

    from sandcastles import web

    monkeypatch.setattr(web, "DATA_DIR", tmp_path)
    _, buf = cv2.imencode(".jpg", np.full((600, 800, 3), 90, np.uint8))
    r = client.post("/api/feedback", files={"photo": ("b.jpg", buf.tobytes(), "image/jpeg")}, data={"verdict": "bad"})
    assert r.status_code == 200
    (d,) = (tmp_path / "feedback").iterdir()
    m = json.loads((d / "meta.json").read_text())
    assert m["result"] is None and m["error"] and not (d / "review.jpg").exists()


def test_build_file_overrides_git(tmp_path, monkeypatch):
    import json

    from sandcastles import buildinfo

    f = tmp_path / "build.json"
    f.write_text(json.dumps({"commit": "f" * 40, "dirty": True, "deployed_at": "2026-12-31T00:00:00Z"}))
    monkeypatch.setenv("SANDCASTLES_BUILD_FILE", str(f))
    buildinfo.build_info.cache_clear()
    try:
        b = buildinfo.build_info()
        assert b["source"] == "build-file" and b["commit_short"] == "fffffff-dirty"
    finally:
        buildinfo.build_info.cache_clear()


def test_score_and_health_report_build():
    with open(FIX / "castle_02.jpg", "rb") as f:
        d = client.post("/api/score", files={"photo": ("c.jpg", f, "image/jpeg")}).json()
    assert d["build"] and d["build"][:7] == client.get("/healthz").json()["commit"][:7]


def test_feedback_rejects_bad_verdict(tmp_path, monkeypatch):
    from sandcastles import web

    monkeypatch.setattr(web, "DATA_DIR", tmp_path)
    with open(FIX / "castle_01.jpg", "rb") as f:
        r = client.post("/api/feedback", files={"photo": ("c.jpg", f, "image/jpeg")}, data={"verdict": "meh"})
    assert r.status_code == 400


def test_steps_show_each_stage():
    with open(FIX / "castle_02.jpg", "rb") as f:
        r = client.post("/api/steps", files={"photo": ("castle_02.jpg", f, "image/jpeg")})
    assert r.status_code == 200
    d = r.json()
    assert d["total"] == 50
    assert [s["key"] for s in d["steps"]] == ["mask", "grid", "cells", "upright", "features", "windows", "detections", "identify"]
    assert all(s["image"].startswith("data:image/jpeg;base64,") and s["title"] and s["caption"] for s in d["steps"])


def test_debug_read_matches_plain_read():
    from sandcastles.pipeline import CastleReader

    r = CastleReader()
    a, b = (r.read(str(FIX / "castle_01.jpg"), debug=d).to_dict() for d in (True, False))
    for x in (a, b):
        assert x["info"].pop("timing_ms")["total"] > 0  # wall-clock: differs run to run
    assert a == b


def test_tiles_explain_their_identification():
    from sandcastles.pipeline import CastleReader

    d = CastleReader().read(str(FIX / "castle_06.jpg")).to_dict()
    whys = {(t["row"], t["col"]): t["why"] for t in d["tiles"]}
    assert whys[(0, 2)] == "starter"
    assert whys[(0, 1)] == "look overruled number"  # a clear "88" that is really 83
    assert sum(d["info"]["identified"].values()) == len(d["tiles"])
    assert all(t["vision"] is not None for t in d["tiles"])


def test_score_saves_upload_with_anonymous_visitor(tmp_path):
    import json

    raw = (FIX / "castle_02.jpg").read_bytes()
    r = client.post("/api/score", files={"photo": ("c.jpg", raw, "image/jpeg")},
                    data={"client_id": "abc-123", "session_id": "s1",
                          "device": json.dumps({"screen": "390x844", "tz": "America/New_York"})},
                    headers={"user-agent": "Mozilla/5.0 (iPhone)"})
    assert r.status_code == 200
    uid = r.json()["upload_id"]
    d = tmp_path / "uploads" / uid
    assert (d / "photo.jpg").stat().st_size > 0
    text = (d / "meta.json").read_text()
    m = json.loads(text)
    assert m["total"] == 50 and m["result"]["total"] == 50 and m["error"] is None
    v = m["visitor"]
    assert (v["client_id"], v["session_id"], v["device"]["tz"]) == ("abc-123", "s1", "America/New_York")
    assert "testclient" not in text  # the raw client address is never written, only hashed


def test_unreadable_upload_is_kept_too(tmp_path):
    import json

    import cv2
    import numpy as np

    _, buf = cv2.imencode(".jpg", np.full((600, 800, 3), 90, np.uint8))
    assert client.post("/api/score", files={"photo": ("b.jpg", buf.tobytes(), "image/jpeg")}).status_code == 422
    (d,) = (tmp_path / "uploads").iterdir()
    assert json.loads((d / "meta.json").read_text())["error"]


def test_stats_counts_visitors(tmp_path, capsys):
    from sandcastles.cli import main

    for cid in ("a", "a", "b"):
        with open(FIX / "castle_02.jpg", "rb") as f:
            client.post("/api/score", files={"photo": ("c.jpg", f, "image/jpeg")}, data={"client_id": cid})
    assert main(["stats", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "uploads: 3 (3 scored" in out and "distinct visitors: 2" in out
