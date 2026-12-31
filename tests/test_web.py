from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from sandcastles.web import app

FIX = Path(__file__).parent / "fixtures"
client = TestClient(app)


def test_index():
    r = client.get("/")
    assert r.status_code == 200 and "Sandcastles scorer" in r.text


@pytest.mark.parametrize("name,total", [("castle_01", 56), ("castle_02", 45)])
def test_score_photo(name, total):
    with open(FIX / f"{name}.jpg", "rb") as f:
        r = client.post("/api/score", files={"photo": (f"{name}.jpg", f, "image/jpeg")})
    assert r.status_code == 200
    d = r.json()
    assert d["total"] == total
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


def test_feedback_saves_photo_and_reading(tmp_path, monkeypatch):
    import json

    from sandcastles import web

    monkeypatch.setattr(web, "DATA_DIR", tmp_path)
    with open(FIX / "castle_01.jpg", "rb") as f:
        r = client.post("/api/feedback", files={"photo": ("c.jpg", f, "image/jpeg")},
                        data={"verdict": "bad", "reading": json.dumps({"total": 56}),
                              "correct_total": "57", "note": "bottom row"})
    assert r.status_code == 200
    (d,) = (tmp_path / "feedback").iterdir()
    assert d.name.endswith("-bad") and (d / "photo.jpg").stat().st_size > 0
    meta = json.loads((d / "meta.json").read_text())
    assert meta["correct_total"] == 57 and meta["reading"] == {"total": 56} and meta["note"] == "bottom row"


def test_feedback_rejects_bad_verdict(tmp_path, monkeypatch):
    from sandcastles import web

    monkeypatch.setattr(web, "DATA_DIR", tmp_path)
    with open(FIX / "castle_01.jpg", "rb") as f:
        r = client.post("/api/feedback", files={"photo": ("c.jpg", f, "image/jpeg")}, data={"verdict": "meh"})
    assert r.status_code == 400
