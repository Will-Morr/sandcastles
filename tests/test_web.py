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
    assert d["review"].startswith("data:image/png;base64,")


def test_rejects_non_image():
    r = client.post("/api/score", files={"photo": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_no_castle():
    import cv2
    import numpy as np

    _, buf = cv2.imencode(".jpg", np.full((600, 800, 3), 90, np.uint8))
    r = client.post("/api/score", files={"photo": ("blank.jpg", buf.tobytes(), "image/jpeg")})
    assert r.status_code == 422
