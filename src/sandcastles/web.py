"""Phone-friendly web app: snap a castle, get the score and the review image.

Run locally with ``uv run --extra web sandcastles-web`` (port 8000), or behind a
reverse proxy with ``sandcastles-web --host 127.0.0.1 --port 8090``.
Photos are processed in memory and not stored, unless the user votes the result
good or bad: then the photo (re-encoded, so EXIF and GPS data are dropped) and the
reading are saved under ``$SANDCASTLES_DATA_DIR/feedback`` as training data.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import secrets
import threading
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse

from .pipeline import CastleReader
from .report import review_image

MAX_UPLOAD = 25 * 1024 * 1024
MAX_FEEDBACK = 5000  # stop accepting votes past this many saved examples
DATA_DIR = Path(os.environ.get("SANDCASTLES_DATA_DIR", "feedback_data"))
_reader = CastleReader()
_lock = threading.Lock()  # one CV job at a time: keeps memory flat on a small server

app = FastAPI(title="Sandcastles scorer", docs_url=None, redoc_url=None, openapi_url=None)


def _score_bytes(data: bytes) -> dict:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)  # applies EXIF rotation
    if img is None:
        raise HTTPException(400, "That file isn't a photo I can read. Try a JPEG or PNG.")
    with _lock:
        try:
            res = _reader.read(img)
        except Exception as e:  # lattice fit fails when no castle is visible
            raise HTTPException(
                422, "I couldn't find a castle in that photo. Shoot from above, fill the frame, "
                "and keep the whole castle in view.") from e
        out = io.BytesIO()
        # JPEG with full-resolution colour: ~10 ms and ~1/3 the size of an optimised PNG,
        # text stays crisp, and every app the image gets shared to can open it.
        review_image(res).save(out, "JPEG", quality=90, subsampling=0)
    s = res.score
    return {
        "total": s.total,
        "parts": s.parts,
        "counts": s.counts,
        "pairs": len(s.star_pairs),
        "tiles": res.info.get("tiles_found"),
        "castle": res.castle.to_dict(),
        "review": "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode(),
    }


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return files("sandcastles").joinpath("static/index.html").read_text()


def _save_feedback(data: bytes, verdict: str, reading: str, correct_total: str, note: str) -> str:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "That file isn't a photo I can read.")
    try:
        reading_obj = json.loads(reading) if reading else None
    except json.JSONDecodeError:
        reading_obj = None
    total = correct_total.strip()
    out_dir = DATA_DIR / "feedback"
    out_dir.mkdir(parents=True, exist_ok=True)
    if sum(1 for _ in out_dir.iterdir()) >= MAX_FEEDBACK:
        raise HTTPException(507, "Thanks, but the training set is full for now.")
    fid = f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{secrets.token_hex(3)}-{verdict}"
    d = out_dir / fid
    d.mkdir()
    _, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])  # drops EXIF/GPS
    (d / "photo.jpg").write_bytes(jpg.tobytes())
    (d / "meta.json").write_text(json.dumps({
        "id": fid,
        "verdict": verdict,
        "received": datetime.now(UTC).isoformat(timespec="seconds"),
        "correct_total": int(total) if total.isdigit() else None,
        "note": note.strip()[:1000],
        "reading": reading_obj,
    }, indent=1))
    return fid


@app.post("/api/feedback")
async def api_feedback(
    photo: Annotated[UploadFile, File()],
    verdict: Annotated[str, Form()],
    reading: Annotated[str, Form(max_length=100_000)] = "",
    correct_total: Annotated[str, Form(max_length=8)] = "",
    note: Annotated[str, Form(max_length=2000)] = "",
) -> dict:
    if verdict not in ("good", "bad"):
        raise HTTPException(400, "verdict must be good or bad")
    data = await photo.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "That photo is too big (25 MB max).")
    fid = await run_in_threadpool(_save_feedback, data, verdict, reading, correct_total, note)
    return {"ok": True, "id": fid}


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True}


@app.post("/api/score")
async def api_score(photo: Annotated[UploadFile, File()]) -> dict:
    data = await photo.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "That photo is too big (25 MB max).")
    return await run_in_threadpool(_score_bytes, data)


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    p = argparse.ArgumentParser(prog="sandcastles-web")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args(argv)
    uvicorn.run(app, host=a.host, port=a.port, proxy_headers=True, workers=1)


if __name__ == "__main__":
    main()
