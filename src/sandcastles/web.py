"""Phone-friendly web app: snap a castle, get the score and the review image.

Run locally with ``uv run --extra web sandcastles-web`` (port 8000), or behind a
reverse proxy with ``sandcastles-web --host 127.0.0.1 --port 8090``.
Photos are processed in memory and never stored.
"""

from __future__ import annotations

import argparse
import base64
import io
import threading
from importlib.resources import files
from typing import Annotated

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse

from .pipeline import CastleReader
from .report import review_image

MAX_UPLOAD = 25 * 1024 * 1024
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
        png = io.BytesIO()
        review_image(res).save(png, "PNG", optimize=True)
    s = res.score
    return {
        "total": s.total,
        "parts": s.parts,
        "counts": s.counts,
        "pairs": len(s.star_pairs),
        "tiles": res.info.get("tiles_found"),
        "castle": res.castle.to_dict(),
        "review": "data:image/png;base64," + base64.b64encode(png.getvalue()).decode(),
    }


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return files("sandcastles").joinpath("static/index.html").read_text()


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
