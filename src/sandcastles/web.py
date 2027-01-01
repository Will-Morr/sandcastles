"""Phone-friendly web app: snap a castle, get the score and the review image.

Run locally with ``uv run --extra web sandcastles-web`` (port 8000), or behind a
reverse proxy with ``sandcastles-web --host 127.0.0.1 --port 8090``.
Every scored photo is saved as future training data under
``$SANDCASTLES_DATA_DIR/uploads/<id>/``: the photo re-encoded (so EXIF and GPS
data are dropped) and a ``meta.json`` with the reading and a rough, anonymous
visitor fingerprint (see ``_visitor``). A good/bad vote also saves the photo, the
review image and a fuller ``meta.json`` (verdict, the full reading, the code's git
commit, config and library versions) under ``$SANDCASTLES_DATA_DIR/feedback/<id>/``.
IP addresses are never written anywhere: only a salted one-way hash of one.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import logging
import os
import secrets
import threading
import time
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse

from .buildinfo import build_info, runtime_info
from .debug import steps as debug_steps
from .pipeline import PIPELINE_VERSION, CastleReader, PipelineResult
from .report import SUMMARY_HEIGHT, review_image, score_rows

MAX_UPLOAD = 25 * 1024 * 1024
MAX_FEEDBACK = 5000  # stop accepting votes past this many saved examples
MAX_UPLOADS = 50_000  # stop saving scored photos past this many...
MIN_FREE_BYTES = 2 * 1024**3  # ...or when the disk gets this close to full
UPLOAD_SCHEMA = 1  # bump when uploads/<id>/meta.json changes shape
META_SCHEMA = 3  # bump when meta.json changes shape
DATA_DIR = Path(os.environ.get("SANDCASTLES_DATA_DIR", "feedback_data"))
NO_CASTLE = ("I couldn't find a castle in that photo. Shoot from above, fill the frame, "
             "and keep the whole castle in view.")
_reader = CastleReader()
log = logging.getLogger("sandcastles.web")
_lock = threading.Lock()  # one CV job at a time: keeps memory flat on a small server

app = FastAPI(title="Sandcastles scorer", docs_url=None, redoc_url=None, openapi_url=None)


def _decode(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)  # applies EXIF rotation
    if img is None:
        raise HTTPException(400, "That file isn't a photo I can read. Try a JPEG or PNG.")
    return img


def _run(img: np.ndarray) -> tuple[PipelineResult, bytes, float]:
    """Read the castle and render the review image. Raises ValueError and
    friends when no castle is found."""
    with _lock:
        t = time.perf_counter()
        res = _reader.read(img)
        out = io.BytesIO()
        # JPEG with full-resolution colour: ~10 ms and ~1/3 the size of an optimised PNG,
        # text stays crisp, and every app the image gets shared to can open it.
        review_image(res).save(out, "JPEG", quality=90, subsampling=0)
        return res, out.getvalue(), (time.perf_counter() - t) * 1000


def _salt() -> bytes:
    """A random secret kept beside the data, so IP hashes can't be reversed by
    trying every address, yet stay stable across restarts."""
    p = DATA_DIR / ".visitor_salt"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(secrets.token_bytes(32))
    return p.read_bytes()


def _visitor(request: Request, client_id: str = "", session_id: str = "", device: str = "") -> dict:
    """A rough, anonymous fingerprint for usage stats: the browser's own random id
    (kept in its localStorage), this page load's id, a salted hash of IP + user
    agent (groups visits when localStorage is cleared; the IP itself is never
    stored), and device hints the page reports (screen, timezone, language)."""
    ip = request.client.host if request.client else ""
    ua = request.headers.get("user-agent", "")
    salt = _salt()
    try:
        dev = json.loads(device) if device else {}
        dev = {str(k)[:20]: (v if isinstance(v, int | float | bool) else str(v)[:60])
               for k, v in dev.items()} if isinstance(dev, dict) else {}
    except json.JSONDecodeError:
        dev = {}
    return {
        "client_id": "".join(c for c in client_id if c.isalnum() or c == "-")[:40] or None,
        "session_id": "".join(c for c in session_id if c.isalnum() or c == "-")[:40] or None,
        "ip_ua_hash": hashlib.sha256(salt + ip.encode() + b"|" + ua.encode()).hexdigest()[:16],
        "ip_hash": hashlib.sha256(salt + ip.encode()).hexdigest()[:16],
        "user_agent": ua[:300],
        "accept_language": request.headers.get("accept-language", "")[:100],
        "device": dev,
    }


def _save_upload(data: bytes, img: np.ndarray, res: PipelineResult | None, error: str | None,
                 ms: float | None, visitor: dict) -> str | None:
    """Keep a scored photo as future training data. Never fails the request."""
    try:
        out_dir = DATA_DIR / "uploads"
        out_dir.mkdir(parents=True, exist_ok=True)
        import shutil

        if shutil.disk_usage(out_dir).free < MIN_FREE_BYTES:
            return None
        if sum(1 for _ in out_dir.iterdir()) >= MAX_UPLOADS:
            return None
        now = datetime.now(UTC)
        uid = f"{now:%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
        d = out_dir / uid
        d.mkdir()
        _, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])  # drops EXIF/GPS
        (d / "photo.jpg").write_bytes(jpg.tobytes())
        meta = {
            "schema": UPLOAD_SCHEMA,
            "id": uid,
            "received": now.isoformat(timespec="seconds"),
            "pipeline_version": PIPELINE_VERSION,
            "build": build_info().get("commit_short"),
            "photo": {"upload_bytes": len(data), "upload_sha256": hashlib.sha256(data).hexdigest(),
                      "width": img.shape[1], "height": img.shape[0]},
            "processing_ms": round(ms) if ms is not None else None,
            "error": error,
            "total": res.score.total if res else None,
            "result": res.to_dict() if res else None,
            "visitor": visitor,
        }
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        return uid
    except Exception:  # noqa: BLE001 - saving is best effort; scoring must still answer
        return None


def _score_bytes(data: bytes, visitor: dict | None = None) -> dict:
    img = _decode(data)
    try:
        res, review, ms = _run(img)
    except Exception as e:  # lattice fit fails when no castle is visible
        uid = _save_upload(data, img, None, f"{type(e).__name__}: {e}", None, visitor) if visitor is not None else None
        log.info("score: no castle, upload %s, %dx%d: %s", uid, img.shape[1], img.shape[0], e)
        raise HTTPException(422, NO_CASTLE) from e
    upload_id = _save_upload(data, img, res, None, ms, visitor) if visitor is not None else None
    log.info("score: %d points, %d tiles, %d from table, upload %s, visitor %s, %.0f ms",
             res.score.total, len(res.cells), res.info.get("from_table", 0), upload_id,
             (visitor or {}).get("client_id") or (visitor or {}).get("ip_ua_hash"), ms)
    s = res.score
    return {
        "upload_id": upload_id,
        "total": s.total,
        "parts": s.parts,
        "score_rows": [{"name": name, "detail": detail, "points": pts} for _, name, detail, pts in score_rows(s)],
        "summary_height": SUMMARY_HEIGHT,
        "counts": s.counts,
        "pairs": len(s.star_pairs),
        "tiles": res.info.get("tiles_found"),
        "castle": res.castle.to_dict(),
        "build": build_info().get("commit_short"),
        "pipeline_version": PIPELINE_VERSION,
        "review": "data:image/jpeg;base64," + base64.b64encode(review).decode(),
    }


def _jpeg_url(img: np.ndarray, quality: int = 82) -> str:
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def _steps_bytes(data: bytes) -> dict:
    """The pipeline's intermediate stages as images, for the page's 'how it read this' panel."""
    img = _decode(data)
    with _lock:
        try:
            res = _reader.read(img, debug=True)
        except Exception as e:  # lattice fit fails when no castle is visible
            raise HTTPException(422, NO_CASTLE) from e
        out = [{"key": k, "title": t, "caption": cap, "image": _jpeg_url(im)}
               for k, t, cap, im in debug_steps(res)]
    return {"total": res.score.total, "build": build_info().get("commit_short"), "info": res.info, "steps": out}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return files("sandcastles").joinpath("static/index.html").read_text()


def _config_snapshot() -> tuple[dict, str]:
    cfg = asdict(_reader.cfg)
    blob = json.dumps(cfg, sort_keys=True).encode()
    return cfg, hashlib.sha256(blob).hexdigest()[:12]


def _save_feedback(data: bytes, verdict: str, reading: str, correct_total: str, note: str,
                   client: dict, photo_info: dict) -> str:
    img = _decode(data)
    try:
        client_reading = json.loads(reading) if reading else None
    except json.JSONDecodeError:
        client_reading = None
    out_dir = DATA_DIR / "feedback"
    out_dir.mkdir(parents=True, exist_ok=True)
    if sum(1 for _ in out_dir.iterdir()) >= MAX_FEEDBACK:
        raise HTTPException(507, "Thanks, but the training set is full for now.")

    # Re-read the photo here so the saved result is tied to exactly this photo and
    # this commit, not just whatever the browser sent back.
    result = review = error = None
    ms = None
    try:
        res, review, ms = _run(img)
        result = res.to_dict()
    except Exception as e:  # noqa: BLE001 - a photo the pipeline can't read is still useful data
        error = f"{type(e).__name__}: {e}"

    now = datetime.now(UTC)
    fid = f"{now:%Y%m%d-%H%M%S}-{secrets.token_hex(3)}-{verdict}"
    d = out_dir / fid
    d.mkdir()
    _, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])  # drops EXIF/GPS
    (d / "photo.jpg").write_bytes(jpg.tobytes())
    if review:
        (d / "review.jpg").write_bytes(review)

    total = correct_total.strip()
    cfg, cfg_hash = _config_snapshot()
    meta = {
        "schema": META_SCHEMA,
        "id": fid,
        "received": now.isoformat(timespec="seconds"),
        "verdict": verdict,
        "correct_total": int(total) if total.isdigit() else None,
        "note": note.strip()[:1000],
        "scored_total": result["total"] if result else None,
        "build": build_info(),
        "runtime": runtime_info(),
        "config_hash": cfg_hash,
        "config": cfg,
        "photo": {
            **photo_info,
            "upload_bytes": len(data),
            "upload_sha256": hashlib.sha256(data).hexdigest(),
            "width": img.shape[1],
            "height": img.shape[0],
            "stored": "photo.jpg (re-encoded JPEG q95, EXIF rotation applied, metadata dropped)",
        },
        "processing_ms": round(ms) if ms is not None else None,
        "error": error,
        "result": result,
        "client": {
            **client,
            "reading": client_reading,
            "build": (client_reading or {}).get("build"),
            "matches_server": bool(result and client_reading and client_reading.get("total") == result["total"]),
        },
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    return fid


@app.post("/api/feedback")
async def api_feedback(
    request: Request,
    photo: Annotated[UploadFile, File()],
    verdict: Annotated[str, Form()],
    reading: Annotated[str, Form(max_length=100_000)] = "",
    correct_total: Annotated[str, Form(max_length=8)] = "",
    note: Annotated[str, Form(max_length=2000)] = "",
    upload_id: Annotated[str, Form(max_length=40)] = "",
    client_id: Annotated[str, Form(max_length=60)] = "",
    session_id: Annotated[str, Form(max_length=60)] = "",
    device: Annotated[str, Form(max_length=2000)] = "",
) -> dict:
    if verdict not in ("good", "bad"):
        raise HTTPException(400, "verdict must be good or bad")
    data = await photo.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "That photo is too big (25 MB max).")
    # No raw IP address: the browser type for camera quirks, the scored upload this
    # vote is about, and the same anonymous visitor fingerprint as uploads.
    client = {"user_agent": request.headers.get("user-agent", "")[:300],
              "upload_id": "".join(c for c in upload_id if c.isalnum() or c == "-") or None,
              "visitor": _visitor(request, client_id, session_id, device)}
    photo_info = {
        "content_type": photo.content_type,
        "extension": Path(photo.filename or "").suffix.lower()[:10] or None,
    }
    fid = await run_in_threadpool(_save_feedback, data, verdict, reading, correct_total, note, client, photo_info)
    log.info("vote: %s, correct total %s, id %s, upload %s", verdict, correct_total or "-", fid, client["upload_id"])
    return {"ok": True, "id": fid}


@app.get("/healthz")
def healthz() -> dict:
    b = build_info()
    return {"ok": True, "pipeline_version": PIPELINE_VERSION, "commit": b.get("commit_short"),
            "deployed_at": b.get("deployed_at")}


@app.post("/api/score")
async def api_score(
    request: Request,
    photo: Annotated[UploadFile, File()],
    client_id: Annotated[str, Form(max_length=60)] = "",
    session_id: Annotated[str, Form(max_length=60)] = "",
    device: Annotated[str, Form(max_length=2000)] = "",
) -> dict:
    data = await photo.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "That photo is too big (25 MB max).")
    visitor = _visitor(request, client_id, session_id, device)
    return await run_in_threadpool(_score_bytes, data, visitor)


@app.post("/api/steps")
async def api_steps(photo: Annotated[UploadFile, File()]) -> dict:
    data = await photo.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "That photo is too big (25 MB max).")
    return await run_in_threadpool(_steps_bytes, data)


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    p = argparse.ArgumentParser(prog="sandcastles-web")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--log-level", default=os.environ.get("SANDCASTLES_LOG_LEVEL", "INFO"),
                   help="INFO: one line per photo and vote; DEBUG: also every tile's identification")
    a = p.parse_args(argv)
    # To journald on the server (journalctl -u sandcastles). No IP addresses are logged.
    logging.basicConfig(level=a.log_level.upper(), format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("PIL").setLevel(logging.WARNING)
    # No access log: it would record visitor IP addresses, which we promise not to keep
    # (uploads keep only a salted hash).
    uvicorn.run(app, host=a.host, port=a.port, proxy_headers=True, workers=1, access_log=False)


if __name__ == "__main__":
    main()
