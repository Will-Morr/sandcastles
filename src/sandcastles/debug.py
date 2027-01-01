"""Debug renders: annotated photo and a contact sheet of upright tiles."""

from __future__ import annotations

import cv2
import numpy as np

from .pipeline import PipelineResult

COLORS = {
    "window": (0, 200, 255),
    "star:pink": (180, 105, 255),
    "star:blue": (255, 80, 0),
    "star:green": (0, 180, 0),
    "star:yellow": (0, 230, 255),
    "star:red": (0, 0, 230),
    "shell": (200, 120, 160),
    "shovel": (40, 40, 200),
    "bucket": (200, 60, 60),
    "bird": (60, 60, 60),
}


def _color(label: str):
    return COLORS.get(label.split(":")[0] if label.startswith("window") else label, (255, 0, 255))


def contact_sheet(res: PipelineResult, gap: int = 8) -> np.ndarray:
    n = res.cells[0].image.shape[0] if res.cells else 100
    rows = max(c.row for c in res.cells) + 1
    cols = max(c.col for c in res.cells) + 1
    sheet = np.full((rows * (n + gap) + 40, cols * (n + gap), 3), 40, np.uint8)
    for c in res.cells:
        tile = c.image.copy()
        for d in c.reading.detections:
            x, y, w, h = d.box
            cv2.rectangle(tile, (x, y), (x + w, y + h), _color(d.label), 2)
        rd = c.reading
        label = f"{'S ' if rd.sky else ''}{rd.lo}/{rd.hi}"
        if rd.birds:
            label += f" b{rd.birds}"
        if c.tile_id is not None:
            label += f" #{c.tile_id}" + ("*" if c.source == "table" else "")
        cv2.putText(tile, label, (4, n - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(tile, label, (4, n - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y0 = (rows - 1 - c.row) * (n + gap)
        x0 = c.col * (n + gap)
        sheet[y0 : y0 + n, x0 : x0 + n] = tile
    s = res.score
    text = f"total {s.total}  " + "  ".join(f"{k} {v}" for k, v in s.parts.items())
    cv2.putText(sheet, text, (6, sheet.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return sheet


def annotate_photo(res: PipelineResult) -> np.ndarray:
    img = res.image.copy()
    for c in res.cells:
        q = c.quad.astype(np.int32)
        cv2.polylines(img, [q], True, (0, 0, 255), 3)
        cx, cy = q.mean(0).astype(int)
        cv2.putText(img, f"r{c.row}c{c.col}", (cx - 30, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cx, cy = img.shape[1] // 2, img.shape[0] // 2
    ux, uy = res.up
    cv2.arrowedLine(img, (cx, cy), (cx + 120 * ux, cy + 120 * uy), (255, 0, 0), 6, tipLength=0.3)
    return img


# ---- step-by-step views for the web page -----------------------------------------------

MASK_COLORS = {  # BGR false colours for the per-tile feature view, drawn in order
    "white": (150, 150, 150),
    "windows": (0, 140, 255),
    "lavender": (200, 120, 170),
    "shovel": (40, 40, 220),
    "birds": (20, 20, 20),
    "star:pink": (180, 105, 255),
    "star:blue": (255, 80, 0),
    "star:green": (0, 170, 0),
    "star:yellow": (0, 220, 255),
    "star:red": (0, 0, 200),
}


def _fit(img: np.ndarray, size: int) -> np.ndarray:
    s = size / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def _label(img: np.ndarray, text: str, org, scale: float = 0.8, color=(255, 255, 255)) -> None:
    t = max(1, round(scale * 2))
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), t + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, t, cv2.LINE_AA)


def _grid(res: PipelineResult, tiles: dict, gap: int = 8) -> np.ndarray:
    """Lay per-tile images out where the tiles sit in the castle (row 0 at the bottom)."""
    n = next(iter(tiles.values())).shape[0]
    rows = max(c.row for c in res.cells) + 1
    cols = max(c.col for c in res.cells) + 1
    sheet = np.full((rows * (n + gap) - gap, cols * (n + gap) - gap, 3), 40, np.uint8)
    for c in res.cells:
        y0, x0 = (rows - 1 - c.row) * (n + gap), c.col * (n + gap)
        sheet[y0 : y0 + n, x0 : x0 + n] = tiles[(c.row, c.col)]
    return sheet


def _mask_view(img: np.ndarray, mask: np.ndarray, color=(0, 220, 120)) -> np.ndarray:
    out = (img * 0.35).astype(np.uint8)
    out[mask > 0] = (0.45 * img[mask > 0] + 0.55 * np.array(color)).astype(np.uint8)
    return out


def _step_mask(res: PipelineResult) -> np.ndarray:
    return _mask_view(res.image, res.debug["mask"])


def _step_grid(res: PipelineResult) -> np.ndarray:
    img = (res.image * 0.6).astype(np.uint8)
    lat = res.debug["lattice"]
    lw = max(2, res.image.shape[0] // 400)
    u0, u1 = lat.u_range
    v0, v1 = lat.v_range
    for u in range(u0 - 1, u1 + 2):
        for v in range(v0 - 1, v1 + 2):
            q = lat.cell_quad(u, v).astype(np.int32)
            cv2.polylines(img, [q], True, (255, 220, 0), max(1, lw // 2), cv2.LINE_AA)
    for b in res.debug["blobs"]:
        box = cv2.boxPoints(cv2.minAreaRect(b.contour)).astype(np.int32)
        cv2.polylines(img, [box], True, (0, 255, 0), lw * 2, cv2.LINE_AA)
    return img


def _step_cells(res: PipelineResult) -> np.ndarray:
    img = res.image.copy()
    lw = max(2, res.image.shape[0] // 300)
    placed = {c.lattice: c for c in res.cells}
    for cell, q in res.debug["quads"].items():
        q = q.astype(np.int32)
        ok = cell in placed
        cv2.polylines(img, [q], True, (0, 0, 255) if ok else (128, 128, 128), lw, cv2.LINE_AA)
        if ok:
            c = placed[cell]
            cx, cy = q.mean(0).astype(int)
            tag = ("sky " if c.reading.sky else "") + f"r{c.row} c{c.col}"
            _label(img, tag, (cx - 60, cy), res.image.shape[0] / 1500)
    cx, cy = img.shape[1] // 2, img.shape[0] // 2
    ux, uy = res.up
    L = img.shape[0] // 8
    cv2.arrowedLine(img, (cx, cy), (cx + L * ux, cy + L * uy), (255, 60, 0), lw * 3, cv2.LINE_AA, tipLength=0.3)
    _label(img, "up", (cx + L * ux + 10, cy + L * uy), res.image.shape[0] / 1200, (255, 200, 120))
    return img


def _step_upright(res: PipelineResult) -> np.ndarray:
    return _grid(res, {(c.row, c.col): c.image for c in res.cells})


def _step_features(res: PipelineResult) -> np.ndarray:
    tiles = {}
    for c in res.cells:
        m = c.reading.masks or {}
        view = (c.image * 0.25).astype(np.uint8)
        sky = m.get("sky")
        if sky is not None:
            view[sky > 0] = (120, 80, 40)
        for key, col in MASK_COLORS.items():
            k = m.get(key)
            if k is not None:
                view[k > 0] = col
        tiles[(c.row, c.col)] = view
    return _grid(res, tiles)


def _step_windows(res: PipelineResult) -> np.ndarray:
    from .vision.config import VisionConfig

    cfg = VisionConfig()
    tiles = {}
    for c in res.cells:
        m = c.reading.masks or {}
        view = _mask_view(c.image, m.get("windows", np.zeros(c.image.shape[:2], np.uint8)), (0, 140, 255))
        for d in c.reading.detections:
            if d.label.startswith("window"):
                x, y, w, h = d.box
                cv2.rectangle(view, (x, y), (x + w, y + h), (255, 255, 255), 2)
        n = c.image.shape[0]
        for ry in cfg.row_y.values():
            y = int(ry * n)
            cv2.line(view, (0, y), (10, y), (255, 255, 0), 2)
        _label(view, f"{c.reading.lo}/{c.reading.hi}", (6, n - 10), 0.7)
        tiles[(c.row, c.col)] = view
    return _grid(res, tiles)


def _step_detections(res: PipelineResult) -> np.ndarray:
    return contact_sheet(res)


WHY_COLORS = {  # BGR border colour per identification reason (pipeline.WHY_*)
    "number+look": (0, 200, 0),
    "clear number": (230, 160, 0),
    "look overruled number": (0, 0, 255),
    "look, no number": (0, 200, 255),
    "look, weak number": (0, 140, 255),
    "look+contents": (255, 200, 0),
    "duplicate number": (200, 0, 200),
    "starter": (200, 200, 200),
    "unidentified": (90, 90, 90),
}


def _step_identify(res: PipelineResult) -> np.ndarray:
    tiles = {}
    for c in res.cells:
        view = (c.image * 0.55).astype(np.uint8)
        n = view.shape[0]
        cv2.rectangle(view, (0, 0), (n - 1, n - 1), WHY_COLORS.get(c.why, (255, 0, 255)), 10)
        tid = "?" if c.tile_id is None else f"#{c.tile_id}"
        tid += "  table" if c.source == "table" else "  vision"
        num = "-" if c.number is None else f"{c.number} (d {c.number_dist:.1f})"
        look = "-" if c.look is None else f"{c.look.number} ({c.look.similarity:.2f}, +{c.look.margin:.2f})"
        if c.why == "starter":
            look = "-"
        lines = [(tid, 0.9), (c.why, 0.72), (f"number {num}", 0.66), (f"look {look}", 0.66)]
        lines += [(f"vision: {d}", 0.62) for d in c.disagree[:3]]
        y = 34
        for text, sc in lines:
            color = (90, 130, 255) if text.startswith("vision:") else (255, 255, 255)
            _label(view, text, (14, y), sc, color)
            y += int(44 * sc) + 6
        tiles[(c.row, c.col)] = view
    return _grid(res, tiles)


STEPS = [
    ("mask", "1. Tile mask",
     ("Pixels that look like sand or sky tiles (bright, low saturation, or sky blue), with holes filled. "
     "Everything else is table."),
     _step_mask),
    ("grid", "2. Square tiles and grid",
     ("Green: blobs clean enough to be a single square tile. Blue lines: the placement grid fitted to "
     "their centres with a homography, so perspective and rotation drop out."),
     _step_grid),
    ("cells", "3. Occupied cells and which way is up",
     ("Red: grid cells mostly covered by tile, with their corners snapped to the tile edges. The arrow is "
     "'up', chosen from where the sky tiles sit and the rule that sand can't float."),
     _step_cells),
    ("upright", "4. Rectified tiles",
     ("Each cell warped to a flat square and turned upright, laid out as the castle (bottom row at the "
     "bottom)."),
     _step_upright),
    ("features", "5. Colour features",
     ("What each colour test picked up: orange windows, starfish in their colours, lavender shells and "
     "buckets, red shovel blades, grey for numeral-white, blue sky and black bird shapes."),
     _step_features),
    ("windows", "6. Window slots",
     ("Orange: window-coloured pixels left after removing symbols. White boxes: the 8 fixed window "
     "slots that were full enough to count. Numbers are lower/upper row counts."),
     _step_windows),
    ("detections", "7. Final reading",
     ("Every detection on every tile, with the per-tile window counts and birds. #n is the tile "
     "identified by its printed number; * means its contents came from the table of known tiles."),
     _step_detections),
    ("identify", "8. Tile identification",
     ("How each tile was recognised. 'number' is the printed number as read, with its glyph distance "
      "(under 2.5 counts as clear); 'look' is the closest-looking known tile, with similarity and lead "
      "over the runner-up. Border: green number and look agree, blue clear number, orange look alone, cyan close looks settled by windows and sky, "
      "red look overruled the number, purple duplicate number, grey unidentified. 'vision:' lines are "
      "where the colour reading differed from the table (vision > table)."),
     _step_identify),
]


def steps(res: PipelineResult, size: int = 1400) -> list[tuple[str, str, str, np.ndarray]]:
    """(key, title, caption, BGR image) for each pipeline stage. Needs read(..., debug=True)."""
    if res.debug is None:
        raise ValueError("run CastleReader.read(image, debug=True) to keep the intermediate stages")
    return [(k, t, cap, _fit(fn(res), size)) for k, t, cap, fn in STEPS]
