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
