"""Birds by their black wing tips: a fallback for when the white-shape test
finds no bird on a sky tile (a gull against a cloud, or washed out by glare).

Every gull in the art has dark wing tips. Dark marks are pixels much darker
than their surroundings (V over a morphological closing of V), inside the sky
part of the tile (connected to the top edge), with bright surroundings and
not warm-coloured (a starfish arm or the sand below). Marks are grouped into
birds by the non-sky body that joins them.

Measured on the 70 labelled sky tiles: on its own this counts 51 right (the
white-shape test 61), but used only when that test finds nothing, the two
together get 67.
"""

from __future__ import annotations

import cv2
import numpy as np


def _hue_dist(a, b):
    d = np.abs(a - b)
    return np.minimum(d, 180 - d)


def wingtip_marks(im: np.ndarray, dark_ratio: float = 0.72, ring_min: float = 1.04,
                  hue_tol: float = 30) -> list[tuple[int, int, int, int]]:
    n = im.shape[0]
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n // 12 | 1, n // 12 | 1))
    ratio = v / np.maximum(cv2.morphologyEx(v, cv2.MORPH_CLOSE, k), 1)
    med_v = np.median(v)
    top = hsv[2 : n // 8, n // 8 : -n // 8].reshape(-1, 3)  # this tile's sky, from its top rows
    sky_h, sky_s, sky_v = np.median(top[:, 0]), np.median(top[:, 1]), np.median(top[:, 2])
    skyish = (_hue_dist(h, sky_h) < 15) & (s > 0.5 * sky_s) & (v > 0.6 * sky_v)
    whiteish = (s < 0.5 * sky_s) & (v > med_v)
    dark = ratio < dark_ratio
    reg = (skyish | whiteish | dark).astype(np.uint8)
    _, lab, _, _ = cv2.connectedComponentsWithStats(reg)
    top_labels = set(np.unique(lab[: n // 10][reg[: n // 10] > 0])) - {0}
    sky_region = np.isin(lab, list(top_labels))
    count, lab, st, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
    out = []
    for i in range(1, count):
        x, y, w, hh, a = st[i]
        if a < 0.0003 * n * n or x <= 2 or y <= 2 or x + w >= n - 2 or y + hh >= n - 2:
            continue
        m = lab == i
        if sky_region[m].mean() < 0.9:
            continue
        ring = (cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~m
        if np.median(v[ring]) / med_v < ring_min:
            continue
        if _hue_dist(np.median(h[m]), sky_h) > hue_tol and np.median(s[m]) > 0.5 * sky_s:
            continue  # warm: a starfish arm or sand, not a wing tip
        out.append((int(x), int(y), int(w), int(hh)))
    return out


def count_birds(im: np.ndarray, body_s: float = 0.8, hue_tol: float = 12) -> tuple[int, list]:
    """(birds, mark boxes): wing-tip marks grouped by the non-sky body joining them."""
    n = im.shape[0]
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32)
    top = hsv[2 : n // 8, n // 8 : -n // 8].reshape(-1, 3)
    sky_h, sky_s = np.median(top[:, 0]), np.median(top[:, 1])
    skyish = (_hue_dist(hsv[:, :, 0], sky_h) < hue_tol) & (hsv[:, :, 1] > body_s * sky_s)
    marks = wingtip_marks(im)
    _, lab, st, _ = cv2.connectedComponentsWithStats((~skyish).astype(np.uint8))
    bodies = set()
    for x, y, w, h in marks:
        ids = [i for i in np.unique(lab[y : y + h, x : x + w]) if i]
        bodies.add(max(ids, key=lambda i: st[i, 4]) if ids else ("alone", x, y))
    return len(bodies), marks
