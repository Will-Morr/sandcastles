"""Tile numbers: every tile but the starter has its id printed small, in pale
blue-white, at the bottom centre (tiles are never rotated, rulebook p. 8).

A number identifies the physical tile, and the same tiles turn up game after
game, so a number read with confidence can be looked up in the table of known
tiles (``sandcastles.tiledb``): to check what the vision read, and to fill in
what it missed.

Reading: re-rectify the tile at a higher resolution, take the bottom-centre
strip, mark pixels brighter and bluer than the strip's sand, split into one or
two glyphs (by width, at the thinnest column), and classify each glyph by
shape with nearest neighbours against labelled glyphs (``digits.npz``, rebuilt
by ``tools/train_tile_numbers.py``).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import cache
from importlib.resources import files

import cv2
import numpy as np

STRIP_PX = 600  # tile side when re-rectifying for the number
STRIP = (0.85, 1.0, 0.3, 0.7)  # y0, y1, x0, x1 as fractions of the upright tile
GLYPH = 16
HOLDOUT: set[str] = set()  # photos whose own glyphs to leave out (honest evaluation)


@dataclass
class TileNumber:
    value: int | None  # None when unreadable
    dist: float  # worst glyph's distance to its nearest example (lower = surer)


def strip(image: np.ndarray, quad: np.ndarray, k: int) -> np.ndarray:
    """Bottom-centre strip of the upright tile whose image corners are ``quad``
    (lattice orientation; ``k`` quarter turns, as ``np.rot90``, make it upright).
    Warps only the strip: the same pixels as warping the whole tile at
    ``STRIP_PX``, turning it and cropping."""
    n = STRIP_PX
    M = cv2.getPerspectiveTransform(quad.astype(np.float32), np.float32([[0, 0], [n, 0], [n, n], [0, n]]))
    # np.rot90 by k in (x, y) pixel coordinates of an n x n image.
    m = n - 1
    R = {0: [[1, 0, 0], [0, 1, 0]], 1: [[0, 1, 0], [-1, 0, m]],
         2: [[-1, 0, m], [0, -1, m]], 3: [[0, -1, m], [1, 0, 0]]}[k % 4]
    y0, y1, x0, x1 = STRIP
    T = np.array([[1, 0, -int(x0 * n)], [0, 1, -int(y0 * n)], [0, 0, 1]], np.float64)
    H = T @ np.vstack([np.array(R, np.float64), [0, 0, 1]]) @ M
    size = (int(x1 * n) - int(x0 * n), int(y1 * n) - int(y0 * n))
    return cv2.warpPerspective(image, H, size, flags=cv2.INTER_CUBIC)


def glyph_mask(s: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(s, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, B = lab[..., 0], lab[..., 2]
    score = cv2.GaussianBlur((L - np.median(L)) + 1.5 * (np.median(B) - B), (3, 3), 0)
    m = (score > max(12.0, float(np.percentile(score, 97)) * 0.5)).astype(np.uint8) * 255
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def glyphs(s: np.ndarray) -> list[np.ndarray]:
    m = glyph_mask(s)
    h, w = m.shape
    count, lbl, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    for i in range(1, count):
        x, _, bw, bh, a = st[i]
        if 0.3 * h <= bh <= 0.95 * h and a >= 40 and bw <= 0.6 * w and x >= 0.1 * w and x + bw <= 0.9 * w:
            keep[lbl == i] = 255
    ys, xs = np.nonzero(keep)
    if len(xs) == 0:
        return []
    box = keep[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    H, W = box.shape
    if W / H < 0.95:
        return [box]
    col = box.sum(0).astype(float)
    a, b = int(0.3 * W), int(0.7 * W)
    cut = a + int(np.argmin(col[a:b]))
    out = []
    for p in (box[:, :cut], box[:, cut:]):
        ys, xs = np.nonzero(p)
        if len(xs) == 0:
            return []
        out.append(p[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1])
    return out


def glyph_feature(g: np.ndarray) -> np.ndarray:
    h, w = g.shape
    s = max(h, w)
    sq = np.zeros((s, s), np.uint8)
    sq[(s - h) // 2 : (s - h) // 2 + h, (s - w) // 2 : (s - w) // 2 + w] = g
    f = cv2.resize(sq, (GLYPH, GLYPH), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() / 255
    return np.concatenate([f, [2 * np.log(w / h)]]).astype(np.float32)


@cache
def _all_examples() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with files("sandcastles.vision").joinpath("digits.npz").open("rb") as f:
        d = np.load(f)
        return d["X"].astype(np.float32), d["y"].astype(np.int8), d["src"]


def classify_glyph(g: np.ndarray, k: int = 3) -> tuple[int, float]:
    X, y, src = _all_examples()
    if HOLDOUT:
        keep = ~np.isin(src, list(HOLDOUT))
        X, y = X[keep], y[keep]
    dist = np.linalg.norm(X - glyph_feature(g), axis=1)
    nn = np.argsort(dist)[:k]
    votes: Counter = Counter()
    for j in nn:
        votes[int(y[j])] += 1 / (dist[j] + 0.5)
    v = votes.most_common(1)[0][0]
    return v, float(min(dist[j] for j in nn if y[j] == v))


def read_number(image: np.ndarray, quad: np.ndarray, k: int, max_dist: float = 4.0) -> TileNumber:
    gs = glyphs(strip(image, quad, k))
    if not gs:
        return TileNumber(None, float("inf"))
    digits = [classify_glyph(g) for g in gs]
    worst = max(d for _, d in digits)
    value = int("".join(str(v) for v, _ in digits))
    if worst > max_dist or value == 0:
        return TileNumber(None, round(worst, 2))
    return TileNumber(value, round(worst, 2))
