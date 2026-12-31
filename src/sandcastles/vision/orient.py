"""Stage 3: work out which way is up.

The photo can be taken from any side of the table. Two independent cues:

1. Sky tiles: the blue sky band is at the top of the tile.
2. Gravity: sand tiles stand on the bottom row or on another tile, so the
   correct "down" leaves no floating tiles.

Directions are image-space unit vectors (x right, y down). ``k`` is the
number of 90-degree counter-clockwise turns that make a lattice-oriented
tile crop upright.
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import VisionConfig
from .lattice import in_ranges

# up vector -> CCW quarter turns to make it point at image-up
UPS = {(0, -1): 0, (1, 0): 1, (0, 1): 2, (-1, 0): 3}


def sky_votes(crops: dict[tuple[int, int], np.ndarray], cfg: VisionConfig) -> dict[tuple[int, int], float]:
    votes = {d: 0.0 for d in UPS}
    for crop in crops.values():
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        m = in_ranges(hsv, cfg.sky_hsv)
        frac = cv2.countNonZero(m) / m.size
        if frac < cfg.sky_tile_min_frac:
            continue
        ys, xs = np.nonzero(m)
        n = crop.shape[0]
        off = np.array([xs.mean() - n / 2, ys.mean() - n / 2])
        best = max(UPS, key=lambda d: off @ np.array(d))
        votes[best] += frac
    return votes


def to_castle(cells, up) -> dict[tuple[int, int], tuple[int, int]]:
    """Map lattice cells (u, v) to castle (row, col) for a given up vector."""
    ux, uy = up
    right = (-uy, ux)
    rc = {cell: (cell[0] * ux + cell[1] * uy, cell[0] * right[0] + cell[1] * right[1]) for cell in cells}
    r0 = min(r for r, _ in rc.values())
    c0 = min(c for _, c in rc.values())
    return {cell: (r - r0, c - c0) for cell, (r, c) in rc.items()}


def floating(cells, up, sky: set) -> int:
    """How many sand tiles would float (nothing below, not on the bottom row)."""
    m = to_castle(cells, up)
    occupied = {m[c] for c in cells if c not in sky}
    return sum(1 for c in cells if c not in sky and m[c][0] > 0 and (m[c][0] - 1, m[c][1]) not in occupied)


def find_up(cells, crops, cfg: VisionConfig) -> tuple[tuple[int, int], dict]:
    votes = sky_votes(crops, cfg)
    sky = {c for c, crop in crops.items() if _is_sky(crop, cfg)}
    floats = {d: floating(cells, d, sky) for d in UPS}
    dims = {d: max(r for r, _ in to_castle(cells, d).values()) + 1 for d in UPS}
    # Sky evidence first; gravity breaks ties and decides when there's no sky.
    # A castle is at most 5 tall.
    def key(d):
        return (dims[d] <= 5, votes[d], -floats[d])

    up = max(UPS, key=key)
    return up, {"sky_votes": {str(d): round(v, 2) for d, v in votes.items()}, "floating": {str(d): f for d, f in floats.items()}}


def _is_sky(crop, cfg) -> bool:
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    return cv2.countNonZero(in_ranges(hsv, cfg.sky_hsv)) / (crop.shape[0] * crop.shape[1]) >= cfg.sky_tile_min_frac
