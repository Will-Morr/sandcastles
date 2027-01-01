"""Stage 1-2: find tiles in the photo and fit the 5x5 placement lattice.

Tiles are segmented from the table by colour, clean square blobs are
clustered into lattice rows/columns, and a homography from lattice
coordinates to image pixels is fitted. That homography absorbs rotation,
scale and perspective, so every lattice cell (including odd-shaped tiles like
the starter, which don't segment as clean squares) can be sampled and
rectified the same way.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import VisionConfig


def in_ranges(hsv: np.ndarray, ranges) -> np.ndarray:
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        m |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    return m


def tile_mask(hsv: np.ndarray, cfg: VisionConfig) -> np.ndarray:
    _, s, v = cv2.split(hsv)
    sand = ((v > cfg.tile_min_v) & (s < cfg.tile_max_s)).astype(np.uint8) * 255
    mask = sand | in_ranges(hsv, cfg.sky_hsv)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # Fill holes (symbols, windows) inside each blob.
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, cs, -1, 255, cv2.FILLED)
    return filled


@dataclass
class Blob:
    center: np.ndarray  # (x, y)
    side: float
    angle: float  # degrees, folded to [-45, 45)
    contour: np.ndarray


def square_blobs(mask: np.ndarray, cfg: VisionConfig) -> list[Blob]:
    min_area = cfg.min_tile_area_frac * mask.shape[0] * mask.shape[1]
    out = []
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cs:
        a = cv2.contourArea(c)
        if a < min_area:
            continue
        (cx, cy), (w, h), ang = cv2.minAreaRect(c)
        if max(w, h) / max(min(w, h), 1) > cfg.max_aspect or a / (w * h) < cfg.min_fill:
            continue
        ang = ((ang + 45) % 90) - 45
        out.append(Blob(np.array([cx, cy]), (w + h) / 2, ang, c))
    return out


def _cluster_1d(vals: np.ndarray, side: float) -> np.ndarray:
    """Lattice index of each 1-D value: sorted values more than half a tile
    apart start a new cluster, and a gap several tiles wide (a row or column
    with no clean tile in it) skips that many indices, so the rows either
    side of it aren't fitted as neighbours."""
    order = np.argsort(vals)
    labels = np.empty(len(vals), int)
    k = 0
    for i, idx in enumerate(order):
        if i:
            d = vals[idx] - vals[order[i - 1]]
            if d > side * 0.5:
                k += max(1, round(d / side))
        labels[idx] = k
    return labels


@dataclass
class Lattice:
    """Maps lattice coords (u, v) — integer at cell centres — to image pixels."""

    H: np.ndarray  # 3x3, lattice -> image
    u_range: tuple[int, int]
    v_range: tuple[int, int]
    side: float  # median tile side in px

    def to_image(self, uv: np.ndarray) -> np.ndarray:
        pts = np.asarray(uv, np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)

    def cell_quad(self, u: int, v: int, inset: float = 0.0) -> np.ndarray:
        """Image corners of cell (u, v): TL, TR, BR, BL in lattice orientation."""
        d = 0.5 - inset
        return self.to_image([(u - d, v - d), (u + d, v - d), (u + d, v + d), (u - d, v + d)]).astype(np.float32)


def fit_lattice(blobs: list[Blob]) -> Lattice:
    if len(blobs) < 4:
        raise ValueError(f"found only {len(blobs)} clean tiles; need at least 4 to fit the grid")
    side = float(np.median([b.side for b in blobs]))
    ang = np.deg2rad(np.median([b.angle for b in blobs]))
    rot = np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]])
    pts = np.array([b.center for b in blobs])
    p = pts @ rot.T  # de-rotated so lattice axes ~ image axes
    u = _cluster_1d(p[:, 0], side)
    v = _cluster_1d(p[:, 1], side)
    src = np.stack([u, v], 1).astype(np.float64)
    H, _ = cv2.findHomography(src, pts.astype(np.float64), cv2.RANSAC, side * 0.15)
    if H is None:
        raise ValueError("could not fit a grid to the tiles")
    return Lattice(H, (int(u.min()), int(u.max())), (int(v.min()), int(v.max())), side)


def _poly_counts(mask: np.ndarray, pts: np.ndarray, thickness: int = 0) -> tuple[int, int]:
    """(pixels in the drawn polygon, of those how many are set in mask).
    Filled when thickness is 0, else a closed outline. Draws only inside the
    polygon's bounding box, which gives the same pixels as drawing on a
    full-size canvas at a fraction of the cost."""
    pad = thickness // 2 + 2
    h, w = mask.shape[:2]
    x0, y0 = np.maximum(pts.min(0) - pad, 0)
    x1, y1 = np.minimum(pts.max(0) + pad + 1, (w, h))
    if x1 <= x0 or y1 <= y0:
        return 0, 0
    roi = mask[y0:y1, x0:x1]
    m = np.zeros_like(roi)
    local = pts - (x0, y0)
    if thickness:
        cv2.polylines(m, [local], True, 255, thickness)
    else:
        cv2.fillConvexPoly(m, local, 255)
    return cv2.countNonZero(m), cv2.countNonZero(roi & m)


def _cell_filled(mask: np.ndarray, lat: Lattice, u: int, v: int, cfg: VisionConfig) -> bool:
    fills = []
    for du in (-0.22, 0.22):
        for dv in (-0.22, 0.22):
            d = 0.18
            q = lat.to_image([(u + du - d, v + dv - d), (u + du + d, v + dv - d),
                              (u + du + d, v + dv + d), (u + du - d, v + dv + d)])
            area, hit = _poly_counts(mask, q.astype(np.int32))
            fills.append(hit / area if area else 0.0)
    return min(fills) >= cfg.min_cell_fill


def occupied_cells(mask: np.ndarray, lat: Lattice, cfg: VisionConfig) -> list[tuple[int, int]]:
    """Cells (u, v) that are mostly tile in each of their four quadrants.
    Searches one cell beyond the clean tiles so odd-shaped tiles (the
    starter) are found, while a thin attached piece (the starter's base tab)
    covering only part of a cell is not mistaken for a tile. Then grows from
    the found cells to their neighbours, so a tile hanging two or more cells
    past the clean ones (when few tiles came out clean) is still found. The
    growth stops at a 5x5 castle's extent."""
    seen: set[tuple[int, int]] = set()
    cells: set[tuple[int, int]] = set()
    todo = [(u, v) for u in range(lat.u_range[0] - 1, lat.u_range[1] + 2)
            for v in range(lat.v_range[0] - 1, lat.v_range[1] + 2)]
    while todo:
        c = todo.pop()
        if c in seen:
            continue
        seen.add(c)
        if cells:
            us = [x[0] for x in cells] + [c[0]]
            vs = [x[1] for x in cells] + [c[1]]
            if max(us) - min(us) > 4 or max(vs) - min(vs) > 4:
                continue
        if _cell_filled(mask, lat, *c, cfg):
            cells.add(c)
            u, v = c
            todo += [(u + 1, v), (u - 1, v), (u, v + 1), (u, v - 1)]
    return sorted(cells)


def tile_quad(lat: Lattice, u: int, v: int, blobs: list[Blob], cfg: VisionConfig, mask: np.ndarray | None = None) -> np.ndarray:
    """Image corners of the tile in cell (u, v). Tiles are hand-placed, so
    when a clean blob sits in the cell its own corners beat the lattice's;
    otherwise (odd-shaped tiles) the lattice cell is nudged onto the tile."""
    quad = lat.cell_quad(u, v)
    centre = quad.mean(0)
    for b in blobs:
        if np.linalg.norm(b.center - centre) < lat.side * 0.3:
            box = cv2.boxPoints(cv2.minAreaRect(b.contour))
            # Match each lattice corner with the nearest box corner.
            quad = np.float32([box[np.argmin(np.linalg.norm(box - q, axis=1))] for q in quad])
            break
    else:
        if mask is not None:
            quad = _snap(quad, mask)
    c = quad.mean(0)
    return (c + (quad - c) * (1 - 2 * cfg.inset)).astype(np.float32)


def _snap(quad: np.ndarray, mask: np.ndarray, reach: float = 0.12, steps: int = 7) -> np.ndarray:
    """Shift a quad to where the tile edges are: the inner edge band should
    be tile and the band just outside should be gap. Scored per side so an
    attached piece (the starter's base) only spoils one side."""
    ex = (quad[1] - quad[0]) / 2  # half-side vectors
    ey = (quad[3] - quad[0]) / 2
    side = float(np.linalg.norm(ex) * 2)
    edge = cv2.Canny(mask, 50, 150)
    best, best_q = -1.0, quad
    for dx in np.linspace(-reach, reach, steps):
        for dy in np.linspace(-reach, reach, steps):
            q = quad + ex * 2 * dx + ey * 2 * dy
            area, hit = _poly_counts(edge, q.astype(np.int32), thickness=max(3, int(side * 0.03)))
            s = hit / max(area, 1)
            if s > best:
                best, best_q = s, q.astype(np.float32)
    return best_q


def rectify(img: np.ndarray, quad: np.ndarray, cfg: VisionConfig) -> np.ndarray:
    """Square crop of a tile quad, in lattice orientation (not yet castle-up)."""
    n = cfg.tile_px
    dst = np.float32([[0, 0], [n, 0], [n, n], [0, n]])
    M = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(img, M, (n, n), flags=cv2.INTER_AREA)
