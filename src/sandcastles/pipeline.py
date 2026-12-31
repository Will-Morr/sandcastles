"""The photo -> Castle pipeline.

    image ─► segment tiles ─► fit lattice ─► find occupied cells
          ─► rectify each cell ─► find "up" ─► read each tile ─► Castle

Each stage lives in ``sandcastles.vision`` and takes a ``VisionConfig``;
``CastleReader`` just wires them up and keeps intermediate results for
debugging and correction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .model import Castle, Tile
from .scoring import Score, score
from .vision import lattice as L
from .vision.config import VisionConfig
from .vision.features import TileReader, TileReading
from .vision.orient import UPS, find_up, to_castle


@dataclass
class CellResult:
    lattice: tuple[int, int]
    row: int
    col: int
    quad: np.ndarray  # image-space corners (working resolution)
    image: np.ndarray  # upright rectified tile
    reading: TileReading


@dataclass
class PipelineResult:
    castle: Castle
    score: Score
    cells: list[CellResult]
    image: np.ndarray  # working-resolution input
    up: tuple[int, int]
    info: dict = field(default_factory=dict)


def load_image(image) -> np.ndarray:
    if isinstance(image, (str, Path)):
        img = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(image)
        return img
    return image


class CastleReader:
    def __init__(self, config: VisionConfig | None = None):
        self.cfg = config or VisionConfig()
        self.tile_reader = TileReader(self.cfg)

    def read(self, image) -> PipelineResult:
        cfg = self.cfg
        img = load_image(image)
        # Normalise resolution so pixel-sized filters behave the same on any photo.
        scale = cfg.work_size / max(img.shape[:2])
        if abs(scale - 1) > 0.05:
            interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=interp)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        mask = L.tile_mask(hsv, cfg)
        blobs = L.square_blobs(mask, cfg)
        lat = L.fit_lattice(blobs)
        cells = L.occupied_cells(mask, lat, cfg)

        quads = {c: L.tile_quad(lat, *c, blobs, cfg, mask) for c in cells}
        crops = {c: L.rectify(img, quads[c], cfg) for c in cells}
        up, orient_info = find_up(cells, crops, cfg)
        k = UPS[up]
        rc = to_castle(cells, up)

        castle = Castle()
        results = []
        for c in cells:
            row, col = rc[c]
            if row > 4 or col > 4:
                continue  # outside a legal castle: stray detection
            upright = np.ascontiguousarray(np.rot90(crops[c], k))
            rd = self.tile_reader.read(upright)
            castle[row, col] = Tile(
                sky=rd.sky, lo=rd.lo, hi=rd.hi, stars=rd.stars,
                shells=rd.shells, shovels=rd.shovels, buckets=rd.buckets, birds=rd.birds,
            )
            results.append(CellResult(c, row, col, quads[c], upright, rd))

        _mark_starter(castle)
        info = {"tiles_found": len(results), "clean_blobs": len(blobs), "tile_px": round(lat.side), **orient_info}
        return PipelineResult(castle, score(castle), results, img, up, info)


def _mark_starter(castle: Castle) -> None:
    """The starter tile is bottom-centre of a full-width castle; otherwise unknown."""
    cols = [c for r, c, _ in castle.tiles() if r == 0]
    if cols and max(cols) - min(cols) == 4 and castle[0, min(cols) + 2] is not None:
        castle[0, min(cols) + 2].starter = True
