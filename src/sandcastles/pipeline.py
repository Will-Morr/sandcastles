"""The photo -> Castle pipeline.

    image ─► segment tiles ─► fit lattice ─► find occupied cells
          ─► rectify each cell ─► find "up" ─► read each tile ─► Castle

Each stage lives in ``sandcastles.vision`` and takes a ``VisionConfig``;
``CastleReader`` just wires them up and keeps intermediate results for
debugging and correction.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import tiledb
from .model import Castle, Tile

# Bump when readings can change (vision code, config defaults or scoring rules),
# and note it in the README's changelog. Shown on the website and saved with votes.
PIPELINE_VERSION = "0.8.1"
from .scoring import Score, score
from .vision import lattice as L
from .vision.config import VisionConfig
from .vision.features import TileReader, TileReading
from .vision.orient import UPS, find_up, to_castle
from .vision.tilenum import read_number

log = logging.getLogger(__name__)

CONTENT_FIELDS = ("sky", "lo", "hi", "stars", "shells", "shovels", "buckets", "birds")

# Why a tile was (or wasn't) identified; see CastleReader._identify. Stable strings:
# saved with every upload and vote, and counted in logs.
WHY_AGREE = "number+look"  # printed number and appearance name the same tile
WHY_CLEAR = "clear number"  # number read clearly; appearance not sure enough to object
WHY_VETO = "look overruled number"  # a near-certain appearance beat a clear number
WHY_LOOK_NONE = "look, no number"  # no number could be read; clear appearance match
WHY_LOOK_WEAK = "look, weak number"  # number read only weakly; clear appearance match
WHY_CONTENTS = "look+contents"  # close looks; only one has the windows and sky the vision saw
WHY_NONE = "unidentified"  # neither number nor appearance was convincing
WHY_DUP = "duplicate number"  # another tile claimed the same number and looked more like it
WHY_STARTER = "starter"  # the door tile: fixed contents, no number


@dataclass
class CellResult:
    lattice: tuple[int, int]
    row: int
    col: int
    quad: np.ndarray  # image-space corners (working resolution)
    image: np.ndarray  # upright rectified tile
    reading: TileReading
    number: int | None = None  # printed number as read (None if unreadable)
    number_dist: float = float("inf")
    look: tiledb.Match | None = None  # closest-looking known tile
    tile_id: int | None = None  # identified tile (number and look agree, or a sure number)
    source: str = "vision"  # "table" when the contents came from the known-tile table
    why: str = WHY_NONE  # how it was identified (WHY_* above)
    vision: Tile | None = None  # what the vision read, before any table replacement
    disagree: list[str] = field(default_factory=list)  # fields where vision != table

    def describe(self) -> str:
        """One line for logs: position, decision, evidence, and vision/table disagreement."""
        num = "-" if self.number is None else f"{self.number} d{self.number_dist:.2f}"
        look = "-" if self.look is None else f"{self.look.number} s{self.look.similarity:.2f} m{self.look.margin:.2f}"
        tid = "?" if self.tile_id is None else f"#{self.tile_id}"
        line = f"r{self.row}c{self.col} {tid:>4} {self.why:<21} number {num:<9} look {look:<17} {self.source}"
        if self.disagree:
            line += "  vision differs: " + ", ".join(self.disagree)
        return line


@dataclass
class PipelineResult:
    castle: Castle
    score: Score
    cells: list[CellResult]
    image: np.ndarray  # working-resolution input
    up: tuple[int, int]
    info: dict = field(default_factory=dict)
    # Intermediate stages, kept only when read(..., debug=True): tile mask,
    # clean square blobs, fitted lattice, occupied cells and their corners.
    debug: dict | None = field(default=None, repr=False)

    def to_dict(self) -> dict:
        """Everything the pipeline decided, JSON-ready: score breakdown, castle,
        and per tile its position, corners, reading and detection boxes."""
        s = self.score
        return _plain({
            "pipeline_version": PIPELINE_VERSION,
            "total": s.total,
            "parts": s.parts,
            "counts": s.counts,
            "window_rows": [{"row": w.row, "half": w.half, "count": w.count, "points": w.points} for w in s.window_rows],
            "star_pairs": [{"color": p.color, "a": p.a, "b": p.b} for p in s.star_pairs],
            "castle": self.castle.to_dict(),
            "up": self.up,
            "work_size": self.image.shape[:2][::-1],  # (w, h) the quads refer to
            "info": self.info,
            "tiles": [{
                "row": c.row, "col": c.col, "lattice": c.lattice,
                "quad": np.round(c.quad, 1).tolist(),
                "sky": c.reading.sky, "sky_frac": round(float(c.reading.sky_frac), 3),
                "lo": c.reading.lo, "hi": c.reading.hi, "slots": c.reading.slots,
                "stars": c.reading.stars, "shells": c.reading.shells, "shovels": c.reading.shovels,
                "buckets": c.reading.buckets, "birds": c.reading.birds,
                "detections": [{"label": d.label, "box": d.box, "score": round(float(d.score), 3)}
                               for d in c.reading.detections],
                "number_read": c.number, "number_dist": None if c.number is None else c.number_dist,
                "look": None if c.look is None else {"number": c.look.number, "similarity": c.look.similarity,
                                                     "margin": c.look.margin},
                "tile_id": c.tile_id, "source": c.source, "why": c.why,
                "vision": None if c.vision is None else c.vision.to_dict(), "disagree": c.disagree,
            } for c in self.cells],
        })


def _plain(x):
    """Numpy scalars/arrays and tuples -> plain JSON types."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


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

    def read(self, image, debug: bool = False) -> PipelineResult:
        cfg = self.cfg
        t0 = time.perf_counter()
        timing: dict[str, float] = {}

        def lap(name: str, since: list[float] = [t0]) -> None:  # noqa: B006 - a tiny stopwatch
            now = time.perf_counter()
            timing[name] = round((now - since[0]) * 1000, 1)
            since[0] = now

        img = load_image(image)
        # Normalise resolution so pixel-sized filters behave the same on any photo.
        scale = cfg.work_size / max(img.shape[:2])
        if abs(scale - 1) > 0.05:
            interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=interp)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lap("load")

        mask = L.tile_mask(hsv, cfg)
        blobs = L.square_blobs(mask, cfg)
        lap("mask")
        try:
            lat = L.fit_lattice(blobs)
        except ValueError as e:
            log.info("no castle: %s (%d clean tile blobs)", e, len(blobs))
            raise
        cells = L.occupied_cells(mask, lat, cfg)
        quads = {c: L.tile_quad(lat, *c, blobs, cfg, mask) for c in cells}
        crops = {c: L.rectify(img, quads[c], cfg) for c in cells}
        lap("grid")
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
            rd = self.tile_reader.read(upright, debug=debug)
            castle[row, col] = Tile(
                sky=rd.sky, lo=rd.lo, hi=rd.hi, stars=rd.stars,
                shells=rd.shells, shovels=rd.shovels, buckets=rd.buckets, birds=rd.birds,
            )
            results.append(CellResult(c, row, col, quads[c], upright, rd, vision=castle[row, col]))
        lap("read_tiles")

        if cfg.use_tile_table:
            self._identify(img, k, results, castle)
        lap("identify")
        _mark_starter(castle)
        if cfg.use_tile_table:
            starter = tiledb.starter()
            for cr in results:
                t = castle[cr.row, cr.col]
                if t is not None and t.starter and starter is not None:
                    castle[cr.row, cr.col] = starter  # one starter tile per game, always the same
                    cr.source, cr.why = "table", WHY_STARTER
                    cr.disagree = _diff(cr.vision, starter)
        timing["total"] = round((time.perf_counter() - t0) * 1000, 1)
        info = {"tiles_found": len(results), "clean_blobs": len(blobs), "tile_px": round(lat.side), **orient_info,
                "identified": dict(Counter(cr.why for cr in results)),
                "from_table": sum(cr.source == "table" for cr in results),
                "vision_disagrees": sum(bool(cr.disagree) for cr in results),
                "timing_ms": timing}
        dbg = None
        if debug:
            dbg = {"mask": mask, "blobs": blobs, "lattice": lat, "cells": cells, "quads": quads}
        res = PipelineResult(castle, score(castle), results, img, up, info, dbg)
        _log_result(res)
        return res


    def _identify(self, img: np.ndarray, k: int, results: list[CellResult], castle: Castle) -> None:
        """Identify tiles by printed number and appearance; known tiles take their
        contents from the table (see ``tiledb``)."""
        cfg = self.cfg
        for cr in results:
            tn = read_number(img, cr.quad, k, max_dist=cfg.tile_number_max_dist)
            cr.number, cr.number_dist = tn.value, tn.dist
            cr.look = tiledb.match(cr.image)
            # The printed number is the strong prior: it decides when the look agrees or
            # it is read clearly. The look decides when no number could be read, or only
            # weakly (covered, blurred, sideways), and the look is a clear, well-separated
            # match. It overrules a clear number only when it is near-certain: a clear
            # "88" that was really 83 was seen once in 290 clear reads. (Also accepting
            # merely clear numbers that name a known tile was tried: misreads then land on
            # other known tiles, and unseen-castle error went up by half.)
            look_sure = (cr.look.similarity >= cfg.look_veto_min_similarity
                         and cr.look.margin >= cfg.look_veto_min_margin)
            look_ok = (cr.look.similarity >= cfg.look_only_min_similarity
                       and cr.look.margin >= cfg.look_only_min_margin)
            clear = tn.value is not None and tn.dist <= cfg.tile_number_sure_dist
            if tn.value is not None and tn.value == cr.look.number:
                cr.tile_id, cr.why = tn.value, WHY_AGREE
            elif clear and not look_sure:
                cr.tile_id, cr.why = tn.value, WHY_CLEAR
            elif look_ok:
                cr.tile_id = cr.look.number
                cr.why = WHY_VETO if clear else WHY_LOOK_NONE if tn.value is None else WHY_LOOK_WEAK
            elif not clear and (tid := _by_contents(cr, cfg)) is not None:
                cr.tile_id, cr.why = tid, WHY_CONTENTS
        # Two tiles can't share a number. If exactly one of them also looks like that
        # tile, keep it; otherwise trust none of them.
        claims: dict[int, list] = {}
        for cr in results:
            if cr.tile_id is not None:
                claims.setdefault(cr.tile_id, []).append(cr)
        for tid, crs in claims.items():
            if len(crs) > 1:
                agree = [cr for cr in crs if cr.look is not None and cr.look.number == tid]
                for cr in crs:
                    if len(agree) != 1 or cr is not agree[0]:
                        cr.tile_id, cr.why = None, WHY_DUP
        for cr in results:
            if cr.tile_id is None:
                continue
            known = tiledb.lookup(cr.tile_id)
            if known is not None:
                # Trusted over the vision, even on sky: sky tiles mostly covered by a
                # sandcastle or pyramid read as sand.
                castle[cr.row, cr.col] = known
                cr.source = "table"
                cr.disagree = _diff(cr.vision, known)
            else:
                castle[cr.row, cr.col].number = cr.tile_id


def _by_contents(cr: CellResult, cfg: VisionConfig) -> int | None:
    """Break a close appearance call with the vision's own reading: among the known
    tiles that look nearly as alike as the best, if exactly one has the sky and the
    window counts the vision saw, it's that one (e.g. cloudy sky tile 6, no windows,
    against cloudy sky tile 29 with three)."""
    if cr.look is None or not cr.look.ranked or cr.look.similarity < cfg.contents_min_similarity:
        return None
    v = cr.vision
    close = [n for n, sim in cr.look.ranked if cr.look.similarity - sim <= cfg.contents_close]
    fits = []
    for n in close:
        t = tiledb.lookup(n)
        if t is not None and (t.sky, t.lo, t.hi) == (v.sky, v.lo, v.hi):
            fits.append(n)
    return fits[0] if len(fits) == 1 and len(close) > 1 else None


def _diff(vision: Tile | None, table: Tile) -> list[str]:
    """Content fields where the vision's reading differs from the table, e.g. 'lo 3>4'
    (vision 3, table 4) or 'stars yellow>none'. A wrong identification or a vision bug shows up here."""
    if vision is None:
        return []
    out = []
    for f in CONTENT_FIELDS:
        a, b = getattr(vision, f), getattr(table, f)
        if f == "stars":
            a, b = "+".join(sorted(a)) or "none", "+".join(sorted(b)) or "none"
        if a != b:
            out.append(f"{f} {a}>{b}")
    return out


def _log_result(res: PipelineResult) -> None:
    i = res.info
    t = i["timing_ms"]
    log.info("read %d tiles (%d from table, %d where vision differs), total %d, up %s, %.0f ms "
             "[mask %.0f, grid %.0f, orient+read %.0f, identify %.0f]; identified: %s",
             i["tiles_found"], i["from_table"], i["vision_disagrees"], res.score.total, res.up, t["total"],
             t.get("mask", 0), t.get("grid", 0), t.get("read_tiles", 0), t.get("identify", 0),
             ", ".join(f"{k} {v}" for k, v in sorted(i["identified"].items())))
    if log.isEnabledFor(logging.DEBUG):
        for cr in sorted(res.cells, key=lambda c: (-c.row, c.col)):
            log.debug("  %s", cr.describe())


def _mark_starter(castle: Castle) -> None:
    """The starter tile is bottom-centre of a full-width castle; otherwise unknown."""
    cols = [c for r, c, _ in castle.tiles() if r == 0]
    if cols and max(cols) - min(cols) == 4 and castle[0, min(cols) + 2] is not None:
        castle[0, min(cols) + 2].starter = True
