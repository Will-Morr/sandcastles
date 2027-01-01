"""The table of known tiles: printed number -> contents, plus how each looks.

Every physical tile is the same in every game, so once a tile's contents are
known (from hand-labelled photos), identifying the tile gives its contents
exactly. Two independent ways to identify a tile:

* its printed number (``vision.tilenum``), and
* its whole appearance: the upright tile, borders trimmed, shrunk to 48x48,
  each colour channel normalised, compared by cosine similarity against
  reference views of known tiles.

``data/tiles.json`` and ``data/tile_refs.npz`` are built from the labelled
photos by ``tools/build_tile_db.py``. Each entry and reference records which
castle it came from, so evaluation can leave a whole castle out
(``HOLDOUT``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from importlib.resources import files

import cv2
import numpy as np

from .model import Tile

REF_PX = 48
TRIM = 0.08  # fraction trimmed off each edge: tile borders and neighbours' edges
HOLDOUT: set[str] = set()  # castle ids to leave out (honest evaluation)


def appearance(tile: np.ndarray) -> np.ndarray:
    """Appearance vector of an upright rectified tile (unit length)."""
    n = tile.shape[0]
    t = int(TRIM * n)
    small = cv2.resize(tile[t : n - t, t : n - t], (REF_PX, REF_PX), interpolation=cv2.INTER_AREA).astype(np.float32)
    small = (small - small.mean((0, 1))) / (small.std((0, 1)) + 1e-6)
    v = small.ravel()
    return v / (np.linalg.norm(v) + 1e-6)


@cache
def _table() -> dict[int, dict]:
    return {int(k): v for k, v in _table_raw()["tiles"].items()}


@cache
def _refs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with files("sandcastles.data").joinpath("tile_refs.npz").open("rb") as f:
        d = np.load(f)
        return d["X"].astype(np.float32), d["number"].astype(np.int32), d["castle"]


def lookup(number: int) -> Tile | None:
    """Known contents of tile ``number``, or None (unknown, or only known from held-out castles)."""
    e = _table().get(number)
    if e is None or not (set(e["castles"]) - HOLDOUT):
        return None
    return Tile.from_dict({**e["tile"], "number": number})


def starter() -> Tile | None:
    """The starting tile's contents (unnumbered, the same in every game)."""
    e = _table_raw().get("starter")
    if e is None or not (set(e["castles"]) - HOLDOUT):
        return None
    return Tile.from_dict({**e["tile"], "starter": True})


@cache
def _table_raw() -> dict:
    return json.loads(files("sandcastles.data").joinpath("tiles.json").read_text())


@dataclass
class Match:
    number: int | None
    similarity: float
    margin: float  # lead over the best different tile
    ranked: tuple = ()  # ((number, similarity), ...) best first, a few runners-up included


def match(tile: np.ndarray) -> Match:
    X, num, castle = _refs()
    if HOLDOUT:
        keep = ~np.isin(castle, list(HOLDOUT))
        X, num = X[keep], num[keep]
    if not len(num):
        return Match(None, 0.0, 0.0)
    sim = X @ appearance(tile)
    best = {}
    for s, n in zip(sim.tolist(), num.tolist(), strict=True):
        if s > best.get(n, -2):
            best[n] = s
    ranked = sorted(best.items(), key=lambda kv: -kv[1])
    top, s1 = ranked[0]
    s2 = ranked[1][1] if len(ranked) > 1 else -1.0
    return Match(top, round(s1, 4), round(s1 - s2, 4), tuple((n, round(v, 4)) for n, v in ranked[:5]))
