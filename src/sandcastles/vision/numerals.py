"""Item numerals: every shell, shovel and bucket carries its point value as a
big white numeral (1, 2, 3). Reading the numeral identifies the item whatever
colour its print is (buckets and shells come in several), so items are found
by their numerals rather than by colour.

Candidates are connected components of the tile's numeral-white mask. Each is
described by its shape (mask scaled into a fixed square, plus aspect ratio)
and classified by nearest neighbours against labelled examples from the test
photos (``numerals.npz``; rebuild with ``tools/train_numerals.py``). Label 0
is "not a numeral": starfish centres and outlines, glare on windows, the
shovel handle's loop.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import cache
from importlib.resources import files

import cv2
import numpy as np

from .config import VisionConfig

SIZE = 20
ITEMS = {1: "shell", 2: "shovel", 3: "bucket"}


@dataclass
class Numeral:
    value: int  # 0 = not a numeral, else 1/2/3
    box: tuple[int, int, int, int]
    dist: float  # distance to the nearest example of the winning class
    mask: np.ndarray


def shape_feature(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    s = max(h, w)
    sq = np.zeros((s, s), np.uint8)
    sq[(s - h) // 2 : (s - h) // 2 + h, (s - w) // 2 : (s - w) // 2 + w] = mask
    f = cv2.resize(sq, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() / 255
    return np.concatenate([f, [2 * np.log(w / h)]]).astype(np.float32)


def candidates(white: np.ndarray, cfg: VisionConfig) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
    """Numeral-sized white components, minus the small tile number printed at the bottom."""
    n = white.shape[0]
    k = max(3, int(n * cfg.numeral_close))
    w = cv2.morphologyEx(white, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    count, lbl, stats, _ = cv2.connectedComponentsWithStats(w)
    out = []
    for i in range(1, count):
        x, y, bw, bh, a = stats[i]
        if not (cfg.numeral_min_area * n * n <= a <= cfg.numeral_max_area * n * n) or y > cfg.tile_number_y * n:
            continue
        out.append(((lbl[y : y + bh, x : x + bw] == i).astype(np.uint8) * 255, (int(x), int(y), int(bw), int(bh))))
    return out


# Photos whose own examples to leave out (``sandcastles eval --holdout``), so
# accuracy on the labelled photos isn't inflated by reading their own numerals.
HOLDOUT: set[str] = set()


@cache
def _all_examples() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with files("sandcastles.vision").joinpath("numerals.npz").open("rb") as f:
        d = np.load(f)
        return d["X"].astype(np.float32), d["y"].astype(np.int8), d["src"]


def _examples() -> tuple[np.ndarray, np.ndarray]:
    X, y, src = _all_examples()
    if HOLDOUT:
        keep = ~np.isin(src, list(HOLDOUT))
        return X[keep], y[keep]
    return X, y


def classify(mask: np.ndarray, cfg: VisionConfig) -> tuple[int, float]:
    """(value, distance): distance-weighted vote of the k nearest examples."""
    X, y = _examples()
    dist = np.linalg.norm(X - shape_feature(mask), axis=1)
    nn = np.argsort(dist)[: cfg.numeral_k]
    votes: Counter = Counter()
    for j in nn:
        votes[int(y[j])] += 1 / (dist[j] + 1)
    value = votes.most_common(1)[0][0]
    best = float(min(dist[j] for j in nn if y[j] == value))
    if best > cfg.numeral_max_dist:
        value = 0  # unlike anything seen
    return value, best


def read_numerals(white: np.ndarray, cfg: VisionConfig) -> list[Numeral]:
    out = []
    for m, box in candidates(white, cfg):
        v, d = classify(m, cfg)
        out.append(Numeral(v, box, round(d, 2), m))
    return out
