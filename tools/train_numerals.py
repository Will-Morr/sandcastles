"""Rebuild src/sandcastles/vision/numerals.npz, the item-numeral examples.

For every labelled photo (tests/fixtures and tests/fixtures/multiview), read
the tiles, collect numeral candidates, and label them: each tile's labels say
how many 1s (shells), 2s (shovels) and 3s (buckets) it holds, and the current
examples rank which candidates those are (greedy, closest first); every other
candidate is 0, "not a numeral". Photos whose tiles don't line up with their
labels (the grid was misread) are skipped. Run after adding labelled photos:

    uv run python tools/train_numerals.py            # rebuild
    uv run python tools/train_numerals.py --check    # leave-one-photo-out accuracy only
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from sandcastles.cli import labelled_photos, labelled_votes, photo_id
from sandcastles.model import Castle
from sandcastles.pipeline import CastleReader
from sandcastles.vision import numerals
from sandcastles.vision.features import normalize_brightness

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "src/sandcastles/vision/numerals.npz"


def class_dists(X: np.ndarray, y: np.ndarray, f: np.ndarray) -> dict[int, float]:
    d = np.linalg.norm(X - f, axis=1)
    return {v: float(d[y == v].min()) if (y == v).any() else 1e9 for v in (0, 1, 2, 3)}


def collect() -> tuple[list, list, list]:
    reader = CastleReader()
    cfg = reader.cfg
    X0, y0, _ = numerals._all_examples()
    feats, labels, srcs = [], [], []
    pairs = labelled_photos(ROOT / "tests/fixtures") + labelled_photos(ROOT / "tests/fixtures/multiview")
    if os.environ.get("SANDCASTLES_VOTES_DIR"):  # local copy of the live votes, labelled in labels/votes
        pairs += labelled_votes(ROOT / "labels/votes", os.environ["SANDCASTLES_VOTES_DIR"])
    for photo, label in pairs:
        res = reader.read(photo)
        want = {(r, c): t for r, c, t in Castle.load(label).tiles()}
        found = {(c.row, c.col) for c in res.cells}
        if len(found & want.keys()) < 0.9 * len(want) or len(found - want.keys()) > 1:
            print(f"skipping {photo.name}: its tiles don't line up with {label.name}")
            continue
        for cell in res.cells:
            t = want.get((cell.row, cell.col))
            if t is None:
                continue
            hsv = normalize_brightness(cv2.cvtColor(cell.image, cv2.COLOR_BGR2HSV), cfg)
            cands = [numerals.shape_feature(m) for m, _ in numerals.candidates(reader.tile_reader._white(hsv), cfg)]
            lab = [0] * len(cands)
            need = Counter({1: t.shells, 2: t.shovels, 3: t.buckets})
            dists = [class_dists(X0, y0, f) for f in cands]
            # Greedy: the candidate that most looks like a needed digit (relative to "not a numeral") first.
            options = sorted((d[v] - d[0], i, v) for i, d in enumerate(dists) for v in (1, 2, 3) if need[v])
            for _, i, v in options:
                if need[v] and not lab[i]:
                    lab[i] = v
                    need[v] -= 1
            feats += cands
            labels += lab
            srcs += [photo_id(photo)] * len(cands)
    return feats, labels, srcs


def lopo(X: np.ndarray, y: np.ndarray, src: np.ndarray, k: int = 3) -> float:
    ok = 0
    for i in range(len(y)):
        keep = src != src[i]
        d = np.linalg.norm(X[keep] - X[i], axis=1)
        votes: Counter = Counter()
        for j in np.argsort(d)[:k]:
            votes[int(y[keep][j])] += 1 / (d[j] + 1)
        ok += votes.most_common(1)[0][0] == y[i]
    return ok / len(y)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="report accuracy of the current examples only")
    a = ap.parse_args()
    if a.check:
        X, y, src = numerals._all_examples()
    else:
        f, lab, s = collect()
        X, y, src = np.array(f, np.float32), np.array(lab, np.int8), np.array(s)
    print(f"{len(y)} examples {dict(sorted(Counter(y.tolist()).items()))}, "
          f"leave-one-photo-out accuracy {lopo(X, y, src):.1%}")
    if not a.check:
        np.savez_compressed(OUT, X=X.astype(np.float16), y=y, src=src)
        print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
