"""Rebuild src/sandcastles/vision/digits.npz, the tile-number glyph examples,
from every labelled photo whose labels carry tile ``number``s.

Each tile's number strip is split into glyphs; when the glyph count matches
the labelled number's digits, each glyph becomes an example of its digit.
Photos whose tiles don't line up with their labels are skipped. Then reports
leave-one-photo-out accuracy against confidence cut-off, to pick
``tile_number_max_dist``.

    uv run python tools/train_tile_numbers.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from sandcastles.cli import labelled_photos, labelled_votes, photo_id
from sandcastles.model import Castle
from sandcastles.pipeline import CastleReader
from sandcastles.vision import tilenum
from sandcastles.vision.orient import UPS

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "src/sandcastles/vision/digits.npz"


def main() -> int:
    reader = CastleReader()
    X, y, src, strips = [], [], [], []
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
            if t is None or t.number is None:
                continue
            s = tilenum.strip(res.image, cell.quad, UPS[res.up])
            strips.append((photo_id(photo), t.number, s))
            gs = tilenum.glyphs(s)
            if len(gs) == len(str(t.number)):
                for g, ch in zip(gs, str(t.number), strict=True):
                    X.append(tilenum.glyph_feature(g))
                    y.append(int(ch))
                    src.append(photo_id(photo))
    np.savez_compressed(OUT, X=np.array(X, np.float16), y=np.array(y, np.int8), src=np.array(src))
    tilenum._all_examples.cache_clear()
    print(f"wrote {OUT.relative_to(ROOT)}: {len(y)} glyphs from {len(strips)} tiles")

    # Leave-one-photo-out: how often is a reading right, and how many tiles get one, per cut-off.
    results = []
    for stem, number, s in strips:
        tilenum.HOLDOUT.clear()
        tilenum.HOLDOUT.add(stem)
        gs = tilenum.glyphs(s)
        if not gs:
            results.append((None, float("inf"), number))
            continue
        digits = [tilenum.classify_glyph(g) for g in gs]
        results.append((int("".join(str(v) for v, _ in digits)), max(d for _, d in digits), number))
    tilenum.HOLDOUT.clear()
    print("cut-off  read  right  wrong")
    for cut in (2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 99):
        read = [(v, n) for v, d, n in results if v is not None and d <= cut]
        right = sum(v == n for v, n in read)
        print(f"{cut:7.1f}  {len(read):4d}  {right:5d}  {len(read) - right:5d}   of {len(results)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
