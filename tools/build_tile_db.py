"""Rebuild the table of known tiles from the labelled photos and vote labels:

* src/sandcastles/data/tiles.json: tile number -> contents, with the castles
  each was labelled in. Stops if two labels of one number disagree.
* src/sandcastles/data/tile_refs.npz: one appearance vector per labelled tile
  per photo (photos whose tiles don't line up with their labels are skipped).

Live-vote labels live in labels/votes/<vote id>.json, without their photos
(those stay private on the server). Their tile contents always go into the
table. Their appearance references are added only when SANDCASTLES_VOTES_DIR
points at a local copy of the votes (<id>/photo.jpg).

A castle's id is its label file's "castle" field, else the label file's name.

    uv run python tools/build_tile_db.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from sandcastles.cli import labelled_photos, labelled_votes
from sandcastles.model import Castle
from sandcastles.pipeline import CastleReader
from sandcastles.tiledb import appearance

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "src/sandcastles/data"
MAX_REFS = 2  # reference views kept per tile per castle (different photos of one castle add little)
CONTENT = ("sky", "lo", "hi", "stars", "shells", "shovels", "buckets", "birds")


def castle_id(label: Path) -> str:
    return json.loads(label.read_text()).get("castle", label.stem)


def main() -> int:
    pairs = labelled_photos(ROOT / "tests/fixtures") + labelled_photos(ROOT / "tests/fixtures/multiview")
    vote_labels = sorted((ROOT / "labels/votes").glob("*.json"))
    votes_dir = os.environ.get("SANDCASTLES_VOTES_DIR")
    if votes_dir:  # a local copy of the live votes: <id>/photo.jpg
        pairs += labelled_votes(ROOT / "labels/votes", votes_dir)
    table: dict[int, dict] = {}
    starter: dict | None = None
    for label in sorted({lab for _, lab in pairs} | set(vote_labels)):
        cid = castle_id(label)
        for r, c, t in Castle.load(label).tiles():
            if t.starter:
                d = t.to_dict()
                tile = {k: d[k] for k in CONTENT if k in d}
                if starter is None:
                    starter = {"tile": tile, "castles": []}
                if starter["tile"] != tile:
                    print(f"CONFLICT starter: {starter['tile']} vs {tile} ({label.name})")
                    return 1
                if cid not in starter["castles"]:
                    starter["castles"].append(cid)
                continue
            if t.number is None:
                continue
            d = t.to_dict()
            tile = {k: d[k] for k in CONTENT if k in d}
            if "stars" in tile:
                tile["stars"] = sorted(tile["stars"])
            e = table.setdefault(t.number, {"tile": tile, "castles": []})
            if e["tile"] != tile:
                print(f"CONFLICT tile {t.number}: {e['tile']} vs {tile} ({label.name} r{r}c{c})")
                return 1
            if cid not in e["castles"]:
                e["castles"].append(cid)
    DATA.joinpath("tiles.json").write_text(json.dumps(
        {"note": "Known tile contents by printed number, from hand-labelled photos. "
                 "Rebuilt by tools/build_tile_db.py; sky tiles' windows are in lo.",
         "starter": starter,
         "tiles": {str(k): table[k] for k in sorted(table)}}, indent=1) + "\n")

    reader = CastleReader()
    X, num, cas = [], [], []
    seen: dict[tuple[int, str], int] = {}
    for photo, label in pairs:
        res = reader.read(photo)
        want = {(r, c): t for r, c, t in Castle.load(label).tiles()}
        found = {(c.row, c.col) for c in res.cells}
        if len(found & want.keys()) < 0.9 * len(want) or len(found - want.keys()) > 1:
            print(f"skipping {photo.name}: its tiles don't line up with {label.name}")
            continue
        for cell in res.cells:
            t = want.get((cell.row, cell.col))
            if t is not None and t.number is not None:
                if seen.get((t.number, castle_id(label)), 0) >= MAX_REFS:
                    continue
                seen[(t.number, castle_id(label))] = seen.get((t.number, castle_id(label)), 0) + 1
                X.append(appearance(cell.image))
                num.append(t.number)
                cas.append(castle_id(label))
    np.savez_compressed(DATA / "tile_refs.npz", X=np.array(X, np.float16), number=np.array(num, np.int16),
                        castle=np.array(cas))
    print(f"{len(table)} known tiles, {len(num)} reference views")
    return 0


if __name__ == "__main__":
    sys.exit(main())
