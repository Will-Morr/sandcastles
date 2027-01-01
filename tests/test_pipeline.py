"""End-to-end: photo in, castle and score out, checked against hand labels."""

from pathlib import Path

import pytest

from sandcastles import Castle, score
from sandcastles.cli import main
from sandcastles.pipeline import CastleReader

FIX = Path(__file__).parent / "fixtures"
CASES = [
    "castle_01",
    "castle_02",
    # Live "bad" vote: 3 known misses (golden shell, 2 birds on sloped sky tiles).
    "castle_03",  # exact only with the known-tile table: its own tiles are in it (see the holdout ratchet)
    "castle_04",  # live "bad" vote: pale windows, bluish numerals; fixed
]
FIELDS = ["sky", "lo", "hi", "stars", "shells", "shovels", "buckets", "birds"]


@pytest.fixture(scope="module", params=CASES)
def case(request):
    name = request.param
    return name, CastleReader().read(FIX / f"{name}.jpg"), Castle.load(FIX / f"{name}.json")


def test_every_tile_matches_labels(case):
    name, res, truth = case
    got = {(r, c): t for r, c, t in res.castle.tiles()}
    want = {(r, c): t for r, c, t in truth.tiles()}
    assert got.keys() == want.keys(), f"{name}: tile positions differ"
    errors = []
    for rc, t in want.items():
        for f in FIELDS:
            a, b = getattr(got[rc], f), getattr(t, f)
            if f == "stars":
                a, b = sorted(a), sorted(b)
            if a != b:
                errors.append(f"{rc} {f}: read {a}, expected {b}")
    assert not errors, f"{name}:\n" + "\n".join(errors)


def test_score_matches_labels(case):
    _, res, truth = case
    assert res.score.parts == score(truth).parts


def test_cli_writes_review_and_json(tmp_path, capsys):
    out, js = tmp_path / "review.png", tmp_path / "castle.json"
    assert main(["score", str(FIX / "castle_02.jpg"), "-o", str(out), "--json", str(js)]) == 0
    assert out.stat().st_size > 10_000
    assert "TOTAL      50" in capsys.readouterr().out
    assert main(["rescore", str(js)]) == 0
    assert "TOTAL      50" in capsys.readouterr().out


MULTI = Path(__file__).parent / "fixtures" / "multiview"


def test_multiview_ratchet():
    """Several photos of the same three castles from different angles should all
    score the same. Each castle is left out of everything learned (numeral and
    digit examples, known-tile table), so this measures unseen castles. It only
    guards against going backwards: tighten the limits as the reader improves."""
    from sandcastles import tiledb
    from sandcastles.cli import castle_id, labelled_photos
    from sandcastles.vision import numerals, tilenum

    MIN_EXACT, MAX_ERROR = 10, 15  # exact totals; summed |read - true| over all 14 photos
    pairs = labelled_photos(MULTI) + labelled_photos(FIX)
    photos_of: dict[str, set[str]] = {}
    for photo, label in pairs:
        photos_of.setdefault(castle_id(label), set()).add(photo.stem)
    reader = CastleReader()
    exact = error = 0
    try:
        for photo, label in labelled_photos(MULTI):
            cid = castle_id(label)
            for h in (numerals.HOLDOUT, tilenum.HOLDOUT, tiledb.HOLDOUT):
                h.clear()
            numerals.HOLDOUT.update(photos_of[cid])
            tilenum.HOLDOUT.update(photos_of[cid])
            tiledb.HOLDOUT.add(cid)
            diff = abs(reader.read(photo).score.total - score(Castle.load(label)).total)
            exact += diff == 0
            error += diff
    finally:
        for h in (numerals.HOLDOUT, tilenum.HOLDOUT, tiledb.HOLDOUT):
            h.clear()
    assert exact >= MIN_EXACT and error <= MAX_ERROR, (exact, error)


def test_tile_numbers_read_on_fixture():
    from sandcastles.vision import tilenum

    res = CastleReader().read(FIX / "castle_01.jpg")
    want = {(r, c): t.number for r, c, t in Castle.load(FIX / "castle_01.json").tiles() if t.number}
    tilenum.HOLDOUT.add("castle_01")  # don't read its own glyph examples
    try:
        from sandcastles.vision.orient import UPS

        got = {(c.row, c.col): tilenum.read_number(res.image, c.quad, UPS[res.up]).value for c in res.cells}
    finally:
        tilenum.HOLDOUT.clear()
    right = sum(got.get(rc) == n for rc, n in want.items())
    assert right >= len(want) - 1


def test_known_tile_table_is_consistent():
    from sandcastles import tiledb

    t = tiledb.lookup(47)
    assert t is not None and t.number == 47 and not t.sky
    assert tiledb.lookup(999) is None


def test_unknown_tiles_fall_back_to_vision():
    from sandcastles import tiledb

    tiledb.HOLDOUT.update({c for e in tiledb._table().values() for c in e["castles"]})  # forget every castle
    try:
        res = CastleReader().read(FIX / "castle_02.jpg")
    finally:
        tiledb.HOLDOUT.clear()
    assert all(c.source == "vision" for c in res.cells)
    assert res.score.total > 0


def test_lattice_skips_empty_rows():
    import numpy as np

    from sandcastles.vision.lattice import _cluster_1d

    # rows at 0, 1 tile, (no clean tile in row 2), 3, 4 tiles of side 80
    vals = np.array([0.0, 81.0, 242.0, 318.0])
    assert list(_cluster_1d(vals, 80.0)) == [0, 1, 3, 4]
