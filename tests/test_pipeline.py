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
    pytest.param("castle_03", marks=pytest.mark.xfail(reason="golden shell + 2 birds missed", strict=True)),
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
    score the same. Not there yet: this only guards against going backwards.
    Raise MIN_EXACT as the reader improves."""
    from sandcastles.cli import labelled_photos

    from sandcastles.vision import numerals

    MIN_EXACT, MAX_ERROR = 3, 60  # exact totals; summed |read - true| over all 14 photos
    reader = CastleReader()
    exact = error = 0
    try:
        for photo, label in labelled_photos(MULTI):
            numerals.HOLDOUT.clear()
            numerals.HOLDOUT.add(photo.stem)  # don't let a photo read its own numeral examples
            diff = abs(reader.read(photo).score.total - score(Castle.load(label)).total)
            exact += diff == 0
            error += diff
    finally:
        numerals.HOLDOUT.clear()
    assert exact >= MIN_EXACT and error <= MAX_ERROR, (exact, error)
