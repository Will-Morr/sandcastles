from pathlib import Path

import pytest

from sandcastles import Castle, Tile, score
from sandcastles.scoring import bird_points, row_points

FIX = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize(
    "n,pts", [(0, 0), (4, 0), (5, 1), (8, 1), (9, 2), (11, 2), (12, 3), (13, 3), (14, 4), (15, 5), (16, 6), (20, 10)]
)
def test_row_points(n, pts):
    assert row_points(n) == pts


def test_bird_points():
    assert [bird_points(n) for n in (0, 1, 2, 3, 4, 5, 6, 7, 9)] == [0, 1, 1, 2, 3, 5, 8, 13, 13]


def _stars(cells):
    c = Castle()
    for rc in cells:
        c[rc] = Tile(stars=["red"])
    return score(c).starfish


def test_starfish_shapes_from_card():
    assert _stars([(0, 0), (1, 1)]) == 0  # diagonal
    assert _stars([(0, 0), (1, 0)]) == 3  # pair
    assert _stars([(0, 0), (0, 1), (1, 0)]) == 6  # L
    assert _stars([(0, 0), (0, 1), (1, 0), (1, 1)]) == 12  # square


def test_sky_tiles_drop():
    c = Castle()
    c[0, 0] = Tile()
    c[4, 0] = Tile(sky=True)
    s = c.settled()
    assert s[1, 0].sky and s[4, 0] is None


def test_five_sky_bonus():
    c = Castle()
    for col in range(5):
        c[0, col] = Tile()
        c[4, col] = Tile(sky=True)
    assert score(c).sky == 5


def test_json_roundtrip(tmp_path):
    c = Castle.load(FIX / "castle_01.json")
    c.save(tmp_path / "c.json")
    assert Castle.load(tmp_path / "c.json") == c


def test_example_castle_total():
    s = score(Castle.load(FIX / "castle_01.json"))
    assert s.parts == {"windows": 11, "birds": 8, "starfish": 33, "shells": 2, "shovels": 2, "buckets": 0, "sky": 0}
    assert s.total == 56


def test_example_castle_02_total():
    s = score(Castle.load(FIX / "castle_02.json"))
    assert s.parts == {"windows": 19, "birds": 5, "starfish": 9, "shells": 7, "shovels": 2, "buckets": 3, "sky": 0}
    assert s.total == 45
