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
    assert s.parts == {"windows": 11, "birds": 8, "starfish": 33, "star_set": 5, "shells": 2, "shovels": 2, "buckets": 0, "sky": 0}
    assert s.total == 61  # 56 + starfish set bonus


def test_example_castle_02_total():
    s = score(Castle.load(FIX / "castle_02.json"))
    assert s.parts == {"windows": 19, "birds": 5, "starfish": 9, "star_set": 5, "shells": 7, "shovels": 2, "buckets": 3, "sky": 0}
    assert s.total == 50  # 45 + starfish set bonus


def test_star_set_bonus_needs_every_colour():
    tiles = [Tile(lo=1, stars=[c]) for c in ("pink", "blue", "green", "yellow")]
    c = Castle()
    for i, t in enumerate(tiles):
        c[0, i] = t
    assert score(c).star_set == 0
    c[0, 4] = Tile(stars=["red"])
    assert score(c).star_set == 5


def test_rulebook_complete_castle_example():
    # Rulebook p.14 (no printed total): windows 26 with the card's +1 over 15,
    # birds 8, one starfish pair 3, set bonus 5, shells 4, shovels 4, buckets 12, sky 5.
    s = score(Castle.load(FIX / "rulebook_p14.json"))
    assert s.parts == {"windows": 26, "birds": 8, "starfish": 3, "star_set": 5, "shells": 4,
                       "shovels": 4, "buckets": 12, "sky": 5}
    assert s.total == 67


def test_majority_bonuses_friendly_ties():
    from sandcastles.scoring import majority_bonuses
    t = [{"shells": 3, "shovels": 1, "buckets": 0}, {"shells": 3, "shovels": 2, "buckets": 0}]
    assert majority_bonuses(t) == [3, 5]
