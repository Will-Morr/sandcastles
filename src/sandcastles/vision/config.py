"""Every tunable number of the vision pipeline in one place.

Colour ranges are OpenCV HSV (H 0-180, S 0-255, V 0-255). Geometry inside a
tile is in fractions of the tile side, measured on an upright tile (castle
up = image up). Load overrides from JSON with ``VisionConfig.from_json``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

HSVRange = tuple[tuple[int, int, int], tuple[int, int, int]]


def _r(lo, hi) -> list[HSVRange]:
    return [(tuple(lo), tuple(hi))]


@dataclass
class VisionConfig:
    # ---- segmentation ------------------------------------------------------
    # Longest image side is resized to this (up or down) before processing.
    work_size: int = 2400
    # A pixel is "tile" if it's light and not too saturated (sand) or sky blue.
    tile_min_v: int = 150
    tile_max_s: int = 140
    sky_hsv: list[HSVRange] = field(default_factory=lambda: _r((90, 70, 140), (115, 255, 255)))
    # A blob is a clean tile candidate if its min-area rect is near square and filled.
    min_tile_area_frac: float = 0.004  # of image area
    max_aspect: float = 1.2
    min_fill: float = 0.9
    # A lattice cell is occupied if this much of its centre is tile pixels.
    min_cell_fill: float = 0.75

    # ---- tile canonical crop ----------------------------------------------
    tile_px: int = 300  # side of the rectified tile image
    inset: float = 0.02  # trim this fraction from each edge (gaps, rounded corners)

    # Sand brightness the colour ranges were calibrated at; each tile is
    # scaled to it before reading.
    sand_v: float = 205.0

    # ---- sky tiles -----------------------------------------------------------
    sky_tile_min_frac: float = 0.2  # blue fraction for a tile to count as sky

    # ---- windows -----------------------------------------------------------
    # Windows: saturated amber (sand is the same hue but much paler).
    window_hsv: list[HSVRange] = field(default_factory=lambda: _r((12, 110, 90), (24, 255, 235)))
    # Pale windows: the S floor drops to (sand S + window_rel_s), never below window_min_s.
    window_rel_s: int = 32
    window_min_s: int = 72
    window_sand_max_s: int = 85  # pixels paler than this count as sand when measuring it
    # Numerals in hazy photos read faintly blue: very bright pixels count as white up to this S.
    # Item numerals (see vision/numerals.py): component size as a fraction of tile area,
    # closing kernel as a fraction of tile size, tile-number band, kNN settings.
    numeral_min_area: float = 0.004
    numeral_max_area: float = 0.05
    numeral_close: float = 1 / 60
    tile_number_y: float = 0.85
    numeral_k: int = 3
    numeral_max_dist: float = 9.0
    numeral_override_dist: float = 7.0  # a numeral this close to its examples overrides the colour call
    numeral_claim: float = 0.45  # an item's body reaches this far (x numeral size) past its numeral
    # Tile identification (vision/tilenum.py, tiledb.py). A tile is identified when its
    # read number and its closest-looking known tile agree, or the number alone is this sure.
    use_tile_table: bool = True
    tile_number_max_dist: float = 5.0  # worst glyph distance for a number to count at all
    tile_number_sure_dist: float = 2.5  # ...to be trusted without the appearance match
    look_only_min_similarity: float = 0.7  # with no number read: appearance match this close...
    look_only_min_margin: float = 0.12  # ...and this far ahead of the runner-up identifies the tile
    contents_min_similarity: float = 0.85  # close looks are settled by the vision's windows and sky
    contents_close: float = 0.08  # ...among known tiles within this similarity of the best
    look_veto_min_similarity: float = 0.9  # a look this close...
    look_veto_min_margin: float = 0.15  # ...and this clear overrules even a clearly read number
    wingtip_fallback: bool = True  # count birds by black wing tips when no white bird shape is found
    wingtip_max_birds: int = 3
    yellow_rel_h: int = 5  # yellow starfish: hue at least this far above the tile's sand...
    yellow_rel_s: int = 6  # ...and saturation this far above it
    max_solid_yellow_star: float = 0.07  # a non-spiky yellow blob bigger than this is not a starfish
    white_rel_v: int = 12  # numeral white: V this far above the sand's, and either...
    white_min_hue_dist: int = 40  # ...this far from the sand's hue (numerals are bluish)...
    white_rel_s: float = 0.6  # ...or S below this fraction of the sand's
    bright_white_min_v: int = 225
    bright_white_max_s: int = 85
    # Amber blobs bigger than this (fraction of tile) are not windows (starter door).
    max_window_area: float = 0.06
    # Window slot centres (x) and row centres (y), as fractions of the upright
    # tile. Each tile has 2 rows x 4 slots.
    slot_x: tuple[float, ...] = (0.11, 0.37, 0.64, 0.89)
    row_y: dict = field(default_factory=lambda: {"hi": 0.375, "lo": 0.80})
    slot_w: float = 0.11
    slot_h: float = 0.17
    min_window_fill: float = 0.3

    # ---- starfish ----------------------------------------------------------------
    star_hsv: dict = field(
        default_factory=lambda: {
            "pink": _r((135, 45, 150), (172, 220, 255)),
            "blue": _r((95, 120, 40), (113, 255, 205)),
            "green": _r((38, 60, 70), (85, 255, 235)),
            "yellow": _r((23, 60, 200), (34, 220, 255)),
            "red": [((0, 130, 120), (8, 255, 255)), ((172, 130, 120), (180, 255, 255))],
        }
    )
    min_star_area: float = 0.008  # of tile area
    # Stars are spiky (deep concavities between arms); shells/shovels are not.
    min_star_spikes: int = 3
    max_star_solidity: float = 0.45

    # ---- items ---------------------------------------------------------------------
    # Shells and buckets: lavender. Shovels: red-orange blade.
    lavender_hsv: list[HSVRange] = field(default_factory=lambda: _r((112, 58, 130), (145, 140, 236)))
    min_item_area: float = 0.02
    min_item_solidity: float = 0.6
    bucket_max_bottom_lavender: float = 0.14  # bucket: lavender rim over a pale body
    bucket_min_aspect: float = 1.6  # ...or a rim on its own: wide and flat
    golden_shell_min_white: float = 0.05  # the numeral on a golden shell
    shovel_hsv: list[HSVRange] = field(default_factory=lambda: [((0, 90, 120), (14, 255, 255)), ((172, 90, 120), (180, 255, 255))])
    min_shovel_area: float = 0.010
    shovel_min_white: float = 0.0  # the "2" on the blade is pale blue, often not white at all...
    shovel_max_white: float = 0.5  # ...but not mostly white (a golden shell's base)
    shovel_handle_reach: float = 0.25  # ignore lavender (the handle) this close
    min_shovel_solidity: float = 0.45
    # Shovel blades are orange-red; red starfish are redder (lower hue).
    shovel_min_hue: float = 7.5
    shovel_max_hue: float = 13.5  # the starter tile's door is a more orange amber (~14)

    # ---- birds -------------------------------------------------------------------
    # White relative to the sky's median saturation/brightness.
    bird_rel_s: float = 0.55
    bird_rel_v: float = 0.9
    min_bird_area: float = 0.0035
    max_bird_area: float = 0.06
    min_split_bird_area: float = 0.009  # birds recovered from a cloud overlap
    edge_bird_needs_wingtip: bool = True  # a white shape at the tile edge must show a black wing tip
    cloud_min_solidity: float = 0.8  # smoother than this = cloud

    @classmethod
    def from_json(cls, path: str | Path) -> VisionConfig:
        data = json.loads(Path(path).read_text())
        names = {f.name for f in fields(cls)}
        unknown = set(data) - names
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)
