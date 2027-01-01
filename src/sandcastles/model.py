"""Castle data model, independent of how it was read (vision, JSON, by hand).

Coordinates are in *castle* orientation: ``grid[row][col]`` with row 0 the
bottom row and col 0 the leftmost column. Each tile has two window rows
(``lo`` = lower, ``hi`` = upper), each holding 0-4 windows.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

SIZE = 5
STAR_COLORS = ("pink", "blue", "green", "yellow", "red")


@dataclass
class Tile:
    sky: bool = False
    lo: int = 0  # windows in the lower window row
    hi: int = 0  # windows in the upper window row
    stars: list[str] = field(default_factory=list)
    shells: int = 0
    shovels: int = 0
    buckets: int = 0
    birds: int = 0
    starter: bool = False
    number: int | None = None  # the tile's printed number (bottom centre); the starter has none

    def to_dict(self) -> dict:
        d = asdict(self)
        # Drop defaults to keep files short and hand-editable.
        return {k: v for k, v in d.items() if v not in (0, False, [], None)}

    @classmethod
    def from_dict(cls, d: dict) -> Tile:
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class Castle:
    grid: list[list[Tile | None]] = field(default_factory=lambda: [[None] * SIZE for _ in range(SIZE)])

    def __getitem__(self, rc: tuple[int, int]) -> Tile | None:
        r, c = rc
        return self.grid[r][c]

    def __setitem__(self, rc: tuple[int, int], tile: Tile | None) -> None:
        r, c = rc
        self.grid[r][c] = tile

    def tiles(self):
        """Yield (row, col, tile) for every occupied cell."""
        for r in range(SIZE):
            for c in range(SIZE):
                if self.grid[r][c] is not None:
                    yield r, c, self.grid[r][c]

    def settled(self) -> Castle:
        """Sky tiles hover in the top row during play and drop at game end
        onto the highest sand tile in their column. Returns a new castle."""
        out = Castle()
        for c in range(SIZE):
            top = 0
            skies = []
            for r in range(SIZE):
                t = self.grid[r][c]
                if t is None:
                    continue
                if t.sky:
                    skies.append(t)
                else:
                    out[r, c] = t
                    top = r + 1
            for s in skies:
                r = top
                while r < SIZE and out[r, c] is not None:
                    r += 1
                if r < SIZE:
                    out[r, c] = s
                top = r + 1
        return out

    # ---- serialisation -------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "tiles": [{"row": r, "col": c, **t.to_dict()} for r, c, t in self.tiles()],
        }

    @classmethod
    def from_dict(cls, d: dict) -> Castle:
        castle = cls()
        for td in d.get("tiles", []):
            castle[td["row"], td["col"]] = Tile.from_dict(td)
        return castle

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> Castle:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def ascii(self) -> str:
        """Compact text picture of the castle, top row first."""
        lines = []
        for r in reversed(range(SIZE)):
            cells = []
            for c in range(SIZE):
                t = self.grid[r][c]
                if t is None:
                    cells.append("  .   ")
                    continue
                tag = "S" if t.sky else ("*" if t.starter else "#")
                cells.append(f"{tag}{t.lo}{t.hi}{''.join(s[0] for s in t.stars):<3}")
            lines.append(" ".join(cells))
        return "\n".join(lines)
