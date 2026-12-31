"""Scoring rules, from the printed scoring card.

* Windows: each of the 10 window rows scores by count
  (0-4: 0, 5-8: 1, 9-11: 2, 12-13: 3, 14: 4, 15+: 5, +1 per window over 15).
* Birds: total birds 1,2,3,4,5,6,7+ score 1,1,2,3,5,8,13.
* Starfish: 3 per pair of same-colour starfish on orthogonally adjacent tiles
  (the card's shapes: diagonal 0, pair 3, L 6, 2x2 square 12).
* Shells 1, shovels 2, buckets 3 each.
* Sky tiles: 5 points for having 5.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .model import SIZE, STAR_COLORS, Castle

BIRD_TABLE = (0, 1, 1, 2, 3, 5, 8, 13)


def row_points(n: int) -> int:
    if n >= 15:
        return 5 + (n - 15)
    if n == 14:
        return 4
    if n >= 12:
        return 3
    if n >= 9:
        return 2
    if n >= 5:
        return 1
    return 0


def bird_points(n: int) -> int:
    return BIRD_TABLE[max(0, min(n, 7))]


@dataclass
class WindowRow:
    row: int  # tile row, 0 = bottom
    half: str  # "lo" or "hi"
    count: int
    points: int


@dataclass
class StarPair:
    color: str
    a: tuple[int, int]
    b: tuple[int, int]


@dataclass
class Score:
    windows: int
    birds: int
    starfish: int
    shells: int
    shovels: int
    buckets: int
    sky: int
    window_rows: list[WindowRow] = field(default_factory=list)
    star_pairs: list[StarPair] = field(default_factory=list)
    counts: dict = field(default_factory=dict)

    @property
    def parts(self) -> dict[str, int]:
        return {
            "windows": self.windows,
            "birds": self.birds,
            "starfish": self.starfish,
            "shells": self.shells,
            "shovels": self.shovels,
            "buckets": self.buckets,
            "sky": self.sky,
        }

    @property
    def total(self) -> int:
        return sum(self.parts.values())

    def report(self) -> str:
        lines = ["Window rows (bottom to top):"]
        for w in self.window_rows:
            if w.count:
                lines.append(f"  row {w.row + 1}{'ab'[w.half == 'hi']}: {w.count:2d} windows -> {w.points}")
        c = self.counts
        lines += [
            f"Windows   {self.windows:3d}",
            f"Birds     {self.birds:3d}   ({c['birds']} birds)",
            f"Starfish  {self.starfish:3d}   ({len(self.star_pairs)} pairs)",
            f"Shells    {self.shells:3d}   ({c['shells']})",
            f"Shovels   {self.shovels:3d}   ({c['shovels']})",
            f"Buckets   {self.buckets:3d}   ({c['buckets']})",
            f"Sky       {self.sky:3d}   ({c['sky']} sky tiles)",
            f"TOTAL     {self.total:3d}",
        ]
        return "\n".join(lines)


def score(castle: Castle) -> Score:
    castle = castle.settled()
    g = castle.grid

    rows = []
    for r in range(SIZE):
        for half in ("lo", "hi"):
            n = sum(getattr(g[r][c], half) for c in range(SIZE) if g[r][c] is not None)
            rows.append(WindowRow(r, half, n, row_points(n)))

    pairs = []
    for r, c, t in castle.tiles():
        for dr, dc in ((0, 1), (1, 0)):
            nr, nc = r + dr, c + dc
            if nr >= SIZE or nc >= SIZE or g[nr][nc] is None:
                continue
            u = g[nr][nc]
            for col in STAR_COLORS:
                for _ in range(t.stars.count(col) * u.stars.count(col)):
                    pairs.append(StarPair(col, (r, c), (nr, nc)))

    tiles = [t for _, _, t in castle.tiles()]
    birds = sum(t.birds for t in tiles)
    shells = sum(t.shells for t in tiles)
    shovels = sum(t.shovels for t in tiles)
    buckets = sum(t.buckets for t in tiles)
    sky = sum(t.sky for t in tiles)

    return Score(
        windows=sum(w.points for w in rows),
        birds=bird_points(birds),
        starfish=3 * len(pairs),
        shells=shells,
        shovels=2 * shovels,
        buckets=3 * buckets,
        sky=5 if sky >= 5 else 0,
        window_rows=rows,
        star_pairs=pairs,
        counts={"birds": birds, "shells": shells, "shovels": shovels, "buckets": buckets, "sky": sky, "tiles": len(tiles)},
    )
