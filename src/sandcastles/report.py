"""Shareable scorecard with the settled castle above the score breakdown."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

from .model import SIZE
from .pipeline import PipelineResult
from .vision.config import VisionConfig

# Palette, taken from the game's scoring card.
BG = (226, 244, 248)
PANEL = (255, 255, 255)
INK = (18, 50, 74)
MUTED = (66, 94, 112)
LINE = (224, 236, 244)
ACCENT = (0, 101, 110)
SAND = (238, 196, 128)
SKY = (124, 196, 236)
STAR_RGB = {
    "pink": (236, 92, 178),
    "blue": (30, 70, 200),
    "green": (40, 160, 70),
    "yellow": (240, 196, 20),
    "red": (232, 70, 44),
}
ITEM_RGB = {"shell": (150, 110, 210), "shovel": (232, 90, 60), "bucket": (70, 110, 220)}

FONT_PATHS = {
    "bold": ["/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
             "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "C:/Windows/Fonts/arialbd.ttf"],
    "regular": ["/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/System/Library/Fonts/Supplemental/Arial.ttf", "C:/Windows/Fonts/arial.ttf"],
}


def _font(size: int, weight: str = "regular") -> ImageFont.FreeTypeFont:
    for p in FONT_PATHS[weight]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size)


def _star_points(cx, cy, r, rot=-math.pi / 2):
    pts = []
    for i in range(10):
        rr = r if i % 2 == 0 else r * 0.45
        a = rot + i * math.pi / 5
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return pts


def _icon(d: ImageDraw.ImageDraw, kind: str, cx: int, cy: int, s: int) -> None:
    """Small flat icons for the breakdown rows."""
    if kind == "windows":
        w, h = s * 0.55, s * 0.8
        x0, y0 = cx - w / 2, cy - h / 2
        d.rounded_rectangle((x0, y0, x0 + w, y0 + h), radius=w / 2, fill=(214, 140, 40))
        d.rectangle((x0, y0 + h / 2, x0 + w, y0 + h), fill=(214, 140, 40))
    elif kind == "birds":
        d.line([(cx - s * 0.42, cy - s * 0.1), (cx - s * 0.1, cy + s * 0.12), (cx, cy), (cx + s * 0.1, cy + s * 0.12),
                (cx + s * 0.42, cy - s * 0.1)], fill=INK, width=max(3, s // 9), joint="curve")
    elif kind == "starfish":
        d.polygon(_star_points(cx, cy, s * 0.45), fill=STAR_RGB["red"])
    elif kind == "shells":
        r = s * 0.42
        d.pieslice((cx - r, cy - r * 0.8, cx + r, cy + r * 1.2), 180, 360, fill=ITEM_RGB["shell"])
        for k in range(1, 5):
            a = math.pi + k * math.pi / 5
            d.line([(cx, cy + r * 0.2), (cx + r * math.cos(a), cy + r * 0.2 + r * math.sin(a))], fill=PANEL, width=2)
    elif kind == "shovels":
        d.line([(cx + s * 0.3, cy - s * 0.35), (cx - s * 0.05, cy + s * 0.05)], fill=(240, 190, 40), width=max(3, s // 10))
        d.polygon([(cx - s * 0.05, cy - s * 0.05), (cx + s * 0.08, cy + s * 0.08), (cx - s * 0.15, cy + s * 0.38),
                   (cx - s * 0.4, cy + s * 0.15)], fill=ITEM_RGB["shovel"])
    elif kind == "buckets":
        d.polygon([(cx - s * 0.35, cy - s * 0.25), (cx + s * 0.35, cy - s * 0.25), (cx + s * 0.25, cy + s * 0.4),
                   (cx - s * 0.25, cy + s * 0.4)], fill=ITEM_RGB["bucket"])
        d.arc((cx - s * 0.3, cy - s * 0.55, cx + s * 0.3, cy + s * 0.05), 180, 360, fill=INK, width=2)
    elif kind == "sky":
        d.rounded_rectangle((cx - s * 0.4, cy - s * 0.4, cx + s * 0.4, cy + s * 0.4), radius=s // 8, fill=SKY)
        d.rectangle((cx - s * 0.4, cy + s * 0.1, cx + s * 0.4, cy + s * 0.4), fill=SAND)


# The web page shows the board alone above a responsive HTML breakdown.
# The viewer and shared JPEG include the complete scorecard.
SUMMARY_HEIGHT = 680


def score_rows(sc):
    c = sc.counts
    rows = sum(bool(w.points) for w in sc.window_rows)
    return [
        ("windows", "Windows", f"{rows} scoring row{'s' if rows != 1 else ''}", sc.windows),
        ("starfish", "Starfish", f"{len(sc.star_pairs)} pair{'s' if len(sc.star_pairs) != 1 else ''} × 3", sc.starfish),
        ("starfish", "Star set", f"{len(c['star_colors'])} of 5 colours", sc.star_set),
        ("birds", "Birds", f"{c['birds']} bird{'s' if c['birds'] != 1 else ''}", sc.birds),
        ("shells", "Shells", f"{c['shells']} × 1", sc.shells),
        ("shovels", "Shovels", f"{c['shovels']} × 2", sc.shovels),
        ("buckets", "Buckets", f"{c['buckets']} × 3", sc.buckets),
        ("sky", "Sky tiles", f"{c['sky']} of 5", sc.sky),
    ]


def review_image(res: PipelineResult, title: str = "Sandcastles score", row_y: dict | None = None) -> Image.Image:
    sc = res.score
    row_y = row_y or VisionConfig().row_y
    T = 168  # tile size on the card
    G = 6  # gap between tiles
    M = 22  # outer margin
    CHIP_W = 182

    settled = res.castle.settled()
    # The scored castle is the settled one; find each tile's settled spot.
    pos = {}
    for r, c, t in settled.tiles():
        for cr in res.cells:
            if res.castle[cr.row, cr.col] is t:
                pos[(r, c)] = cr
    rows_used = max((r for r, _ in pos), default=0) + 1

    grid_w = SIZE * T + (SIZE - 1) * G
    grid_h = rows_used * T + (rows_used - 1) * G
    head_h = 70
    W = 2 * M + grid_w + 16 + CHIP_W
    board_h = head_h + grid_h + M
    img = Image.new("RGB", (W, board_h + SUMMARY_HEIGHT), BG)
    d = ImageDraw.Draw(img)
    gx, gy = M, head_h
    cx0 = gx + grid_w + 16
    d.text((M, 33), f"{sc.counts['tiles']} tiles", font=_font(36, "bold"), fill=INK, anchor="lm")
    d.text((cx0 - 12, 33), "Windows", font=_font(32, "bold"), fill=INK, anchor="rm")
    _icon(d, "windows", cx0 + 32, 34, 38)
    d.text((W - M - 10, 33), "Pts", font=_font(32, "bold"), fill=INK, anchor="rm")

    def cell_xy(r, c):
        return gx + c * (T + G), gy + (rows_used - 1 - r) * (T + G)

    for r in range(rows_used):
        for c in range(SIZE):
            x, y = cell_xy(r, c)
            if (r, c) not in pos:
                d.rounded_rectangle((x + 4, y + 4, x + T - 4, y + T - 4), radius=10, outline=(176, 208, 228), width=2)
                continue
            cr = pos[(r, c)]
            tile = cv2.cvtColor(cv2.resize(cr.image, (T, T), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            timg = Image.fromarray(tile)
            mask = Image.new("L", (T, T), 0)
            ImageDraw.Draw(mask).rounded_rectangle((0, 0, T - 1, T - 1), radius=10, fill=255)
            img.paste(timg, (x, y), mask)

    # Highlight items so they're easy to check. Drawn from what is scored: a tile whose
    # contents came from the known-tile table shows at most as many boxes of each item
    # as the table has (the vision may have seen, say, a star where the table has a bucket).
    k = T / res.cells[0].image.shape[0] if res.cells else 1
    for (r, c), cr in pos.items():
        x, y = cell_xy(r, c)
        final = settled[r, c]
        left = {"shell": final.shells, "shovel": final.shovels, "bucket": final.buckets}
        for det in cr.reading.detections:
            if det.label in ITEM_RGB and left[det.label] > 0:
                left[det.label] -= 1
                bx, by, bw, bh = (v * k for v in det.box)
                d.rounded_rectangle((x + bx - 3, y + by - 3, x + bx + bw + 3, y + by + bh + 3), radius=8,
                                    outline=ITEM_RGB[det.label], width=3)

    # Starfish pair links: from star to star, in the star's colour.
    def star_centre(r, c, color):
        cr = pos[(r, c)]
        x, y = cell_xy(r, c)
        for det in cr.reading.detections:
            if det.label == f"star:{color}":
                bx, by, bw, bh = det.box
                return x + (bx + bw / 2) * k, y + (by + bh / 2) * k
        return x + T / 2, y + T / 2

    for p in sc.star_pairs:
        a, b = star_centre(*p.a, p.color), star_centre(*p.b, p.color)
        d.line([a, b], fill=PANEL, width=11)
        d.line([a, b], fill=STAR_RGB[p.color], width=6)
    for p in sc.star_pairs:
        for end in (p.a, p.b):
            cx, cy = star_centre(*end, p.color)
            d.ellipse((cx - 9, cy - 9, cx + 9, cy + 9), fill=PANEL)
            d.ellipse((cx - 6, cy - 6, cx + 6, cy + 6), fill=STAR_RGB[p.color])

    # Bird counts on sky tiles: the counts that are scored, so the picture matches the total.
    for (r, c) in pos:
        birds = settled[r, c].birds
        if birds:
            x, y = cell_xy(r, c)
            d.rounded_rectangle((x + T - 82, y + 4, x + T - 4, y + 48), radius=15, fill=PANEL)
            _icon(d, "birds", x + T - 60, y + 26, 38)
            d.text((x + T - 24, y + 24), str(birds), font=_font(32, "bold"), fill=INK, anchor="mm")

    for w in sc.window_rows:
        if w.row >= rows_used:
            continue
        _, y = cell_xy(w.row, 0)
        cy = y + row_y[w.half] * T
        d.rounded_rectangle((cx0, cy - 29, W - M, cy + 29), radius=14, fill=PANEL)
        d.text((cx0 + 34, cy - 2), str(w.count), font=_font(36), fill=MUTED, anchor="mm")
        d.rounded_rectangle((cx0 + 73, cy - 29, W - M, cy + 29), radius=14, fill=ACCENT if w.points else LINE)
        d.text((cx0 + 127, cy - 2), f"+{w.points}", font=_font(38, "bold"),
               fill=PANEL if w.points else MUTED, anchor="mm")

    d.rectangle((0, board_h, W, img.height), fill=PANEL)
    d.text((M, board_h + 78), title, font=_font(53, "bold"), fill=INK, anchor="lm")
    d.text((W - M, board_h + 75), f"{sc.total} pts", font=_font(70, "bold"), fill=ACCENT, anchor="rm")
    for index, (kind, name, detail, pts) in enumerate(score_rows(sc)):
        col, row = divmod(index, 4)
        x = col * (W // 2) + M
        right = (col + 1) * (W // 2) - M
        y = board_h + 150 + row * 128
        d.line((x, y, right, y), fill=LINE, width=3)
        _icon(d, kind, x + 32, y + 60, 60)
        d.text((x + 82, y + 41), name, font=_font(42, "bold"), fill=INK, anchor="lm")
        d.text((x + 82, y + 90), detail, font=_font(35), fill=MUTED, anchor="lm")
        d.text((right - 6, y + 60), str(pts), font=_font(55, "bold"), fill=INK if pts else MUTED, anchor="rm")

    return img


def save_review(res: PipelineResult, path: str | Path, **kw) -> None:
    review_image(res, **kw).save(path)
