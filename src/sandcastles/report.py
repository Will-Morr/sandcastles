"""The review image: one clean graphic showing how a castle was scored.

Left: the castle rebuilt from the photo's own tiles (upright, settled), with
lines joining every scoring starfish pair and the window count + points for
each of the 10 window rows. Right: the score breakdown and total.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

from .model import SIZE
from .pipeline import PipelineResult
from .vision.config import VisionConfig

# Palette, taken from the game's scoring card.
BG = (205, 232, 248)
PANEL = (255, 255, 255)
INK = (18, 50, 74)
MUTED = (104, 132, 152)
LINE = (224, 236, 244)
ACCENT = (255, 107, 74)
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


def review_image(res: PipelineResult, title: str = "Sandcastles score", row_y: dict | None = None) -> Image.Image:
    sc = res.score
    row_y = row_y or VisionConfig().row_y
    T = 168  # tile size on the card
    G = 6  # gap between tiles
    M = 36  # outer margin
    CHIP_W = 118
    PANEL_W = 430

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
    head_h = 120
    W = M + grid_w + 16 + CHIP_W + M + PANEL_W + M
    H = max(head_h + grid_h + M + 40, head_h + 560)
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    # ---- header -----------------------------------------------------------------
    d.text((M, 30), title, font=_font(44, "bold"), fill=INK)
    n_tiles = sc.counts["tiles"]
    d.text((M, 84), f"{n_tiles} tiles read from the photo", font=_font(18), fill=MUTED)

    # ---- castle ---------------------------------------------------------------------
    gx, gy = M, head_h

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

    # Highlight items so they're easy to check.
    k = T / res.cells[0].image.shape[0] if res.cells else 1
    for (r, c), cr in pos.items():
        x, y = cell_xy(r, c)
        for det in cr.reading.detections:
            if det.label in ITEM_RGB:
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

    # Bird counts on sky tiles.
    for (r, c), cr in pos.items():
        if cr.reading.birds:
            x, y = cell_xy(r, c)
            label = f"{cr.reading.birds} bird{'s' * (cr.reading.birds > 1)}"
            f = _font(15, "bold")
            tw = d.textlength(label, font=f)
            d.rounded_rectangle((x + T - tw - 18, y + 6, x + T - 6, y + 30), radius=12, fill=INK)
            d.text((x + T - tw - 12, y + 9), label, font=f, fill=PANEL)

    # ---- window row chips -----------------------------------------------------------
    cx0 = gx + grid_w + 16
    f_n, f_p = _font(17, "bold"), _font(13)
    max_pts = max((w.points for w in sc.window_rows), default=1) or 1
    for w in sc.window_rows:
        if w.row >= rows_used:
            continue
        _, y = cell_xy(w.row, 0)
        ry = row_y[w.half]
        cy = y + ry * T
        x0, x1 = cx0, cx0 + CHIP_W
        if w.points:
            t = w.points / max_pts
            fill = tuple(int(PANEL[i] * (1 - t) + ACCENT[i] * t * 0.85 + PANEL[i] * t * 0.15) for i in range(3))
            ink = PANEL if t > 0.6 else INK
        else:
            fill, ink = (232, 240, 246), MUTED
        d.rounded_rectangle((x0, cy - 22, x1, cy + 22), radius=12, fill=fill)
        d.line([(x0 - 14, cy), (x0 - 2, cy)], fill=(150, 180, 200), width=2)
        d.text((x0 + 12, cy - 21), f"{w.count}", font=f_n, fill=ink)
        d.text((x0 + 12, cy), "windows", font=f_p, fill=ink)
        pts = f"+{w.points}"
        d.text((x1 - 12 - d.textlength(pts, font=_font(22, "bold")), cy - 15), pts, font=_font(22, "bold"), fill=ink)

    # ---- breakdown panel ---------------------------------------------------------------
    px = cx0 + CHIP_W + M
    py = head_h
    ph = H - py - M
    d.rounded_rectangle((px, py, px + PANEL_W, py + ph), radius=22, fill=PANEL)
    d.text((px + 28, py + 24), "Total", font=_font(22, "bold"), fill=MUTED)
    total = str(sc.total)
    d.text((px + 28, py + 48), total, font=_font(84, "bold"), fill=ACCENT)

    c = sc.counts
    lines = [
        ("windows", "Windows", f"{sum(1 for w in sc.window_rows if w.points)} scoring rows", sc.windows),
        ("starfish", "Starfish", f"{len(sc.star_pairs)} matching pairs", sc.starfish),
        ("starfish", "Star set", f"{len(c['star_colors'])} of 5 colours", sc.star_set),
        ("birds", "Birds", f"{c['birds']} birds", sc.birds),
        ("shells", "Shells", f"{c['shells']} × 1", sc.shells),
        ("shovels", "Shovels", f"{c['shovels']} × 2", sc.shovels),
        ("buckets", "Buckets", f"{c['buckets']} × 3", sc.buckets),
        ("sky", "Sky tiles", f"{c['sky']} of 5", sc.sky),
    ]
    ly = py + 170
    row_h = (ph - 190) / len(lines)
    best = max(v for *_, v in lines) or 1
    for kind, name, detail, pts in lines:
        d.line([(px + 24, ly - 8), (px + PANEL_W - 24, ly - 8)], fill=LINE, width=1)
        _icon(d, kind, px + 46, int(ly + row_h / 2 - 6), 34)
        d.text((px + 78, ly + 4), name, font=_font(21, "bold"), fill=INK if pts else MUTED)
        d.text((px + 78, ly + 31), detail, font=_font(15), fill=MUTED)
        s = str(pts)
        f = _font(30, "bold")
        d.text((px + PANEL_W - 28 - d.textlength(s, font=f), ly + 6), s, font=f, fill=INK if pts else MUTED)
        bar_w = (PANEL_W - 48 - 78 - 60) * pts / best
        if pts:
            d.rounded_rectangle((px + 78, ly + row_h - 22, px + 78 + max(bar_w, 6), ly + row_h - 16), radius=3, fill=ACCENT)
        ly += row_h

    return img


def save_review(res: PipelineResult, path: str | Path, **kw) -> None:
    review_image(res, **kw).save(path)
