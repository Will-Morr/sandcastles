"""Stage 4: read one upright, rectified tile.

Everything here works on a square BGR tile image whose top is the castle's
up. Each detector is a small function returning ``Detection``s so they can
be swapped for learned models later without touching the rest of the
pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import VisionConfig
from .lattice import in_ranges
from .numerals import ITEMS, read_numerals
from .wingtips import count_birds, wingtip_marks


@dataclass
class Detection:
    label: str  # e.g. "window", "star:pink", "shell", "bird"
    box: tuple[int, int, int, int]  # x, y, w, h in tile pixels
    score: float = 1.0


@dataclass
class TileReading:
    sky: bool
    sky_frac: float
    lo: int
    hi: int
    slots: dict[str, list[bool]]
    stars: list[str]
    shells: int
    shovels: int
    buckets: int
    birds: int
    detections: list[Detection] = field(default_factory=list)
    # Intermediate masks, kept only when read(..., debug=True).
    masks: dict[str, np.ndarray] | None = field(default=None, repr=False, compare=False)


@dataclass
class _Blob:
    mask: np.ndarray
    area: int
    box: tuple[int, int, int, int]
    solidity: float  # area / convex hull area
    centroid: tuple[float, float]
    spikes: int  # deep concavities between arms (a starfish has 5)

    @property
    def aspect(self) -> float:
        _, _, w, h = self.box
        return w / max(h, 1)


def _ellipse(k: int):
    k = max(3, k) | 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def fill_holes(mask: np.ndarray) -> np.ndarray:
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    cv2.drawContours(out, cs, -1, 255, cv2.FILLED)
    return out


def _blobs(mask: np.ndarray, min_area: float, close: int = 0, fill: bool = True) -> list[_Blob]:
    if not cv2.countNonZero(mask):
        return []  # common (no red stars, no shovel...): skip the morphology
    if close:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _ellipse(close))
    if fill:
        mask = fill_holes(mask)
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask)
    out = []
    for i in range(1, n):
        a = int(st[i, cv2.CC_STAT_AREA])
        if a < min_area:
            continue
        m = (lab == i).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt = max(cs, key=cv2.contourArea)
        hull = cv2.convexHull(cnt)
        x, y, w, h = (int(v) for v in st[i, :4])
        out.append(_Blob(m, a, (x, y, w, h), a / max(cv2.contourArea(hull), 1.0),
                         (float(cen[i][0]), float(cen[i][1])), _spikes(cnt, max(w, h))))
    return out


def _spikes(cnt: np.ndarray, size: float) -> int:
    """Count convexity defects deeper than 12% of the blob size."""
    if len(cnt) < 5:
        return 0
    idx = cv2.convexHull(cnt, returnPoints=False)
    try:
        d = cv2.convexityDefects(cnt, idx)
    except cv2.error:
        return 0
    if d is None:
        return 0
    return int(np.sum(d.reshape(-1, 4)[:, 3] / 256.0 > 0.12 * size))


def _overlap(a, b) -> float:
    """Intersection area over the smaller box's area."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    w = min(ax + aw, bx + bw) - max(ax, bx)
    h = min(ay + ah, by + bh) - max(ay, by)
    return max(w, 0) * max(h, 0) / max(min(aw * ah, bw * bh), 1)


def _inside(pt, box, pad=0) -> bool:
    x, y, w, h = box
    return x - pad <= pt[0] <= x + w + pad and y - pad <= pt[1] <= y + h + pad


def normalize_brightness(hsv: np.ndarray, cfg: VisionConfig) -> np.ndarray:
    """Scale V so this tile's sand matches the calibrated sand brightness.
    Per tile, so it also evens out shadows across the table."""
    h, s, v = cv2.split(hsv)
    sand = (h >= 12) & (h <= 26) & (s < 110) & (v > 90)
    if sand.sum() < 0.1 * sand.size:
        return hsv
    gain = float(np.clip(cfg.sand_v / np.median(v[sand]), 0.8, 1.6))
    if abs(gain - 1) < 0.02:
        return hsv
    v = np.clip(v.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return cv2.merge([h, s, v])


class TileReader:
    def __init__(self, cfg: VisionConfig):
        self.cfg = cfg

    def read(self, tile: np.ndarray, debug: bool = False) -> TileReading:
        cfg = self.cfg
        n = tile.shape[0]
        area = n * n
        hsv = normalize_brightness(cv2.cvtColor(tile, cv2.COLOR_BGR2HSV), cfg)
        dets: list[Detection] = []

        sky_mask = in_ranges(hsv, cfg.sky_hsv)
        sky_frac = cv2.countNonZero(sky_mask) / area
        is_sky = sky_frac >= cfg.sky_tile_min_frac

        # Below the battlements: where shells and buckets can be (clouds above
        # are the same lavender-white as shells).
        sky_rows = np.where((sky_mask > 0).mean(1) > 0.5)[0]
        sand_band = np.full(sky_mask.shape, 255, np.uint8)
        if is_sky and len(sky_rows):
            sand_band[: sky_rows.max() - n // 30] = 0

        # ---- starfish ------------------------------------------------------------
        # A starfish is a blob of one star colour that is spiky: several deep
        # concavities between its arms, or a very low convex-hull fill.
        stars: list[str] = []
        taken: list[tuple[int, int, int, int]] = []  # boxes already explained
        min_star = cfg.min_star_area * area
        close = n // 40
        # Numerals: white, or very bright and faintly blue (hazy photos tint them).
        white = self._white(hsv)
        yellow_solid = []  # convex yellow blobs: golden shell halves, not stars
        star_masks = {}
        for color, ranges in cfg.star_hsv.items():
            if color == "yellow":
                ranges = self._yellow_ranges(hsv, ranges)
            star_masks[color] = in_ranges(hsv, ranges)
            for b in _blobs(star_masks[color], min_star, close):
                spiky = b.spikes >= cfg.min_star_spikes or b.solidity <= cfg.max_star_solidity
                if not spiky:
                    if color == "yellow":
                        yellow_solid.append(b)
                    continue
                if any(_inside(b.centroid, t) for t in taken):
                    continue  # e.g. a yellow star's orange-red centre
                stars.append(color)
                taken.append(b.box)
                dets.append(Detection(f"star:{color}", b.box, round(b.solidity, 2)))

        # ---- items: shells / shovels / buckets ----------------------------------
        # All items carry a white numeral, which splits their coloured body:
        # each item mask is joined with nearby white before finding blobs.
        def with_digit(m):
            return m | (white & cv2.dilate(m, _ellipse(n // 20)))

        shells = shovels = buckets = 0
        min_item = cfg.min_item_area * area

        # Shovels first: the "2" on a shovel has a lavender outline that would
        # otherwise look like a shell.
        h_chan = hsv[:, :, 0]
        shovel_mask = in_ranges(hsv, cfg.shovel_hsv)
        for b in _blobs(with_digit(shovel_mask), min_star, close):
            if b.solidity < cfg.min_shovel_solidity or any(_inside(b.centroid, t, pad=4) for t in taken):
                continue
            bm = b.mask > 0
            hue = float(np.median(h_chan[bm & (white == 0)]))
            digit = (white[bm] > 0).mean()
            if hue < cfg.shovel_min_hue:
                # Redder than a shovel blade: a small red starfish whose arms blurred.
                stars.append("red")
                taken.append(b.box)
                dets.append(Detection("star:red", b.box, round(hue, 1)))
            elif (b.area >= cfg.min_shovel_area * area and hue <= cfg.shovel_max_hue
                  and cfg.shovel_min_white <= digit <= cfg.shovel_max_white):
                shovels += 1
                x, y, w, h = b.box
                # The handle runs up and to the right of the blade (same print on every
                # tile): claim that way only, so windows left of or below the blade survive.
                pad = int(cfg.shovel_handle_reach * n)
                taken.append((x, y - pad, w + pad, h + pad))
                dets.append(Detection("shovel", b.box, round(hue, 1)))

        lav_raw = in_ranges(hsv, cfg.lavender_hsv)
        lav = with_digit(lav_raw) & sand_band
        for b in sorted(_blobs(lav, min_item, close), key=lambda b: b.box[1]):  # top first
            if any(_inside(b.centroid, t) for t in taken) or b.solidity < cfg.min_item_solidity:
                continue
            # Bucket: a lavender rim on top of a pale body, so the bottom of
            # its box has almost no lavender. A shell is lavender to the bottom.
            x, y, w, h = b.box
            bottom = lav_raw[y + int(h * 0.6) : y + h, x : x + w]
            low_lav = cv2.countNonZero(bottom) / max(bottom.size, 1)
            wide = b.aspect >= cfg.bucket_min_aspect  # the rim alone, body split off
            kind = "bucket" if wide or low_lav < cfg.bucket_max_bottom_lavender else "shell"
            ratio = low_lav
            if kind == "bucket":
                # Claim the area under the rim too: that's the bucket's body.
                taken.append((x, y, w, int(max(h, 0.85 * w))))
            if kind == "bucket":
                buckets += 1
            else:
                shells += 1
            taken.append(b.box)
            dets.append(Detection(kind, b.box, round(ratio, 2)))

        # Golden shell: yellow, not spiky, with a numeral that may split it in
        # halves. Non-spiky yellow without a numeral is a small yellow star.
        ys = np.zeros_like(sky_mask)
        for b in yellow_solid:
            ys |= b.mask * 255
        for b in _blobs(with_digit(ys), min_star, n // 7):
            if any(_inside(b.centroid, t) for t in taken):
                continue
            digit = (white[b.mask > 0] > 0).mean()
            if b.area >= min_item and digit >= cfg.golden_shell_min_white:
                shells += 1
                label = "shell"
            elif b.area > cfg.max_solid_yellow_star * area:
                continue  # far bigger than a starfish: a patch of sunlit sand
            else:
                stars.append("yellow")
                label = "star:yellow"
            taken.append(b.box)
            dets.append(Detection(label, b.box, round(digit, 2)))

        # ---- items the colour tests missed, by their numerals -------------------
        # Every item carries its value as a white numeral (1 shell, 2 shovel,
        # 3 bucket), whatever colour its print is. A numeral outside every item
        # found above is an item those colour tests missed; a "1" on a yellow
        # "starfish" means it was really a golden shell.
        counts = {"shell": shells, "shovel": shovels, "bucket": buckets}
        items = [d for d in dets if d.label in counts]
        for nm in read_numerals(white, cfg):
            if not nm.value:
                continue
            x, y, w, h = nm.box
            c = (x + w / 2, y + h / 2)
            kind = ITEMS[nm.value]
            host = next((d for d in items if _inside(c, d.box, pad=int(0.25 * max(d.box[2], d.box[3])))), None)
            if host is not None:
                # Already found by colour. A clear numeral settles what it is.
                if host.label != kind and nm.dist <= cfg.numeral_override_dist:
                    counts[host.label] -= 1
                    counts[kind] += 1
                    host.label = kind
                continue
            star = next((d for d in dets if d.label.startswith("star:") and _inside(c, d.box)), None)
            if star is not None:
                if kind != "shell" or star.label != "star:yellow":
                    continue  # a starfish's white centre or outline
                dets.remove(star)
                stars.remove("yellow")
            counts[kind] += 1
            p = int(cfg.numeral_claim * max(w, h))
            taken.append((x - p, y - p, w + 2 * p, h + 2 * p))
            d = Detection(kind, nm.box, nm.dist)
            dets.append(d)
            items.append(d)
        shells, shovels, buckets = counts["shell"], counts["shovel"], counts["bucket"]

        # A golden shell's yellow ridges can pass for a starfish beside it.
        for d in [d for d in dets if d.label == "star:yellow"]:
            if any(_overlap(d.box, i.box) > 0.2 for i in items if i.label == "shell"):
                dets.remove(d)
                stars.remove("yellow")

        # ---- windows ------------------------------------------------------------
        wmask = in_ranges(hsv, self._window_ranges(hsv))
        wmask_raw = wmask.copy() if debug else None
        # Drop big amber shapes (the starter tile's door) and anything under a symbol.
        for b in _blobs(wmask, cfg.max_window_area * area):
            wmask[b.mask > 0] = 0
        for x, y, w, h in taken:
            wmask[y : y + h, x : x + w] = 0
        slots: dict[str, list[bool]] = {}
        sw, sh = cfg.slot_w * n, cfg.slot_h * n
        for half, ry in cfg.row_y.items():
            row = []
            for sx in cfg.slot_x:
                x0, y0 = int(sx * n - sw / 2), int(ry * n - sh / 2)
                roi = wmask[max(y0, 0) : int(y0 + sh), max(x0, 0) : int(x0 + sw)]
                fill = cv2.countNonZero(roi) / max(roi.size, 1)
                on = fill >= cfg.min_window_fill
                row.append(on)
                if on:
                    dets.append(Detection(f"window:{half}", (x0, y0, int(sw), int(sh)), round(fill, 2)))
            slots[half] = row

        # ---- birds ----------------------------------------------------------------
        birds = 0
        bird_mask = np.zeros_like(sky_mask)
        if is_sky:
            birds, bird_mask = self._birds(hsv, sky_mask, dets, tile)
            if birds == 0 and cfg.wingtip_fallback:
                # Nothing white and bird-shaped: look for the gulls' black wing tips instead.
                birds, marks = count_birds(tile)
                birds = min(birds, cfg.wingtip_max_birds)
                dets += [Detection("bird", b, 0.0) for b in marks]

        masks = None
        if debug:
            masks = {"sky": sky_mask, "white": white, "windows_raw": wmask_raw, "windows": wmask,
                     "lavender": lav_raw, "shovel": shovel_mask, "birds": bird_mask,
                     **{f"star:{k}": v for k, v in star_masks.items()}}

        return TileReading(
            sky=is_sky,
            sky_frac=round(sky_frac, 3),
            lo=sum(slots["lo"]),
            hi=sum(slots["hi"]),
            slots=slots,
            stars=stars,
            shells=shells,
            shovels=shovels,
            buckets=buckets,
            birds=birds,
            detections=dets,
            masks=masks,
        )

    def _white(self, hsv: np.ndarray) -> np.ndarray:
        """Numeral white, relative to this tile's sand. Numerals are as
        saturated as the sand but bluish and brighter: so brighter than the
        sand and either far from its hue or clearly less saturated. (Brightness
        is normalised so sand sits near V 205; a fixed V cut-off floods it.)"""
        cfg = self.cfg
        h, s, v = cv2.split(hsv)
        sand = (h >= 12) & (h <= 26) & (s < cfg.window_sand_max_s) & (v > 90)
        if sand.sum() < 0.1 * sand.size:
            mh, ms, mv = 18.0, 55.0, 205.0
        else:
            mh, ms, mv = (float(np.median(c[sand])) for c in (h, s, v))
        d = np.abs(h.astype(np.int16) - int(mh))
        hue_far = np.minimum(d, 180 - d) > cfg.white_min_hue_dist
        return ((v > mv + cfg.white_rel_v) & (hue_far | (s < cfg.white_rel_s * ms))).astype(np.uint8) * 255

    def _sand_stats(self, hsv: np.ndarray) -> tuple[float, float, float] | None:
        """Median (H, S, V) of this tile's plain sand, or None if too little is visible."""
        h, s, v = cv2.split(hsv)
        sand = (h >= 12) & (h <= 26) & (s < self.cfg.window_sand_max_s) & (v > 90)
        if sand.sum() < 0.1 * sand.size:
            return None
        return float(np.median(h[sand])), float(np.median(s[sand])), float(np.median(v[sand]))

    def _yellow_ranges(self, hsv: np.ndarray, ranges: list) -> list:
        """Yellow starfish sit a few hue steps above and a little more saturated than the
        tile's own sand (measured: +7..10 hue, +10..20 S). Under warm light the sand itself
        falls in the fixed yellow range, so raise the floor to just above the sand."""
        st = self._sand_stats(hsv)
        if st is None:
            return ranges
        mh, ms, _ = st
        cfg = self.cfg
        return [((max(lo[0], int(mh + cfg.yellow_rel_h)), max(lo[1], int(ms + cfg.yellow_rel_s)), lo[2]), hi)
                for lo, hi in ranges]

    def _window_ranges(self, hsv: np.ndarray) -> list:
        """Window colour ranges with the saturation floor set relative to this
        tile's sand: some prints and cameras give paler windows (S ~100, not
        ~150), but they still stand well clear of the sand around them."""
        cfg = self.cfg
        h, s, v = cv2.split(hsv)
        sand = (h >= 12) & (h <= 26) & (s < cfg.window_sand_max_s) & (v > 90)
        if sand.sum() < 0.1 * sand.size:
            return cfg.window_hsv
        floor = int(np.clip(np.median(s[sand]) + cfg.window_rel_s, cfg.window_min_s, cfg.window_hsv[0][0][1]))
        return [((lo[0], min(lo[1], floor), lo[2]), hi) for lo, hi in cfg.window_hsv]

    def _birds(self, hsv: np.ndarray, sky_mask: np.ndarray, dets: list[Detection],
               tile: np.ndarray | None = None) -> tuple[int, np.ndarray]:
        """Birds and clouds are both white on the sky. Clouds are smooth,
        convex shapes; a bird's wings make a blob with a low hull fill. A cloud cut
        off by the tile's edge loses that convexity, so a white shape touching the
        edge counts only if it has a gull's black wing tip."""
        cfg = self.cfg
        n = hsv.shape[0]
        _, s, v = cv2.split(hsv)
        sky = sky_mask > 0
        if not sky.any():
            return 0, np.zeros_like(sky_mask)
        ms, mv = np.median(s[sky]), np.median(v[sky])
        # Only look above the battlements: the last mostly-sky row.
        rows = np.where(sky.mean(1) > 0.5)[0]
        band = np.zeros(sky.shape, np.uint8)
        if len(rows):
            band[: max(rows.max() - n // 30, 0)] = 255
        white = ((s < cfg.bird_rel_s * ms) & (v > cfg.bird_rel_v * mv)).astype(np.uint8) * 255 & band
        white = cv2.morphologyEx(white, cv2.MORPH_OPEN, _ellipse(3))
        white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, _ellipse(n // 48))
        count = 0
        min_a, max_a = cfg.min_bird_area * n * n, cfg.max_bird_area * n * n
        marks = None
        for b in _blobs(white, min_a, fill=False):
            if b.solidity >= cfg.cloud_min_solidity:
                continue  # a cloud
            x, y, w, h = b.box
            if cfg.edge_bird_needs_wingtip and tile is not None and (
                    x <= 1 or y <= 1 or x + w >= n - 1):
                if marks is None:
                    marks = wingtip_marks(tile)
                if not any(mx < x + w and x < mx + mw and my < y + h and y < my + mh for mx, my, mw, mh in marks):
                    continue  # the cut-off edge of a cloud
            if b.area <= max_a:
                count += 1
                dets.append(Detection("bird", b.box, round(b.solidity, 2)))
                continue
            # Birds overlapping a cloud: open away the thin wings to recover
            # the cloud, and count the wing-shaped leftovers.
            body = cv2.dilate(cv2.morphologyEx(b.mask * 255, cv2.MORPH_OPEN, _ellipse(n // 10)), _ellipse(n // 40))
            rest = cv2.morphologyEx((b.mask * 255) & ~body, cv2.MORPH_OPEN, _ellipse(3))
            for p in _blobs(rest, cfg.min_split_bird_area * n * n, fill=False):
                if p.solidity < cfg.cloud_min_solidity:
                    count += 1
                    dets.append(Detection("bird", p.box, round(p.solidity, 2)))
        return count, white
