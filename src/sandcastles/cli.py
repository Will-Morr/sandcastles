"""Command line: ``sandcastles score photo.jpg``."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from .model import Castle
from .scoring import score


def _cmd_score(a) -> int:
    import cv2

    from .pipeline import CastleReader
    from .report import save_review
    from .vision.config import VisionConfig

    cfg = VisionConfig.from_json(a.config) if a.config else VisionConfig()
    res = CastleReader(cfg).read(a.photo)
    print(res.castle.ascii())
    print()
    print(res.score.report())

    out = Path(a.out) if a.out else Path(a.photo).with_name(Path(a.photo).stem + "_score.png")
    save_review(res, out)
    print(f"\nReview image: {out}")
    if a.json:
        res.castle.save(a.json)
        print(f"Castle JSON:  {a.json}  (fix any mistakes, then: sandcastles rescore {a.json})")
    if a.debug:
        from .debug import annotate_photo, contact_sheet

        d = Path(a.debug)
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / "photo.jpg"), annotate_photo(res))
        cv2.imwrite(str(d / "tiles.jpg"), contact_sheet(res))
        (d / "info.json").write_text(json.dumps(res.info, indent=2))
        print(f"Debug output: {d}/")
    return 0


def _cmd_rescore(a) -> int:
    castle = Castle.load(a.castle)
    print(castle.ascii())
    print()
    print(score(castle).report())
    return 0


def _cmd_tiles(a) -> int:
    """Dump upright tile crops + readings: material for tuning or training."""
    import cv2

    from .pipeline import CastleReader

    res = CastleReader().read(a.photo)
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    stem = Path(a.photo).stem
    for c in res.cells:
        name = f"{stem}_r{c.row}c{c.col}"
        cv2.imwrite(str(d / f"{name}.png"), c.image)
        rd = c.reading
        (d / f"{name}.json").write_text(json.dumps({
            "sky": rd.sky, "lo": rd.lo, "hi": rd.hi, "stars": rd.stars, "shells": rd.shells,
            "shovels": rd.shovels, "buckets": rd.buckets, "birds": rd.birds,
            "detections": [{"label": x.label, "box": x.box, "score": x.score} for x in rd.detections],
        }, indent=1))
    print(f"wrote {len(res.cells)} tiles to {d}/")
    return 0


FIELDS = ["sky", "lo", "hi", "stars", "shells", "shovels", "buckets", "birds"]


def compare(got: Castle, want: Castle) -> list[str]:
    """Per-tile differences between a read castle and hand labels."""
    g = {(r, c): t for r, c, t in got.tiles()}
    w = {(r, c): t for r, c, t in want.tiles()}
    errs = [f"{rc}: tile read but not labelled" for rc in sorted(g.keys() - w.keys())]
    errs += [f"{rc}: labelled tile not found" for rc in sorted(w.keys() - g.keys())]
    for rc in sorted(g.keys() & w.keys()):
        for f in FIELDS:
            a, b = getattr(g[rc], f), getattr(w[rc], f)
            if f == "stars":
                a, b = sorted(a), sorted(b)
            if a != b:
                errs.append(f"{rc} {f}: read {a}, expected {b}")
    return errs


def labelled_photos(folder: str | Path) -> list[tuple[Path, Path]]:
    """(photo, label) pairs in a folder: x.jpg with x.json, or several views
    x_1.jpg, x_2.jpg ... of one castle sharing x.json."""

    out = []
    for photo in sorted(Path(folder).iterdir()):
        if photo.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        label = photo.with_suffix(".json")
        if not label.exists():
            label = photo.with_name(re.sub(r"_\d+$", "", photo.stem) + ".json")
        if label.exists():
            out.append((photo, label))
    return out


def castle_id(label: Path) -> str:
    """Which physical castle a label file describes: its "castle" field, else its name."""
    return json.loads(Path(label).read_text()).get("castle", Path(label).stem)


def photo_id(photo: Path) -> str:
    """A photo's name for reports and holdout: its stem, or for a vote
    (<id>/photo.jpg) the vote id."""
    photo = Path(photo)
    return photo.parent.name if photo.stem == "photo" else photo.stem


def labelled_votes(labels: str | Path, photos: str | Path) -> list[tuple[Path, Path]]:
    """(photo, label) pairs for labels named after vote ids (labels/votes/<id>.json)
    whose photos sit in a local copy of the votes (<photos>/<id>/photo.jpg)."""
    return [(p, lab) for lab in sorted(Path(labels).glob("*.json"))
            if (p := Path(photos) / lab.stem / "photo.jpg").exists()]


def _cmd_eval(a) -> int:
    """Score every labelled photo in a folder against its labels."""
    from .pipeline import CastleReader
    from .vision.config import VisionConfig

    reader = CastleReader(VisionConfig.from_json(a.config) if a.config else None)
    bad = 0
    pairs = labelled_votes(a.folder, a.photos) if a.photos else labelled_photos(a.folder)
    from . import tiledb
    from .vision import numerals, tilenum

    photos_of: dict[str, set[str]] = {}
    for photo, label in pairs:
        photos_of.setdefault(castle_id(label), set()).add(photo_id(photo))
    held = (numerals.HOLDOUT, tilenum.HOLDOUT, tiledb.HOLDOUT)
    identified = total_tiles = 0
    for photo, label in pairs:
        want = Castle.load(label)
        for h in held:
            h.clear()
        if a.holdout:  # leave this whole castle (every photo of it) out of everything learned
            cid = castle_id(label)
            numerals.HOLDOUT.update(photos_of[cid])
            tilenum.HOLDOUT.update(photos_of[cid])
            tiledb.HOLDOUT.add(cid)
        try:
            res = reader.read(photo)
        except Exception as e:  # noqa: BLE001 - report and keep going
            print(f"{photo_id(photo)}: ERROR {e}")
            bad += 1
            continue
        identified += sum(c.source == "table" for c in res.cells)
        total_tiles += len(res.cells)
        errs = compare(res.castle, want)
        exp = score(want).total
        ok = not errs and res.score.total == exp
        bad += not ok
        print(f"{photo_id(photo)}: {'ok ' if ok else 'BAD'} read {res.score.total}, expected {exp}, {len(errs)} tile errors")
        for e in errs:
            print(f"    {e}")
        # How each wrong tile was identified: the quickest clue to why it's wrong.
        by_pos = {(c.row, c.col): c for c in res.cells}
        for pos in dict.fromkeys(tuple(map(int, m)) for m in re.findall(r"\((\d+), (\d+)\)", "\n".join(errs))):
            if pos in by_pos:
                print(f"      = {by_pos[pos].describe()}")
    for h in held:
        h.clear()
    print(f"{bad} of {len(pairs)} photo(s) wrong; {identified} of {total_tiles} tiles taken from the known-tile table")
    return 1 if bad else 0


def _device_kind(ua: str) -> str:
    if "iPhone" in ua or "iPad" in ua:
        return "iOS"
    if "Android" in ua:
        return "Android"
    if "Mobile" in ua:
        return "other mobile"
    return "desktop" if ua else "unknown"


def _cmd_stats(a) -> int:
    """Summarise who uses the web app: uploads, distinct visitors, days, devices, votes."""
    from collections import Counter, defaultdict

    root = Path(a.data_dir)

    def metas(sub: str) -> list[dict]:
        out = []
        for m in sorted((root / sub).glob("*/meta.json")):
            try:
                out.append(json.loads(m.read_text()))
            except (OSError, json.JSONDecodeError):
                continue
        return out

    ups, votes = metas("uploads"), metas("feedback")

    def who(v: dict) -> str | None:
        return v.get("client_id") or v.get("ip_ua_hash")

    visitors = Counter(who(u.get("visitor", {})) for u in ups)
    visitors.pop(None, None)
    ok = sum(u.get("error") is None for u in ups)
    print(f"uploads: {len(ups)} ({ok} scored, {len(ups) - ok} no castle found)")
    print(f"distinct visitors: {len(visitors)} (by browser id, else IP+browser hash); "
          f"distinct networks: {len({u.get('visitor', {}).get('ip_hash') for u in ups} - {None})}; "
          f"sessions: {len({u.get('visitor', {}).get('session_id') for u in ups} - {None})}")
    if visitors:
        returning = sum(1 for vid in visitors
                        if len({u["received"][:10] for u in ups if who(u.get("visitor", {})) == vid}) > 1)
        print(f"returning visitors (seen on 2+ days): {returning}; "
              f"uploads per visitor: median {sorted(visitors.values())[len(visitors) // 2]}, max {max(visitors.values())}")
    by_day: dict[str, list] = defaultdict(list)
    for u in ups:
        by_day[u["received"][:10]].append(u)
    if by_day:
        print("\nday         uploads  visitors")
        for day in sorted(by_day)[-a.days:]:
            us = by_day[day]
            print(f"{day}  {len(us):7d}  {len({who(u.get('visitor', {})) for u in us} - {None}):8d}")
    dev = Counter(_device_kind(u.get("visitor", {}).get("user_agent", "")) for u in ups)
    tz = Counter(u.get("visitor", {}).get("device", {}).get("tz") or "?" for u in ups)
    ver = Counter(u.get("pipeline_version") for u in ups)
    if ups:
        print("\ndevices:", ", ".join(f"{k} {v}" for k, v in dev.most_common()))
        print("time zones:", ", ".join(f"{k} {v}" for k, v in tz.most_common(8)))
        print("pipeline versions:", ", ".join(f"{k} {v}" for k, v in sorted(ver.items(), key=str)))
    verdicts = Counter(v.get("verdict") for v in votes)
    print(f"\nvotes: {len(votes)} ({verdicts.get('good', 0)} good, {verdicts.get('bad', 0)} bad)"
          + (f"; {len(votes) / len(ups):.0%} of uploads get a vote" if ups else ""))
    return 0


def _cmd_audit(a) -> int:
    """Check the vision against the known-tile table on any photos, no labels needed:
    every tile identified by its number gets its vision reading compared with the
    table. Also lists tile numbers read that the table doesn't know yet."""
    from collections import Counter

    from . import tiledb
    from .pipeline import CastleReader

    found: set[Path] = set()
    for p in map(Path, a.photos):
        found |= set(p.rglob("*.jp*g")) if p.is_dir() else {p}
    photos = sorted(x.resolve() for x in found)
    reader = CastleReader()
    checked = Counter()
    wrong = Counter()
    unknown: Counter = Counter()
    for photo in photos:
        try:
            res = reader.read(photo)
        except Exception as e:  # noqa: BLE001 - report and keep going
            print(f"{photo}: ERROR {e}")
            continue
        for c in res.cells:
            if c.tile_id is None:
                continue
            known = tiledb.lookup(c.tile_id)
            if known is None:
                unknown[c.tile_id] += 1
                continue
            rd = c.reading
            for f in FIELDS:
                got, want = getattr(rd, f), getattr(known, f)
                if f == "stars":
                    got, want = sorted(got), sorted(want)
                checked[f] += 1
                if got != want:
                    wrong[f] += 1
                    if a.verbose:
                        print(f"{photo.name} tile {c.tile_id} r{c.row}c{c.col} {f}: vision {got}, table {want}")
    print(f"{len(photos)} photo(s); vision vs known-tile table, per field:")
    for f in FIELDS:
        if checked[f]:
            print(f"  {f:8s} {checked[f] - wrong[f]:4d}/{checked[f]:<4d} agree")
    if unknown:
        print("tile numbers read but not in the table (label these next): "
              + ", ".join(f"{n} (x{k})" for n, k in sorted(unknown.items())))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="sandcastles", description="Score a Sandcastles castle from a photo.")
    p.add_argument("-v", "--verbose", action="count", default=0,
                   help="log each photo's read (-v) and every tile's identification (-vv)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("score", help="read a photo and score it")
    s.add_argument("photo")
    s.add_argument("-o", "--out", help="review image path (default: <photo>_score.png)")
    s.add_argument("--json", help="also save the castle as editable JSON")
    s.add_argument("--debug", metavar="DIR", help="write pipeline debug images here")
    s.add_argument("--config", help="JSON file overriding VisionConfig values")
    s.set_defaults(fn=_cmd_score)

    r = sub.add_parser("rescore", help="score a (hand-corrected) castle JSON")
    r.add_argument("castle")
    r.set_defaults(fn=_cmd_rescore)

    t = sub.add_parser("tiles", help="dump upright tile crops and readings")
    t.add_argument("photo")
    t.add_argument("-o", "--out", default="tiles")
    t.set_defaults(fn=_cmd_tiles)

    e = sub.add_parser("eval", help="check every labelled photo in a folder (x.jpg + x.json)")
    e.add_argument("folder", nargs="?", default="tests/fixtures")
    e.add_argument("--config", help="JSON file overriding VisionConfig values")
    e.add_argument("--photos", help="labels are named by vote id; photos are in PHOTOS/<id>/photo.jpg")
    e.add_argument("--holdout", action="store_true",
                   help="leave each castle's own photos and labels out of everything learned (honest accuracy)")
    e.set_defaults(fn=_cmd_eval)

    au = sub.add_parser("audit", help="check the vision against the known-tile table on any photos")
    au.add_argument("photos", nargs="+", help="photos or folders (e.g. downloaded feedback votes)")
    au.add_argument("-v", "--verbose", action="store_true", help="list every disagreement")
    au.set_defaults(fn=_cmd_audit)

    st = sub.add_parser("stats", help="usage stats from the web app's saved uploads and votes")
    st.add_argument("data_dir", nargs="?", default="/var/lib/sandcastles",
                    help="the server's SANDCASTLES_DATA_DIR (or a local copy)")
    st.add_argument("--days", type=int, default=14, help="how many recent days to list")
    st.set_defaults(fn=_cmd_stats)

    a = p.parse_args(argv)
    if a.verbose:
        import logging

        logging.basicConfig(level=logging.DEBUG if a.verbose > 1 else logging.INFO,
                            format="%(levelname)s %(name)s: %(message)s")
        logging.getLogger("PIL").setLevel(logging.WARNING)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
