"""Command line: ``sandcastles score photo.jpg``."""

from __future__ import annotations

import argparse
import json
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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="sandcastles", description="Score a Sandcastles castle from a photo.")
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

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
