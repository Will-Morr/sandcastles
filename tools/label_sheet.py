"""Labelling aid: render a photo's tiles upright on one sheet, each marked with
its castle position (row, col; row 0 = bottom), the tile number the reader
sees, and what the pipeline currently reads, plus a draft label JSON to
correct by hand.

    uv run python tools/label_sheet.py PHOTO -o sheet.jpg --draft draft.json
"""

from __future__ import annotations

import argparse
import json
import sys

import cv2
import numpy as np

from sandcastles.pipeline import CastleReader

PX = 420


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("photo")
    ap.add_argument("-o", "--out", required=True, help="sheet image to write (.jpg)")
    ap.add_argument("--draft", help="also write the current reading as a label JSON draft")
    a = ap.parse_args()
    res = CastleReader().read(a.photo)
    rows = max(c.row for c in res.cells) + 1
    cols = max(c.col for c in res.cells) + 1
    gap, head = 10, 44
    sheet = np.full((rows * (PX + head + gap), cols * (PX + gap), 3), 30, np.uint8)
    for c in res.cells:
        t = cv2.resize(c.image, (PX, PX), interpolation=cv2.INTER_CUBIC)
        y0 = (rows - 1 - c.row) * (PX + head + gap)
        x0 = c.col * (PX + gap)
        sheet[y0 + head : y0 + head + PX, x0 : x0 + PX] = t
        num = "?" if c.number is None else str(c.number)
        tag = f"r{c.row} c{c.col}  #{num}" + ("  (known)" if c.source == "table" else "")
        cv2.putText(sheet, tag, (x0 + 6, y0 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 230, 255), 2, cv2.LINE_AA)
    cv2.imwrite(a.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if a.draft:
        d = res.castle.to_dict()
        by_rc = {(c.row, c.col): c for c in res.cells}
        for t in d["tiles"]:
            c = by_rc.get((t["row"], t["col"]))
            if c is not None and c.number is not None and "number" not in t:
                t["number"] = c.number
        d = {"note": "DRAFT from the pipeline: check every tile against the photo.", **d}
        with open(a.draft, "w") as f:
            json.dump(d, f, indent=1)
            f.write("\n")
    print(f"{len(res.cells)} tiles; total now {res.score.total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
