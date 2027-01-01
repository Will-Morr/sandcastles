> [!WARNING]
> **VIBE CODE WARNING.** This project was written almost entirely by an AI coding assistant, with a human checking the results rather than every line. Its colour thresholds are tuned on just four photos. It reads three of them exactly, but expect misreads on other lighting, cameras and table colours. Check the review image before trusting a score.

<img src="assets/icon.svg" width="64" height="64" alt="">

# sandcastles

Score a **Sandcastles** castle (Pandasaurus Games, 2026) from a photo, using a classical computer-vision pipeline built on OpenCV, with no ML models or cloud calls. It writes a review image so you can check the score at a glance.

![review image](examples/castle_02_score.png)

```bash
uv sync
uv run sandcastles score photo.jpg              # prints the breakdown, writes photo_score.png
uv run sandcastles score photo.jpg --json c.json --debug dbg/
uv run sandcastles rescore c.json               # re-score after fixing a misread by hand
uv run sandcastles tiles photo.jpg -o tiles/    # dump upright tile crops + readings
```

From Python:

```python
from sandcastles import read_castle
res = read_castle("photo.jpg")
res.score.total, res.score.parts, res.castle.to_dict()
```

## Web app

Live at **https://bot.willmorrison.net**. A phone-friendly page: take a photo, get the total and the review image, then share it.

```bash
uv run --extra web sandcastles-web          # http://localhost:8000
```

Every scored photo is kept as future training data in `$SANDCASTLES_DATA_DIR/uploads/<time>-<id>/`, including photos where no castle was found:
- `photo.jpg` is the upload, re-encoded so EXIF, GPS and camera data are dropped.
- `meta.json` holds the pipeline version, the full reading (or the error), and a rough, anonymous `visitor` fingerprint for usage stats:
  - `client_id`: a random id the browser keeps in localStorage;
  - `session_id`: one per page load;
  - `ip_ua_hash` and `ip_hash`: salted SHA-256 hashes. The salt is a random secret in `$SANDCASTLES_DATA_DIR/.visitor_salt`, and the raw IP is never written.
  - the user agent and `Accept-Language`;
  - device hints the page reports: screen, pixel ratio, viewport, time zone, language and touch.

Saving stops when 50,000 uploads are kept or the disk has under 2 GB free. Scoring keeps working either way. The page footer tells users that photos are kept.

`uv run sandcastles stats /var/lib/sandcastles` (on the server, or on a local copy) summarises the data. It shows uploads, distinct and returning visitors, a per-day table, devices, time zones, pipeline versions and votes.

A **good** or **bad** vote also saves a folder in `$SANDCASTLES_DATA_DIR/feedback/<time>-<id>-<good|bad>/`:

| File | Contents |
|---|---|
| `photo.jpg` | the upload, re-encoded (rotation applied; EXIF, GPS and camera data dropped) |
| `review.jpg` | the review image the server produced for it |
| `meta.json` | everything needed to reproduce and judge the result (below) |

`meta.json` holds:
- **The vote:** `verdict`, the user's optional `correct_total` and `note`, and `scored_total`.
- **Provenance:** `build` (git commit, dirty flag, commit time, branch, deploy time), `runtime` (Python, OpenCV, NumPy and Pillow versions), and the full vision `config` plus its `config_hash`.
- **The result:** the server re-reads the photo when the vote arrives, so `result` always matches this photo and this commit. It has the score breakdown, window rows, starfish pairs, and per tile its position, corners, reading and every detection box. If the photo couldn't be read, `error` explains why, and the photo is still kept.
- **The photo and client:** `photo` (upload size, SHA-256 hash, size in pixels, file type) and `client` (browser user agent, the reading the browser saw and which build produced it, and whether that matches the server's), the `upload_id` it votes on, and the same `visitor` fingerprint. IP addresses are not stored.

`deploy/deploy.sh` writes the commit into `build.json` on the server, so `/healthz` and every vote show what's deployed. On the server the data lives in `/var/lib/sandcastles`; pull it with:

```bash
rsync -az root@host:/var/lib/sandcastles/feedback/ feedback_data/
rsync -az root@host:/var/lib/sandcastles/uploads/ uploads_data/
```

Bad votes with a correct total are the ones to label and add to `tests/fixtures/`. One photo is scored at a time; each takes about 0.3 s on a laptop (0.65 s on a 1-CPU server) and under 200 MB.

To deploy on a server with Python 3.12 and Caddy, run `deploy/deploy.sh root@host`. It installs the app to `/srv/sandcastles` and runs it as a systemd service on `127.0.0.1:8090`. Then point a Caddy site at it:

```
sandcastles.example.com {
    request_body { max_size 30MB }
    reverse_proxy localhost:8090
}
```

## Taking the photo

Shoot from roughly overhead, from any side of the table: the pipeline works out which way is up. Get the whole castle in frame, on a darker surface than the tiles, with even light. Ordinary phone resolution and JPEG quality are plenty.

### Computer vision steps

Under the score, **Show computer vision steps** opens a panel with an image for each stage of the pipeline:
1. tile mask
2. square tiles and the fitted grid
3. occupied cells and which way is up
4. rectified tiles
5. colour features
6. window slots
7. final reading
8. tile identification: each tile's printed number as read, its closest known look, the rule that decided it (border colour), and where the colour reading disagrees with the table

It posts the photo again to `/api/steps`, which runs `CastleReader.read(img, debug=True)` and renders `sandcastles.debug.steps`. Use it to see which stage went wrong on a bad read.

### Debug logging

Every tile records `why` it was identified (or not), alongside `number_read`, `number_dist`, `look`, `tile_id` and `source`. The possible values:
- `number+look`, `clear number`, `look overruled number`;
- `look, no number`, `look, weak number`;
- `look+contents`, `duplicate number`, `unidentified`, `starter`.

Each tile also records the vision's own reading (`vision`), and `disagree` lists where that differs from the table, e.g. `lo 3>4`. Disagreements point to a wrong identification or a vision bug. `info` adds per-stage `timing_ms`, counts of each `why`, `from_table` and `vision_disagrees`. All of this is saved in every upload's and vote's `meta.json`.

The same shows up in logs (logger `sandcastles.pipeline`):
- `sandcastles -v score x.jpg` logs one line per photo, with timings and identification counts.
- `-vv` adds one line per tile:

  ```
  r0c1  #83 look overruled number number 88 d2.09  look 83 s1.00 m0.22    table
  r2c2  #13 number+look           number 13 d2.73  look 13 s1.00 m0.47    table  vision differs: stars yellow>none, buckets 0>1
  ```
- `sandcastles eval` prints that line under every wrong tile.
- The server logs one line per photo and vote to journald (`journalctl -u sandcastles`), without IPs. Set `SANDCASTLES_LOG_LEVEL=DEBUG` in the service to get the per-tile lines too.

## Known tiles

Every tile except the starter has a number printed at the bottom centre, and the same physical tiles turn up game after game. `src/sandcastles/data/tiles.json` maps tile number to contents: 59 tiles so far, built from the labelled photos by `tools/build_tile_db.py`.

For each tile the pipeline reads its number (`vision/tilenum.py`, a nearest-neighbour digit reader) and finds the closest-looking known tile (`tiledb.py`).
- If the two agree, or the number is read with high confidence, the tile counts as identified. Its table contents are used if its sky flag matches what the vision sees.
- If two tiles claim the same number, neither counts.
- Anything unidentified falls back to the vision reading.

Tested with each castle left out, on correctly placed tiles, none of the identifications were wrong. Whole-tile matching alone isn't safe: tiles missing from the table often look like a known one, because many sand tiles share artwork.

The tile table also gives ground truth on photos nobody labelled:
- `sandcastles audit <photos or folders>` compares the vision reading of every identified tile with the table, field by field.
- It also lists tile numbers it read that the table doesn't have yet. Label those next.

### Adding labels

Live votes are labelled in `labels/votes/<vote id>.json`, one file per vote, with the usual schema plus a `castle` id shared by every vote of the same castle. The vote photos themselves never go in the repo. To use them, copy the votes down and point the tools at the copy:
```bash
rsync -a --include='*/' --include='photo.jpg' --include='meta.json' --exclude='*' \
  root@137.184.223.114:/var/lib/sandcastles/feedback/ votes/
uv run python tools/label_sheet.py votes/<id>/photo.jpg -o sheet.jpg --draft draft.json   # labelling aid
SANDCASTLES_VOTES_DIR=votes uv run python tools/build_tile_db.py                            # same for the train_* scripts
uv run sandcastles eval labels/votes --photos votes --holdout
```

- Label whole castles in the usual JSON. Give every tile its `number`.
- For several photos of one castle, use one shared `board_x.json` with `board_x_1.jpg`, `board_x_2.jpg` …. Add `"castle": "<id>"` if the castle already has a label file under another name.
- Then rebuild the learned parts:
  ```bash
  uv run python tools/build_tile_db.py      # known-tile table + appearance references (fails on conflicting labels)
  uv run python tools/train_tile_numbers.py # digit examples + accuracy by confidence
  uv run python tools/train_numerals.py     # item numeral examples
  uv run sandcastles eval tests/fixtures/multiview --holdout   # honest: each castle left out of all of it
  ```

## Scoring rules

These come from the printed scoring card and the rulebook (pp. 9-12), and are implemented in `src/sandcastles/scoring.py`:

| Category | Rule |
|---|---|
| Windows | Each tile has 2 window rows, so a castle has 10. Each row scores by its window count: 0-4 → 0, 5-8 → 1, 9-11 → 2, 12-13 → 3, 14 → 4, 15+ → 5, +1 per window over 15 (the card's rule; the rulebook table stops at 5, see `WINDOW_BONUS_OVER_15`) |
| Birds | Total birds 1, 2, 3, 4, 5, 6, 7+ → 1, 1, 2, 3, 5, 8, 13 |
| Starfish | 3 per pair of same-colour starfish on orthogonally adjacent tiles (card shapes: diagonal 0, pair 3, L 6, square 12) |
| Starfish set | +5 for at least one starfish of every colour (rulebook p. 11) |
| Shells / shovels / buckets | 1 / 2 / 3 each |
| Sky tiles | 5 for having 5. Sky tiles drop onto the top sand tile in their column before scoring |
| Majorities | Not in the score: most shells +3, most shovels +2, most buckets +1, ties friendly. They need the other players' castles; `scoring.majority_bonuses` works them out from a list of counts |

## The pipeline

```
photo ─► tile mask ─► square blobs ─► lattice homography ─► occupied cells
      ─► rectify each tile ─► find "up" ─► read each tile ─► Castle ─► Score ─► review image
```

| Stage | Module | How |
|---|---|---|
| Segment | `vision/lattice.py` | Tiles are light sand or sky blue on a dark table. Holes are filled, and near-square blobs are kept as clean tiles. |
| Lattice | `vision/lattice.py` | Clean tiles are clustered into rows and columns, then a homography is fitted from lattice coordinates to pixels. This absorbs rotation, scale and perspective. Odd-shaped tiles (the starter) are found as occupied cells and snapped onto their edges. |
| Orientation | `vision/orient.py` | Sky bands vote for "up". A gravity check (no floating sand tiles, castle at most 5 tall) breaks ties and handles castles with no sky tiles. |
| Tile reading | `vision/features.py` | Each upright tile is brightness-normalised against its sand, then read. **Windows:** amber fill at the 2 × 4 fixed slots, with big amber shapes (the starter door) ignored. **Starfish:** per-colour blobs that are *spiky* (convexity defects). **Shells/buckets:** lavender plus white numeral. A bucket has a pale body under its rim; a golden shell is non-spiky yellow with a numeral. **Shovels:** orange-red blade with a "2", told apart from small red starfish by hue. **Birds:** white shapes on the sky that are not smooth convex clouds; birds overlapping a cloud are recovered with a morphological opening. |
| Report | `report.py` | The castle is rebuilt from the photo's own tiles, with starfish pair links, window-row chips and the breakdown. |

Every threshold is in `vision/config.py` (`VisionConfig`) and can be overridden with `--config overrides.json`. Detectors return `Detection`s, so any one of them can be swapped for a learned model, and `sandcastles tiles` dumps labelled crops to train one.

## Accuracy

`tests/fixtures/` holds seven hand-labelled photos with 117 tiles between them. Two came from live "bad" votes, on a dark table in warm light, and three (`castle_05`–`07`) were sent by a player. Check them all with `uv run sandcastles eval`, which lists every tile that differs from its labels. castle_01, 02 and 04 are read exactly. castle_03 still misses a small golden shell and two birds on odd-shaped sky tiles. castle_01 and 02 stay correct when rotated 90/180/270°, tilted, scaled 0.5×–1.5×, made ±15% brighter or darker, or saved as JPEG at quality 75. Heavy JPEG compression (quality 50) loses the small symbols.

`tests/fixtures/multiview/` holds 14 photos of three more castles, each taken from several angles, with one label file per castle (`board_a.json` etc.). Every photo of a castle should score the same, but they don't yet. Run `uv run sandcastles eval tests/fixtures/multiview` to see the misses:
- Board C (true total 45) reads exactly on 3 of 6 photos.
- Boards A and B vary by several points between photos.

With the known-tile table (the normal mode), all 14 read exactly, as do the 4 fixtures and the 18 labelled votes. The misses above are the honest figures, with each castle left out of the table.

`test_multiview_ratchet` stops the count of exact reads and the total error (with `--holdout`) from getting worse.

The colour thresholds are calibrated on these photos and one tile set's art, so **check the review image**. If something is misread, save `--json`, fix that tile, and run `rescore`. Adding a misread photo and its labels (`x.jpg` + `x.json`) to `tests/fixtures/` and running `sandcastles eval` is the way to tune further.

```bash
uv run pytest
```

## Changelog

The page footer and `/healthz` show the pipeline version (`PIPELINE_VERSION` in `pipeline.py`). Votes save it too.

- **0.8.2**: the known-tile table is complete: all 90 numbered tiles plus the starter (tile 25 turned up in a vote). 6 more votes were labelled by a sub-agent. Every one of the 51 labelled photos has the right total with the table. With each castle left out of everything learned, 48 of 51 totals are right and 45 are right on every tile.
- **0.8.1** (from three player reports)
  - The review image draws bird counts and item boxes from the scored contents, so it always matches the total. It used to show a bird the vision saw on a tile the table says has none.
  - Close appearance calls are settled by the vision's own reading: if exactly one of the near-equal known tiles has the windows and sky the vision saw, that's the tile (`look+contents`). This fixed cloudy sky tile 6 being read as tile 29, and a blurry photo missing tile 83's red star pair.
  - A white shape touching the tile's edge counts as a bird only if it has a black wing tip, so the cut-off edge of a cloud is no longer a bird.
- **0.8.0**
  - The known-tile table has 89 of the 90 numbered tiles; only tile 25 hasn't been photographed yet. Added 3 castles the player photographed (`castle_05`–`07`) and 6 more labelled votes, all labelled by sub-agents.
  - Identification:
    - A weakly read number no longer blocks a clear appearance match. This helps blurry and sideways shots.
    - A near-certain appearance match can overrule a clearly read number. That happened once in 290 clear reads: a clear "88" that was really 83.
    - When two tiles claim one number, the one that also looks like that tile keeps it.
  - With the table, all 45 known photos have the right total. One tile in a blurry vote has its windows split wrongly between rows, which doesn't change the score.
  - Honest results, with each castle left out of everything learned: fixtures 6 of 7 exact, multi-view 11 of 14 exact (error 8 points, down from 48), votes 21 of 24.
- **0.7.1**
  - Every known photo now reads exactly when its tiles are in the table: 4 fixtures, 14 multi-view photos and 18 labelled votes, 36 of 36.
  - Grid fit: a row or column with no cleanly separated tile no longer halves the grid spacing. This fixes the far-away `board_b_2`.
  - Tiles are now searched outward from the ones already found, so a tile two cells past the clean ones is still found.
  - The printed number stays the deciding evidence. Appearance alone identifies a tile only when no number could be read and the match is clear; on unseen castles that made no mistakes.
  - The table's contents are trusted even when the vision's sky call disagrees (pyramid art covers most of tiles 6 and 7). The starter tile takes its windows from the table too.
- **0.7.0**
  - 18 live votes were hand-labelled (7 castles) by sub-agents, following a written schema. The labels are in `labels/votes/`; the photos stay private on the server.
  - The known-tile table now has 83 tiles.
  - Birds fall back to black wing tips when no white gull shape is found. That takes birds from 61 to 67 right on the 70 labelled sky tiles.
  - Adds `eval --photos` for scoring vote labels against a local copy of the votes.
  - Honest results, with each castle left out of everything learned:
    - the 4 fixtures all read exactly;
    - multi-view error fell from 55 to 48 points;
    - the labelled votes: 11 of 18 exact, 16 points of error in total.
  - With the full table, 15 of the 18 votes score exactly.
- **0.6.1**
  - Yellow starfish colour is now judged relative to each tile's sand. Under warm light the sand itself fell in the yellow range, and two live votes scored 149 and 167 from fake starfish; they now read 41 and 36.
  - A yellow "starfish" overlapping a shell is treated as the golden shell's ridges.
  - On the 19 live votes, the vision now agrees with the known-tile table on 97% of starfish readings (77% before).
- **0.6.0**
  - Tiles are identified by their printed number and their appearance, and known tiles take their contents from the table of 59 labelled tiles.
  - With the full table, 15 of 18 labelled photos score exactly. The misses are one tile out of frame, one far-away shot, and one photo with a small tile error that still scores right.
  - With each castle held out, error on the multi-view photos is 56 points, against 58 before. That part grows as more tiles get labelled.
  - Adds `sandcastles audit`.
  - `eval --holdout` now leaves out whole castles.
  - The review image and UI were reworked for phones.
- **0.5.0**
  - Items are also read from their printed numeral (1 shell, 2 shovel, 3 bucket), using a nearest-neighbour shape classifier trained on the labelled photos (`vision/numerals.py`, rebuilt with `tools/train_numerals.py`).
  - A numeral picks up items the colour tests missed, such as small golden shells and shovels.
  - A "1" sitting on a yellow "starfish" turns it into a golden shell.
  - A clear numeral overrides the colour test's call.
  - `sandcastles eval --holdout` stops a photo from reading its own numeral examples. Holdout error on the multi-view photos fell from 73 to 58 points, and on the four fixtures from 3 to 1.
- **0.4.0**
  - Adds the rulebook's +5 starfish set bonus.
  - Adds a computer-vision steps panel on the page.
  - Numeral white is now judged relative to each tile's sand. It used to flood bright sand, and that distorted the items.
  - Shovel detection is recalibrated to match.
  - Adds the multi-view test photos.
- **0.3.0**: reads pale windows and bluish numerals; larger UI and a full-screen viewer.
- **0.2.0**: good/bad votes saved as training data with provenance; about 4× faster.
- **0.1.0**: first release.

