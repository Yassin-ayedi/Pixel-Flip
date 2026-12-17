"""Producer: the emulated satellite feed of the ground segment.

Every INTERVAL seconds it takes a very-high-resolution satellite image the detector never
saw (feed_images.txt: GDD test-split xBD and fMoW reals, Maxar WorldView, about 0.5 m per
pixel, 256-1023 px), saves it as PNG (lossless) in the spool outbox, with its acquisition
metadata, for the signing station. It holds no key and signs nothing.

Images are published at their own resolution and never resized: enlarging or shrinking
leaves resampling traces the detector reads as tampering. Anything larger than MAX_SIDE is
cropped (a ground segment cuts a scene into products the receiver can analyse in time).
Phase 1 published 64 x 64 EuroSAT tiles (unseen_tiles.txt).
"""
from __future__ import annotations

import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

IMAGES = Path(os.environ.get("IMAGES_DIR", "/data/gdd"))
OUTBOX = Path(os.environ.get("OUTBOX", "/spool/outbox"))
INTERVAL = float(os.environ.get("INTERVAL", "30"))
MAX_SIDE = 1024
SENSOR_ID = os.environ.get("SENSOR_ID", "WV-VHR")
# Area of the emulated region (Bavaria): every product gets a position inside it. The
# images come from elsewhere: GDD keeps no usable georeference, so the place is emulated.
LAT0, LON0, SPREAD = 48.20, 11.60, 0.25
FEED_LIST = os.environ.get("FEED_LIST", "feed_images.txt")
IMAGES_LIST = Path(__file__).with_name(FEED_LIST).read_text(encoding="utf-8").split()
# The feed loops. Each new round shows every image in another orientation: a lossless 90-degree
# rotation or flip (a pure permutation of the pixels, no resampling), so the receiver does not
# see a byte-identical or visually identical replay. 8 orientations x 1,049 images ~ 70 h of feed.
ORIENTATIONS = [("as-is", None), ("rot90", Image.Transpose.ROTATE_90), ("rot180", Image.Transpose.ROTATE_180),
                ("rot270", Image.Transpose.ROTATE_270), ("flip-lr", Image.Transpose.FLIP_LEFT_RIGHT),
                ("flip-tb", Image.Transpose.FLIP_TOP_BOTTOM), ("transpose", Image.Transpose.TRANSPOSE),
                ("transverse", Image.Transpose.TRANSVERSE)]


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def load_product(rel: str) -> Image.Image:
    img = Image.open(IMAGES / rel).convert("RGB")
    w, h = img.size
    if max(w, h) > MAX_SIDE:                          # centre crop, no resampling
        x, y = (w - min(w, MAX_SIDE)) // 2, (h - min(h, MAX_SIDE)) // 2
        img = img.crop((x, y, x + min(w, MAX_SIDE), y + min(h, MAX_SIDE)))
    return img


def produce_one(rng: random.Random, seq: int, src: str, orientation: int = 0) -> str:
    now = utc_now()
    image_id = f"VHR-{now:%Y%m%dT%H%M%S}-{seq:05d}"
    tmp = OUTBOX / f".{image_id}.png"
    img = load_product(src)
    name, op = ORIENTATIONS[orientation]
    if op is not None:
        img = img.transpose(op)
    img.save(tmp, format="PNG")
    meta = {
        "image_id": image_id,
        "observed": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sensor_id": SENSOR_ID,
        "latitude": round(LAT0 + rng.uniform(-SPREAD, SPREAD), 5),
        "longitude": round(LON0 + rng.uniform(-SPREAD, SPREAD), 5),
        "source_image": src,
        "orientation": name,
    }
    (OUTBOX / f"{image_id}.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    tmp.rename(OUTBOX / f"{image_id}.png")          # the PNG appears last: the job is complete
    return f"{image_id}  {src} [{name}]  {img.size[0]}x{img.size[1]}  ({meta['latitude']}, {meta['longitude']})"


if __name__ == "__main__":
    OUTBOX.mkdir(parents=True, exist_ok=True)
    rng = random.Random()
    # A fixed shuffled order per round, and the position is kept in the spool volume across
    # restarts. (Drawing with replacement sent the same image twice, which the receiver rightly
    # rejected as REPLAY_CONTENT: real sensors never repeat bytes.)
    n = len(IMAGES_LIST)
    pos_file = OUTBOX.parent / f"producer_position_{Path(FEED_LIST).stem}"   # one position per list
    seq = int(pos_file.read_text()) if pos_file.exists() else 0
    print(f"producer: {len(IMAGES_LIST)} unseen images ({FEED_LIST}), starting at #{seq}, one product every {INTERVAL:.0f} s",
          flush=True)
    while seq < n * len(ORIENTATIONS):
        rnd, i = divmod(seq, n)
        order = IMAGES_LIST[:]
        random.Random(2026 + rnd).shuffle(order)     # round 0 keeps the original order (seed 2026)
        if i == 0 and seq:
            print(f"producer: round {rnd + 1}, orientation {ORIENTATIONS[rnd][0]}", flush=True)
        print(f"produced  {produce_one(rng, seq + 1, order[i], rnd)}", flush=True)
        seq += 1
        pos_file.write_text(str(seq))
        time.sleep(INTERVAL)
    print("producer: every image has been published in all 8 orientations; stopping", flush=True)
