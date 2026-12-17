"""Build the layer 1 security test data on real very-high-resolution images (``test_data_vhr/``).

Phase 2 version of ``generate_eurosat_scenes.py``. Same 13 guide scenes, 35 edge cases,
keys, policy, ledger and expected results as ``generate_test_dataset.py``: only the
pictures change. Each synthetic picture is replaced by a 256 x 256 crop of a real satellite
image from the lab's phase 2 feed (``lab/services/ground/feed_images.txt``: GDD test-split
xBD and fMoW reals, Maxar WorldView, about 0.5 m per pixel), taken at the image's OWN
resolution. Nothing is resized: Phase 1 enlarged 64 px EuroSAT tiles x4, and the v5
detector reads such enlargement as tampering (outputs/experiment/v5_upscale_test.json), so
these scenes can also go through layer 2. Cases that are deliberately not pictures (empty
file, text renamed .png, random bytes, decompression-bomb header, 7000 x 6000 bilevel PNG)
are unchanged.

The manifest metadata (sensor, place, time) is the guide's, not the image's real
acquisition. The keys are the same disposable test keys, so the signing is emulated, as the
challenge allows. Image sources: xBD (CC BY-NC-SA 4.0) and fMoW, through the GDD dataset;
``sources.json`` lists the image and crop behind each generator seed.

    python -m src.security.generate_vhr_scenes
    python src/security/run_security_cases.py --data-dir src/security/test_data_vhr \
        --results-dir src/security/test_results_vhr
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from PIL import Image

from src.security import generate_test_dataset as gt

GDD_DIR = "data/raw/gdd"
FEED = "lab/services/ground/feed_images.txt"
SOURCES: dict[int, dict] = {}   # graine de l'image synthetique remplacee -> image et recadrage utilises


def crop_picker(gdd_dir: Path, feed: Path):
    pool = feed.read_text(encoding="utf-8").split()
    if not pool:
        raise FileNotFoundError(f"empty feed list: {feed}")

    def vhr_image(seed: int, size: int = 256) -> Image.Image:
        """Meme role que gt.make_scene_image : une image tiree au sort par graine, recadrage
        size x size a la resolution d'origine (aucun reechantillonnage), deterministe."""
        rng = random.Random(seed)
        rel = pool[rng.randrange(len(pool))]
        img = Image.open(gdd_dir / rel).convert("RGB")
        w, h = img.size
        if w < size or h < size:
            raise ValueError(f"{rel} is {w}x{h}, smaller than the {size} px scene")
        x, y = rng.randrange(w - size + 1), rng.randrange(h - size + 1)
        SOURCES[seed] = {"image": rel, "crop_xywh": [x, y, size, size]}
        return img.crop((x, y, x + size, y + size))

    return vhr_image


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gdd_dir", default=GDD_DIR)
    ap.add_argument("--feed", default=FEED)
    a = ap.parse_args()
    # Le generateur d'origine lit ces globales a l'appel : on ne change que la source des images
    # et le dossier de sortie (test_data reste le livrable de la phase 1).
    gt.OUT = gt.ROOT / "test_data_vhr"
    gt.make_scene_image = crop_picker(Path(a.gdd_dir), Path(a.feed))
    gt.LEDGER_PICTURE = gt.encode(gt.make_scene_image(99), "PNG")
    code = gt.main()
    if code:
        return code
    md = gt.OUT / "CASES.md"
    md.write_text(md.read_text(encoding="utf-8").replace(
        "# Synthetic test cases", "# Security test cases on real very-high-resolution images").replace(
        "Built by `generate_test_dataset.py`.",
        "Built by `generate_vhr_scenes.py` (pictures: 256 x 256 crops of real xBD / fMoW satellite images "
        "at their own resolution, never resized; the image and crop behind each generator seed are listed in "
        "`sources.json`)."), encoding="utf-8", newline="\n")
    (gt.OUT / "sources.json").write_text(json.dumps({str(k): v for k, v in sorted(SOURCES.items())}, indent=2) + "\n",
                                         encoding="utf-8", newline="\n")
    print(f"{len(SOURCES)} crops of real VHR images used")
    return 0


if __name__ == "__main__":
    sys.exit(main())
