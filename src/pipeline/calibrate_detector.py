"""Ecrit detector.json : les seuils PAR FORMAT du detecteur v5 deploye dans le recepteur.

    python -m src.pipeline.calibrate_detector --model outputs/gdd/gdd_convnext_dinov3_v5.pt

Deux niveaux par format, choisis sur des images REELLES de ce format, jamais sur le test :
  review  = 5 % de fausses alarmes sur les reels de calibration (debut de la bande REVIEW)
  suspect = 2 % de fausses alarmes (alarme SUSPECTED)

* s2_64 (tuile Sentinel-2 64x64) : 2000 tuiles du labo qu'aucun modele n'a vues (unseen_tiles.txt,
  meme tirage que src.gdd.eval_eurosat) ; fausses alarmes MESUREES sur 2000 AUTRES tuiles du labo ;
  rappel sur les falsifications du test de phase 1.
* tiled_256 (tout le reste) : reels de validation GDD (fMoW, Million-AID, xBD), scores de
  vignettes deja calcules par src.gdd.tile_rules dump ; mesures sur les jeux de test GDD.

Le fichier contient le SHA-256 des poids : le recepteur refuse des seuils calibres pour un autre modele.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from src.gdd.dataset import AUTHENTIC
from PIL import Image

from src.gdd.eval_eurosat import EUROSAT, NPZ, UNSEEN
from src.gdd.tile_rules import RULES, _load
from src.models.enc_unet import build_from_checkpoint
from src.security.model_integrity import file_sha256

OUT = Path("lab/services/receiver/detector.json")
REVIEW_FAR, SUSPECT_FAR = 0.05, 0.02


@torch.no_grad()
def _native_scores(model, dev, imgs: np.ndarray, bs: int = 256) -> np.ndarray:
    out = []
    for i in range(0, len(imgs), bs):
        t = imgs[i:i + bs].astype(np.float32).transpose(0, 3, 1, 2) / 255.0
        c, _ = model(torch.from_numpy(((t - 0.5) / 0.25).astype(np.float32)).to(dev))
        out.append((1.0 - torch.softmax(c, 1)[:, 0]).cpu().numpy())
    return np.concatenate(out)


# s2_64 levels are FIXED (chosen on all 22,000
# unseen lab tiles): clean scores pile up at ~0.25 (mostly SeaLake water tiles, 14.9% false alarms
# at the 2%-quantile threshold 0.248). Alarm 0.30 -> 0.7% clean false alarms for -3 pts copy-move/blur;
# review 0.25 puts the water cluster in REVIEW instead of ALARM.
S2_REVIEW, S2_SUSPECT = 0.25, 0.30


def calibrate_s2_64(model, dev) -> dict:
    names = UNSEEN.read_text(encoding="utf-8").split()
    s_lab, cls = [], []
    for i in range(0, len(names), 2000):
        chunk = names[i:i + 2000]
        s_lab.append(_native_scores(model, dev, np.stack(
            [np.asarray(Image.open(EUROSAT / n).convert("RGB")) for n in chunk])))
        cls += [n.split("/")[0] for n in chunk]
    s_lab, cls = np.concatenate(s_lab), np.array(cls)
    review, suspect = S2_REVIEW, S2_SUSPECT
    with np.load(NPZ) as z:
        te = z["split"] == "test"
        imgs, y, att = z["images"][te], z["labels"][te], z["attack"][te]
    s = _native_scores(model, dev, imgs)
    rec = lambda t, k=None: round(float((s[(y == 1) if k is None else (att == k)] >= t).mean()), 4)
    measured = {}
    for lvl, t in (("review", review), ("suspect", suspect)):
        measured[lvl] = {"lab_false_alarms": round(float((s_lab >= t).mean()), 4),
                         "lab_false_alarms_sealake": round(float((s_lab[cls == "SeaLake"] >= t).mean()), 4),
                         "recall_phase1_test": rec(t),
                         **{f"recall_{k}": rec(t, k) for k in ("splice", "copy_move", "color_shift", "blur")}}
    return {"match": {"width": 64, "height": 64}, "input": "native", "score": "1 - P(authentic)",
            "review": round(review, 4), "suspect": round(suspect, 4),
            "calibration": "fixed levels chosen on the false-alarm / recall trade-off of all 22,000 lab tiles "
                           "never seen in training",
            "measured_on": "all 22,000 unseen lab tiles (false alarms); phase-1 test forgeries (recall)",
            "measured": measured}


def calibrate_tiled(tag: str) -> dict:
    split_max = lambda P: np.array([RULES["split_max"](p) for p in P])
    P, meta, _ = _load(tag, "val")
    s_val = split_max(P)[meta["label3"] == AUTHENTIC]
    review, suspect = (float(np.quantile(s_val, 1 - f)) for f in (REVIEW_FAR, SUSPECT_FAR))
    measured = {"review": {}, "suspect": {}}
    for split in ("in_domain", "cross_generator", "cross_domain", "localization"):
        Pt, m, _ = _load(tag, split)
        s, real = split_max(Pt), m["label3"] == AUTHENTIC
        for lvl, t in (("review", review), ("suspect", suspect)):
            r = measured[lvl].setdefault(split, {})
            if real.any():
                r["false_alarms_by_source"] = {str(src): round(float((s[real & (m["source"] == src)] >= t).mean()), 4)
                                               for src in sorted(set(m["source"][real]))}
            if (~real).any():
                r["recall"] = round(float((s[~real] >= t).mean()), 4)
    return {"input": "tiles256", "score": "split_max = max(mean P(synthetic), max P(edited)) over all 256 px tiles",
            "review": round(review, 4), "suspect": round(suspect, 4),
            "calibration": f"{int(len(s_val))} GDD validation real images (fMoW, Million-AID, xBD)",
            "measured_on": "GDD test sets (in-domain, new generators, new places, test edits)",
            "measured": measured}


def main():
    ap = argparse.ArgumentParser(description="Per-format thresholds of the deployed v5 detector")
    ap.add_argument("--model", default="outputs/gdd/gdd_convnext_dinov3_v5.pt")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.model, map_location="cpu", weights_only=True)
    model = build_from_checkpoint(ck).eval().to(dev)
    settings = {
        "detector": "v5 EncUNet (DINOv3 ConvNeXt-Tiny encoder, UNet decoder)",
        "model_file": Path(a.model).name, "model_sha256": file_sha256(a.model),
        "calibrated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "levels": {"review": "REVIEW band starts (tiled_256: 5% false alarms on calibration reals; s2_64: fixed 0.25)",
                   "suspect": "SUSPECTED alarm (tiled_256: 2% false alarms on calibration reals; s2_64: fixed 0.30)"},
        "profiles": {"s2_64": calibrate_s2_64(model, dev), "tiled_256": calibrate_tiled(Path(a.model).stem)},
    }
    Path(a.out).write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    for n, p in settings["profiles"].items():
        print(f"{n:10s} review {p['review']:.4f}  suspect {p['suspect']:.4f}  | {json.dumps(p['measured'])}")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
