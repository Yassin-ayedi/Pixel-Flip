"""Evaluation du detecteur GDD, telle qu'il est deploye : pavage de l'image entiere en
vignettes 256 et score = MAXIMUM sur les vignettes (comme le recepteur du laboratoire).

    python -m src.gdd.evaluate_gdd --model outputs/gdd/gdd_unet_rgb.pt

Mesures, par jeu de test :
  * in-domain        : generateurs et retouches vus a l'entrainement
  * cross-generator  : generateurs JAMAIS vus  -> repetition de l'attaque surprise du jury
  * cross-domain     : images reelles d'autres sources -> fausses alarmes (2e critere de departage)
  * object-splice    : type de retouche tenu en reserve -> rappel sur une retouche inconnue
AUC (reel vs faux), rappel et fausses alarmes au seuil du modele, fausses alarmes PAR source.
Diagnostic du raccourci JPEG : on re-score le cross-generator en recompressant tout en JPEG ;
si l'AUC bouge beaucoup, le modele s'appuyait sur le format de fichier.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.models.enc_unet import build_from_checkpoint
from src.utils.metrics import auc_score, classification_metrics

ROOT = Path("data/raw/gdd")
OUT = Path("outputs/gdd")
Image.MAX_IMAGE_PIXELS = None


def load_model(path):
    """Charge un detecteur v1-v3 (ForensicUNet) ou v4b (EncUNet) sans telecharger de poids."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_from_checkpoint(ck)
    m.eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return m.to(dev), ck, dev


# --------------------------------------------------------------------------------------------
# Localisation (qualite du masque) -- non mesuree en v1-v3.
# Protocole aligne sur l'article GDD (arXiv 2611.31487, tableau 4) : F1 pixel par image, seuil
# fixe 0.5 ("Fixed") et meilleur seuil par image ("Best"), moyenne sur les images retouchees du
# test in-domain localization. On ajoute l'IoU a 0.5, le detail par type de retouche et la
# retouche tenue en reserve (object-splice) a part.
# --------------------------------------------------------------------------------------------
@torch.no_grad()
def mask_prob_map(model, dev, img: Image.Image, crop=256, bs=16) -> np.ndarray:
    """Carte de probabilite du masque sur TOUTE l'image : pavage 256 couvrant (dernier pave
    recale sur le bord), moyenne des recouvrements. Images < 256 : completees par reflexion."""
    a = np.asarray(img.convert("RGB"), np.float32)
    h0, w0 = a.shape[:2]
    if h0 < crop or w0 < crop:
        a = np.pad(a, ((0, max(0, crop - h0)), (0, max(0, crop - w0)), (0, 0)), mode="reflect")
    h, w = a.shape[:2]
    xs = list(range(0, w - crop + 1, crop)); ys = list(range(0, h - crop + 1, crop))
    if xs[-1] != w - crop: xs.append(w - crop)
    if ys[-1] != h - crop: ys.append(h - crop)
    boxes = [(x, y) for y in ys for x in xs]
    acc = np.zeros((h, w), np.float32); cnt = np.zeros((h, w), np.float32)
    for i in range(0, len(boxes), bs):
        chunk = boxes[i:i + bs]
        t = np.stack([a[y:y + crop, x:x + crop] for x, y in chunk]).transpose(0, 3, 1, 2) / 255.0
        t = torch.from_numpy(((t - 0.5) / 0.25).astype(np.float32)).to(dev)
        _, mk = model(t)
        p = torch.sigmoid(mk[:, 0]).cpu().numpy()
        for (x, y), pi in zip(chunk, p):
            acc[y:y + crop, x:x + crop] += pi; cnt[y:y + crop, x:x + crop] += 1
    return (acc / np.maximum(cnt, 1))[:h0, :w0]


def _f1_iou(pred: np.ndarray, gt: np.ndarray):
    tp = float(np.logical_and(pred, gt).sum()); fp = float(np.logical_and(pred, ~gt).sum())
    fn = float(np.logical_and(~pred, gt).sum())
    if tp + fp + fn == 0:
        return 1.0, 1.0
    return 2 * tp / (2 * tp + fp + fn), tp / (tp + fp + fn)


def eval_localization(model, dev, csv_name="test_indomain_localization.csv", limit=None,
                      holdout=("object-splice",)):
    rows = [r for r in csv.DictReader(open(ROOT / csv_name, encoding="utf-8"))
            if r.get("manipulation_type") and r.get("mask_filepath")]
    if limit:
        rows = rows[:limit]
    per, t0 = [], time.time()
    grid = np.linspace(0.05, 0.95, 19)
    for k, r in enumerate(rows):
        img = Image.open(ROOT / r["image_filepath"]).convert("RGB")
        gt = np.asarray(Image.open(ROOT / r["mask_filepath"]).convert("L").resize(img.size, Image.NEAREST)) > 127
        prob = mask_prob_map(model, dev, img)
        f1_fixed, iou_fixed = _f1_iou(prob >= 0.5, gt)
        f1_best = max(_f1_iou(prob >= t, gt)[0] for t in grid)
        per.append({"type": r["manipulation_type"], "f1_fixed": f1_fixed, "f1_best": f1_best,
                    "iou_fixed": iou_fixed})
        if (k + 1) % 100 == 0:
            print(f"    {csv_name}: {k + 1}/{len(rows)}  [{time.time() - t0:.0f}s]", flush=True)

    def agg(items):
        return {"n": len(items),
                "f1_fixed": round(float(np.mean([p["f1_fixed"] for p in items])), 4) if items else None,
                "f1_best": round(float(np.mean([p["f1_best"] for p in items])), 4) if items else None,
                "iou_fixed": round(float(np.mean([p["iou_fixed"] for p in items])), 4) if items else None}
    types = sorted({p["type"] for p in per})
    seen = [p for p in per if p["type"] not in holdout]
    return {"all_types": agg(per), "seen_types": agg(seen),
            "held_out": {t: agg([p for p in per if p["type"] == t]) for t in holdout},
            "by_type": {t: agg([p for p in per if p["type"] == t]) for t in types}}


def _tiles(img: Image.Image, crop: int, max_tiles: int, jpeg):
    if jpeg is not None:
        buf = io.BytesIO(); img.save(buf, format="JPEG", quality=jpeg)
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    a = np.asarray(img, np.float32)
    h, w = a.shape[:2]
    if h < crop or w < crop:
        a = np.pad(a, ((0, max(0, crop - h)), (0, max(0, crop - w)), (0, 0)), mode="reflect")
        h, w = a.shape[:2]
    xs = list(range(0, w - crop + 1, crop)) or [0]
    ys = list(range(0, h - crop + 1, crop)) or [0]
    if xs[-1] != w - crop: xs.append(w - crop)
    if ys[-1] != h - crop: ys.append(h - crop)
    boxes = [(x, y) for y in ys for x in xs]
    if len(boxes) > max_tiles:                       # sous-echantillon regulier des grandes images
        boxes = [boxes[i] for i in np.linspace(0, len(boxes) - 1, max_tiles).round().astype(int)]
    t = np.stack([a[y:y + crop, x:x + crop] for x, y in boxes]).transpose(0, 3, 1, 2) / 255.0
    return torch.from_numpy(((t - 0.5) / 0.25).astype(np.float32))


@torch.no_grad()
def image_score(model, dev, path, jpeg=None, crop=256, max_tiles=64, bs=32) -> float:
    t = _tiles(Image.open(path).convert("RGB"), crop, max_tiles, jpeg)
    best = 0.0
    for i in range(0, len(t), bs):
        c, _ = model(t[i:i + bs].to(dev))
        best = max(best, float(model.manip_score(c).max()))
    return best


def eval_split(model, dev, csv_name, threshold, jpeg=None, limit=None, max_tiles=64):
    rows = list(csv.DictReader(open(ROOT / csv_name, encoding="utf-8")))
    if limit:
        rows = rows[:limit]
    labels, scores, srcs, manis = [], [], [], []
    t0 = time.time()
    for k, r in enumerate(rows):
        scores.append(image_score(model, dev, ROOT / r["image_filepath"], jpeg=jpeg, max_tiles=max_tiles))
        labels.append(0 if r["label"] == "real" else 1)
        srcs.append(r.get("source_dataset") or r.get("target_dataset") or "-")
        manis.append(r.get("manipulation_type") or r.get("generator") or "-")
        if (k + 1) % 200 == 0:
            print(f"    {csv_name}: {k + 1}/{len(rows)}  [{time.time() - t0:.0f}s]", flush=True)
    labels, scores, srcs, manis = map(np.array, (labels, scores, srcs, manis))
    res = {"n": len(labels), "auc": round(float(auc_score(labels, scores)), 4),
           **{k: round(v, 4) if isinstance(v, float) else v
              for k, v in classification_metrics(labels, scores, threshold).items()}}
    res["far_by_source"] = {s: round(float((scores[(srcs == s) & (labels == 0)] >= threshold).mean()), 4)
                            for s in sorted(set(srcs[labels == 0]))}
    return res, labels, scores, manis, srcs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="outputs/gdd/gdd_unet_rgb.pt")
    ap.add_argument("--limit", type=int, default=None, help="images par jeu (test rapide)")
    ap.add_argument("--max-tiles", type=int, default=64)
    ap.add_argument("--jpeg-check", action="store_true", help="diagnostic raccourci JPEG sur cross-generator")
    ap.add_argument("--localization-only", action="store_true",
                    help="ne mesurer que la qualite du masque (F1/IoU) ; resultats dans gdd_loc_<modele>.json")
    ap.add_argument("--no-localization", action="store_true", help="sauter la mesure du masque")
    a = ap.parse_args()
    model, ck, dev = load_model(a.model)
    thr = float(ck["threshold"])
    print(f"model {a.model} | arch {(ck.get('arch') or {}).get('type', 'forensic_unet')} | device {dev} | "
          f"threshold {thr:.3f} | classes {ck['class_names']}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = Path(a.model).stem                    # un fichier de resultats par modele

    loc = None
    if not a.no_localization:
        print("== localization (mask quality, test in-domain localization, edited images)", flush=True)
        loc = eval_localization(model, dev, limit=a.limit)
        s, h = loc["seen_types"], loc["held_out"]["object-splice"]
        print(f"   seen types: F1@0.5 {s['f1_fixed']}  best-thr F1 {s['f1_best']}  IoU@0.5 {s['iou_fixed']}  (n={s['n']})",
              flush=True)
        print(f"   held-out object-splice: F1@0.5 {h['f1_fixed']}  best-thr F1 {h['f1_best']}  IoU@0.5 {h['iou_fixed']}"
              f"  (n={h['n']})", flush=True)
        for t, v in loc["by_type"].items():
            print(f"     {t:20s} F1@0.5 {v['f1_fixed']}  best {v['f1_best']}  IoU {v['iou_fixed']}  n={v['n']}", flush=True)
        if a.localization_only:
            (OUT / f"gdd_loc_{tag}.json").write_text(json.dumps({"model": a.model, "localization": loc}, indent=2),
                                                     encoding="utf-8")
            print(f"saved {OUT / f'gdd_loc_{tag}.json'}", flush=True)
            return

    report = {"model": a.model, "threshold": thr, "max_tiles": a.max_tiles, "splits": {}}
    if loc is not None:
        report["localization"] = loc
    saved = {}
    for name, csvf in [("in_domain", "test_indomain_detection.csv"),
                       ("cross_generator", "test_crossgenerator_detection.csv"),
                       ("cross_domain", "test_crossdomain_detection.csv")]:
        print(f"== {name}", flush=True)
        res, labels, scores, manis, srcs = eval_split(model, dev, csvf, thr, limit=a.limit, max_tiles=a.max_tiles)
        saved.update({f"{name}_labels": labels, f"{name}_scores": scores,
                      f"{name}_kind": manis, f"{name}_source": srcs})
        # rappel par generateur/retouche (sur les faux)
        res["recall_by_kind"] = {k: round(float((scores[(manis == k) & (labels == 1)] >= thr).mean()), 4)
                                 for k in sorted(set(manis[labels == 1]))}
        report["splits"][name] = res
        print(f"   AUC {res['auc']}  recall {res['recall']}  false alarms {res['false_alarm_rate']}", flush=True)

    # retouche tenue en reserve : object-splice (jeu in-domain localization)
    print("== held-out object-splice", flush=True)
    rows = [r for r in csv.DictReader(open(ROOT / "test_indomain_localization.csv", encoding="utf-8"))
            if r.get("manipulation_type") == "object-splice"]
    if a.limit:
        rows = rows[:a.limit]
    sc = [image_score(model, dev, ROOT / r["image_filepath"], max_tiles=a.max_tiles) for r in rows]
    saved["object_splice_scores"] = np.array(sc)
    report["held_out_object_splice"] = {"n": len(sc),
                                        "recall": round(float((np.array(sc) >= thr).mean()), 4) if sc else None}
    print(f"   object-splice recall {report['held_out_object_splice']['recall']} (n={len(sc)})", flush=True)

    if a.jpeg_check:
        print("== JPEG shortcut check (cross-generator, recompressed q92)", flush=True)
        res_j, _, scores_j, *_ = eval_split(model, dev, "test_crossgenerator_detection.csv", thr,
                                            jpeg=92, limit=a.limit, max_tiles=a.max_tiles)
        saved["cross_generator_jpeg92_scores"] = scores_j
        report["jpeg_shortcut_check"] = {"cross_generator_auc_recompressed": res_j["auc"],
                                         "cross_generator_auc_original": report["splits"]["cross_generator"]["auc"]}
        print(f"   AUC original {report['splits']['cross_generator']['auc']} -> recompressed {res_j['auc']}", flush=True)

    # Points de fonctionnement (diagnostic) : rappel et fausses alarmes si l'on fixait le seuil
    # pour 1 % / 5 % de fausses alarmes sur les reels in-domain.
    if "in_domain_scores" in saved:
        auth = saved["in_domain_scores"][saved["in_domain_labels"] == 0]
        report["operating_points"] = {}
        for far in (0.01, 0.05):
            t = float(np.quantile(auth, 1 - far))
            row = {"threshold": round(t, 4)}
            for name in ("in_domain", "cross_generator", "cross_domain"):
                lab, s = saved[f"{name}_labels"], saved[f"{name}_scores"]
                row[name] = {"recall": round(float((s[lab == 1] >= t).mean()), 4),
                             "false_alarms": round(float((s[lab == 0] >= t).mean()), 4)}
            report["operating_points"][f"far{int(far * 100)}_on_in_domain"] = row
            print(f"   at {far:.0%} in-domain false alarms (thr {t:.3f}): " +
                  "  ".join(f"{n} recall {row[n]['recall']} FA {row[n]['false_alarms']}"
                            for n in ("in_domain", "cross_generator", "cross_domain")), flush=True)

    np.savez(OUT / f"scores_{tag}.npz", **saved)
    (OUT / f"gdd_eval_{tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved {OUT / f'gdd_eval_{tag}.json'} and per-image scores {OUT / f'scores_{tag}.npz'}", flush=True)


if __name__ == "__main__":
    main()
