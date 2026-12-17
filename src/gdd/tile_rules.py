"""Regles d'agregation des vignettes : comment passer des scores par vignette a UN score par image.

Aucun re-entrainement : le modele tourne une fois, on garde les probabilites de CHAQUE vignette,
puis on compare les regles hors ligne (quelques secondes).

    python -m src.gdd.tile_rules dump --model outputs/gdd/gdd_unet_rgb_eurosat.pt   # GPU, ~40 min
    python -m src.gdd.tile_rules compare --model outputs/gdd/gdd_unet_rgb_eurosat.pt

Protocole honnete : le seuil de chaque regle est choisi sur la VALIDATION (5 % de fausses alarmes
sur les reels de validation), puis applique tel quel aux jeux de test. On ne regarde le test que
pour rapporter, jamais pour choisir.

Depuis v4 (EncUNet, masques fiables) on garde aussi le masque de chaque vignette : la regle
'split_max_x_mask' exige qu'une alerte "retouche" s'accompagne d'une zone de masque. Plus une
correction de taille ('max_size_corr' : une image de 64 vignettes a 64 chances d'avoir UNE vignette
suspecte par hasard) et le rappel sur les PETITES retouches (< 5 % de l'image, jeu 'localization') :
une regle qui coupe les fausses alarmes ne doit pas perdre les petites retouches.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.gdd.dataset import AUTHENTIC, EDITED, SYNTHETIC, _label_of
from src.gdd.evaluate_gdd import _tiles, load_model
from src.utils.metrics import auc_score

ROOT = Path("data/raw/gdd")
OUT = Path("outputs/gdd")
Image.MAX_IMAGE_PIXELS = None
TARGET_FAR = 0.05


# --------------------------------------------------------------------------
# 1. Dump : probabilites (authentique, retouchee, synthetique) de chaque vignette
# --------------------------------------------------------------------------
def _rows(split: str) -> list[dict]:
    read = lambda f: list(csv.DictReader(open(ROOT / f, encoding="utf-8")))
    if split == "val":
        # reels + synthetiques (detection) et retouches (localization), sans la retouche reservee
        rows = read("val_detection.csv")
        rows += [r for r in read("val_localization.csv")
                 if r["label"] != "real" and r.get("manipulation_type") != "object-splice"]
        return rows
    if split == "object_splice":
        return [r for r in read("test_indomain_localization.csv")
                if r.get("manipulation_type") == "object-splice"]
    if split == "localization":                     # toutes les retouches du test (zone connue)
        return [r for r in read("test_indomain_localization.csv") if r["label"] != "real"]
    return read({"in_domain": "test_indomain_detection.csv",
                 "cross_generator": "test_crossgenerator_detection.csv",
                 "cross_domain": "test_crossdomain_detection.csv"}[split])


SPLITS = ("val", "in_domain", "cross_generator", "cross_domain", "object_splice", "localization")


@torch.no_grad()
def _tile_probs(model, dev, path, max_tiles, bs=32):
    """Par vignette : probabilites des 3 classes, et masque (part des pixels > 0.5, maximum)."""
    img = Image.open(path).convert("RGB")
    t = _tiles(img, 256, max_tiles, None)
    out, msk = [], []
    for i in range(0, len(t), bs):
        c, m = model(t[i:i + bs].to(dev))
        out.append(torch.softmax(c, 1).cpu().numpy())
        mp = torch.sigmoid(m).flatten(1)
        msk.append(torch.stack([(mp > 0.5).float().mean(1), mp.amax(1)], 1).cpu().numpy())
    return np.concatenate(out).astype(np.float32), np.concatenate(msk).astype(np.float32), img.size


def dump(model_path, max_tiles=64, limit=None):
    model, ck, dev = load_model(model_path)
    tag = Path(model_path).stem
    print(f"model {model_path} | device {dev} | max_tiles {max_tiles}", flush=True)
    for split in SPLITS:
        rows = _rows(split)
        if limit:                                   # sous-echantillon regulier (toutes classes presentes)
            rows = [rows[i] for i in np.linspace(0, len(rows) - 1, min(limit, len(rows))).astype(int)]
        probs, masks, offs = [], [], [0]
        meta = {k: [] for k in ("label3", "source", "kind", "w", "h", "edit_area")}
        t0 = time.time()
        for k, r in enumerate(rows):
            p, mk, (w, h) = _tile_probs(model, dev, ROOT / r["image_filepath"], max_tiles)
            probs.append(p); masks.append(mk); offs.append(offs[-1] + len(p))
            area = -1.0                                 # part de l'image retouchee (verite terrain)
            if r.get("mask_filepath") and r["label"] != "real":
                with Image.open(ROOT / r["mask_filepath"]) as g:
                    area = float((np.asarray(g.convert("L")) > 127).mean())
            meta["edit_area"].append(area)
            meta["label3"].append(_label_of(r))
            meta["source"].append(r.get("source_dataset") or r.get("target_dataset") or "-")
            meta["kind"].append(r.get("manipulation_type") or r.get("generator") or "-")
            meta["w"].append(w); meta["h"].append(h)
            if (k + 1) % 200 == 0:
                print(f"    {split}: {k + 1}/{len(rows)}  [{time.time() - t0:.0f}s]", flush=True)
        np.savez(OUT / f"tiles_{tag}_{split}.npz", probs=np.concatenate(probs), mask=np.concatenate(masks),
                 offsets=np.array(offs),
                 **{k: np.array(v) for k, v in meta.items()})
        print(f"== {split}: {len(rows)} images, {offs[-1]} tiles  [{time.time() - t0:.0f}s]", flush=True)


# --------------------------------------------------------------------------
# 2. Regles d'agregation (probas d'une image : tableau n_vignettes x 3)
# --------------------------------------------------------------------------
def _topk_mean(v, k):
    return float(np.sort(v)[-k:].mean())


def _kth(v, k):
    """k-ieme plus grand score : 'au moins k vignettes au-dessus du seuil'."""
    s = np.sort(v)
    return float(s[-k]) if len(s) >= k else float(s[0])


RULES = {
    "max":              lambda P: float((1 - P[:, 0]).max()),
    "mean":             lambda P: float((1 - P[:, 0]).mean()),
    "top3_mean":        lambda P: _topk_mean(1 - P[:, 0], 3),
    "at_least_2_tiles": lambda P: _kth(1 - P[:, 0], 2),
    "at_least_3_tiles": lambda P: _kth(1 - P[:, 0], 3),
    # synthetique = toute l'image (moyenne) ; retouche = locale (max ou top-3)
    "split_max":        lambda P: max(float(P[:, SYNTHETIC].mean()), float(P[:, EDITED].max())),
    "split_top3":       lambda P: max(float(P[:, SYNTHETIC].mean()), _topk_mean(P[:, EDITED], 3)),
}


def _size_corrected_max(P):
    """log-cote(max) - log(n vignettes) : correction de type Bonferroni pour les grandes images."""
    m = float(np.clip((1 - P[:, 0]).max(), 1e-7, 1 - 1e-7))
    return float(1 / (1 + np.exp(-(np.log(m) - np.log1p(-m) - np.log(len(P))))))


RULES["max_size_corr"] = _size_corrected_max

#: Regles qui utilisent aussi le masque (M : n_vignettes x 2 = part des pixels > 0.5, maximum).
#: Le synthetique n'a pas de masque supervise (exclu de la perte masque) : il garde son score moyen ;
#: seule la partie "retouche" doit etre confirmee par une zone de masque (confiance pleine a 2 % de la vignette).
MASK_RULES = {
    "split_max_x_mask": lambda P, M: max(float(P[:, SYNTHETIC].mean()),
                                         float((P[:, EDITED] * np.clip(M[:, 0] / 0.02, 0, 1)).max())),
}


def _load(tag, split):
    z = np.load(OUT / f"tiles_{tag}_{split}.npz")
    probs, offs = z["probs"], z["offsets"]
    cut = lambda a: [a[offs[i]:offs[i + 1]] for i in range(len(offs) - 1)]
    meta = {k: z[k] for k in ("label3", "source", "kind", "w", "h", "edit_area") if k in z.files}
    return cut(probs), meta, (cut(z["mask"]) if "mask" in z.files else None)


def _metrics(scores, label3, source, kind, thr):
    fake = label3 != AUTHENTIC
    flag = scores >= thr
    res = {"n": int(len(scores))}
    if fake.any() and (~fake).any():
        res["auc"] = round(float(auc_score(fake.astype(int), scores)), 4)
    if fake.any():
        res["recall"] = round(float(flag[fake].mean()), 4)
        res["recall_by_kind"] = {k: round(float(flag[fake & (kind == k)].mean()), 4)
                                 for k in sorted(set(kind[fake]))}
    if (~fake).any():
        res["false_alarms"] = round(float(flag[~fake].mean()), 4)
        res["far_by_source"] = {s: round(float(flag[~fake & (source == s)].mean()), 4)
                                for s in sorted(set(source[~fake]))}
    return res


def compare(model_path):
    tag = Path(model_path).stem
    ck_thr = float(torch.load(model_path, map_location="cpu", weights_only=False)["threshold"])
    # les anciens dumps (v2) n'ont ni masque ni jeu 'localization' : ils restent comparables
    splits = [s for s in SPLITS if (OUT / f"tiles_{tag}_{s}.npz").exists()]
    data = {s: _load(tag, s) for s in splits}
    has_mask = all(data[s][2] is not None for s in splits)
    rules = list(RULES) + (list(MASK_RULES) if has_mask else [])
    report = {"model": model_path, "target_far_on_val": TARGET_FAR, "rules": {}}

    def score_all(rule):
        if rule in MASK_RULES:
            return {s: np.array([MASK_RULES[rule](P, M) for P, M in zip(data[s][0], data[s][2])]) for s in splits}
        return {s: np.array([RULES[rule](P) for P in data[s][0]]) for s in splits}

    rows = []
    for rule in rules:
        sc = score_all(rule)
        v_meta = data["val"][1]
        thr = float(np.quantile(sc["val"][v_meta["label3"] == AUTHENTIC], 1 - TARGET_FAR))
        report["rules"][rule] = {"threshold": round(thr, 4),
                                 **{s: _metrics(sc[s], **{k: data[s][1][k] for k in ("label3", "source", "kind")},
                                                thr=thr) for s in splits}}
        if "localization" in data:                   # retouches : toutes, et les PETITES (< 5 % de l'image)
            area, flag = data["localization"][1]["edit_area"], sc["localization"] >= thr
            small = (area >= 0) & (area < 0.05)
            report["rules"][rule]["edits"] = {
                "recall_all": round(float(flag.mean()), 4), "n_small": int(small.sum()),
                "recall_small": round(float(flag[small].mean()), 4) if small.any() else None}
        rows.append((rule, thr, report["rules"][rule]))
    # reference : la regle actuelle (max) au seuil du checkpoint (choisi sur des recadrages, pas des images)
    sc = score_all("max")
    report["max_at_checkpoint_threshold"] = {"threshold": ck_thr, **{
        s: _metrics(sc[s], **{k: data[s][1][k] for k in ("label3", "source", "kind")}, thr=ck_thr)
        for s in splits}}

    # le nombre de vignettes explique-t-il les fausses alarmes ? (regle max, cross-domain)
    P, m, _ = data["cross_domain"]
    n_t = np.array([len(p) for p in P]); real = m["label3"] == AUTHENTIC
    mx = np.array([RULES["max"](p) for p in P]); thr_max = report["rules"]["max"]["threshold"]
    report["cross_domain_far_by_tile_count"] = {
        f"{lo}-{hi}": {"n": int((real & (n_t >= lo) & (n_t <= hi)).sum()),
                       "false_alarms": round(float((mx[real & (n_t >= lo) & (n_t <= hi)] >= thr_max).mean()), 4)
                       if (real & (n_t >= lo) & (n_t <= hi)).any() else None}
        for lo, hi in ((1, 4), (5, 16), (17, 63), (64, 64))}
    report["tiles_per_real_image_by_source"] = {
        s: float(np.mean(n_t[real & (m["source"] == s)])) for s in sorted(set(m["source"][real]))}

    print(f"\nthreshold per rule = {TARGET_FAR:.0%} false alarms on VALIDATION reals\n")
    hdr = (f"{'rule':18s} {'thr':>6s} | {'val FA':>6s} {'val rec':>7s} | {'in FA':>6s} {'in rec':>6s} | "
           f"{'xgen AUC':>8s} {'xgen FA':>7s} {'xgen rec':>8s} | {'xdom AUC':>8s} {'xdom FA':>7s} | "
           f"{'DOTA':>5s} {'INRIA':>5s} {'Orbit':>5s} | {'splice':>6s} {'r3gan':>5s} | {'edits':>5s} {'small':>5s}")
    print(hdr); print("-" * len(hdr))
    for rule, thr, r in rows:
        fs = r["cross_domain"]["far_by_source"]
        ed = r.get("edits") or {}
        print(f"{rule:18s} {thr:6.3f} | {r['val']['false_alarms']:6.1%} {r['val']['recall']:7.1%} | "
              f"{r['in_domain']['false_alarms']:6.1%} {r['in_domain']['recall']:6.1%} | "
              f"{r['cross_generator']['auc']:8.3f} {r['cross_generator']['false_alarms']:7.1%} "
              f"{r['cross_generator']['recall']:8.1%} | {r['cross_domain']['auc']:8.3f} "
              f"{r['cross_domain']['false_alarms']:7.1%} | {fs.get('dota', 0):5.0%} {fs.get('inria', 0):5.0%} "
              f"{fs.get('orbitalnet', 0):5.0%} | {r['object_splice']['recall']:6.1%} "
              f"{r['in_domain']['recall_by_kind'].get('r3gan', 0):5.0%} | "
              f"{ed.get('recall_all', float('nan')):5.0%} "
              f"{float('nan') if ed.get('recall_small') is None else ed['recall_small']:5.0%}")
    if "localization" in data:
        print(f"\nedits = recall on all {len(data['localization'][0])} test edits; small = edits covering < 5% "
              f"of the image (n={rows[0][2]['edits']['n_small']})")
    print("\ncross-domain false alarms (rule max) by number of tiles:", report["cross_domain_far_by_tile_count"])
    print("mean tiles per real image:", report["tiles_per_real_image_by_source"])
    out = OUT / f"tile_rules_{tag}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nsaved {out}")


def main():
    ap = argparse.ArgumentParser(description="Compare tile-aggregation rules (no retraining)")
    ap.add_argument("cmd", choices=["dump", "compare"])
    ap.add_argument("--model", default="outputs/gdd/gdd_unet_rgb_eurosat.pt")
    ap.add_argument("--max-tiles", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None, help="images par jeu (test rapide)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "dump":
        dump(a.model, a.max_tiles, a.limit)
    else:
        compare(a.model)


if __name__ == "__main__":
    main()
