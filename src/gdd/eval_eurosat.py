"""Les detecteurs GDD (v4) marchent-ils sur les produits du LABO ? (tuiles EuroSAT 64x64, Sentinel-2)

Le recepteur du labo recoit des tuiles EuroSAT 64x64 ; la demo S2 y colle une fausse zone.
Les modeles GDD n'ont vu d'EuroSAT que des tuiles REELLES (jamais une tuile falsifiee).
Meme protocole pour le modele de phase 1 deploye et pour les modeles GDD :

  * seuil calibre sur 2000 tuiles du labo qu'AUCUN modele n'a vues (unseen_tiles.txt) :
    au plus 5 % (et 1 %) de fausses alarmes ; fausses alarmes MESUREES sur 2000 autres tuiles ;
  * rappel par type de falsification (test de phase 1 : collage, copier-deplacer, couleur, flou)
    et qualite du masque (IoU), propre puis apres chaque blanchiment (src/forensics/evasion.py),
    applique aux falsifications ET aux tuiles du labo (l'attaquant ne previent pas) ;
  * AUC sur le test de phase 1. ATTENTION : les modeles GDD ont vu en entrainement les 5000 tuiles
    reelles de ce fichier (comme authentiques) : leurs fausses alarmes sur CE test sont optimistes.
    Les fausses alarmes honnetes sont celles des tuiles du labo.

Modeles GDD : tuile 64x64 native (comme a l'entrainement) et, pour comparaison, completee a 256
par reflexion (ce que fait evaluate_gdd pour les petites images) : dit quoi faire dans le recepteur.

    python -m src.gdd.eval_eurosat --models outputs/forensic_unet_robust_far5.pt \
        outputs/gdd/gdd_convnext_dinov3_unet_rescale.pt
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.forensics.evasion import LAUNDERING, launder
from src.forensics.signals import forensic_inputs
from src.models.enc_unet import build_from_checkpoint
from src.models.forensic_unet import ForensicUNet
from src.utils.metrics import auc_score, segmentation_metrics

NPZ = "data/processed/eurosat_tampered.npz"
EUROSAT = Path("data/raw/eurosat/EuroSAT_RGB")
UNSEEN = Path("lab/services/ground/unseen_tiles.txt")
OUT = Path("outputs/gdd/eurosat_compat.json")
ATTACKS = ("splice", "copy_move", "color_shift", "blur")


class Detector:
    """Interface commune : scores 'manipule' (N,) et probas masque (N, 64, 64) pour des tuiles uint8."""

    def __init__(self, path: str, dev: str, pad256: bool = False):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.gdd = "class_names" in ck                      # modele GDD 3 classes RGB, sinon phase 1 (7 canaux)
        if self.gdd:
            self.model = build_from_checkpoint(ck)
        else:
            self.model = ForensicUNet(base=ck["base"])
            self.model.load_state_dict(ck["state_dict"])
        self.model.eval().to(dev)
        self.dev, self.pad256 = dev, pad256 and self.gdd
        self.own_threshold = float(ck["threshold"])
        self.name = Path(path).stem + (" (pad 256)" if self.pad256 else " (native 64)" if self.gdd else "")

    @torch.no_grad()
    def __call__(self, imgs: np.ndarray, bs: int = 256):
        scores, probs = [], []
        for i in range(0, len(imgs), bs):
            b = imgs[i:i + bs]
            if self.gdd:
                a = b.astype(np.float32)
                if self.pad256:
                    a = np.pad(a, ((0, 0), (0, 256 - a.shape[1]), (0, 256 - a.shape[2]), (0, 0)), mode="reflect")
                x = torch.from_numpy((a.transpose(0, 3, 1, 2) / 255.0 - 0.5) / 0.25).float()
                c, m = self.model(x.to(self.dev))
                s = 1.0 - torch.softmax(c, 1)[:, 0]
            else:
                c, m = self.model(forensic_inputs(b).to(self.dev))
                s = torch.sigmoid(c).reshape(-1)
            scores.append(s.cpu().numpy())
            probs.append(torch.sigmoid(m)[:, 0, :b.shape[1], :b.shape[2]].cpu().numpy())
        return np.concatenate(scores), np.concatenate(probs)


def load_unseen(n_cal: int, n_test: int, seed: int = 0):
    names = UNSEEN.read_text(encoding="utf-8").split()
    pick = np.random.default_rng(seed).choice(len(names), n_cal + n_test, replace=False)
    imgs = np.stack([np.asarray(Image.open(EUROSAT / names[i]).convert("RGB")) for i in pick])
    return imgs[:n_cal], imgs[n_cal:]


def evaluate(det: Detector, test: dict, cal: np.ndarray, lab: np.ndarray, ops) -> dict:
    s_cal, _ = det(cal)
    thr = {"lab_fa5": float(np.quantile(s_cal, 0.95)), "lab_fa1": float(np.quantile(s_cal, 0.99)),
           "own": det.own_threshold}
    res = {"thresholds": thr, "ops": {}}
    y, att = test["labels"], test["attack"]
    pos = np.where(y == 1)[0]
    for op in ops:
        s, p = det(launder(test["images"], op))
        s_lab, _ = det(launder(lab, op))
        iou = float(np.mean([segmentation_metrics(p[i] >= 0.5, test["masks"][i] > 0)["iou"] for i in pos]))
        row = {"auc_phase1_test": round(float(auc_score(y, s)), 4), "iou": round(iou, 4)}
        for k, t in thr.items():
            row[k] = {"recall": round(float((s[y == 1] >= t).mean()), 4),
                      **{a: round(float((s[att == a] >= t).mean()), 4) for a in ATTACKS},
                      "lab_false_alarms": round(float((s_lab >= t).mean()), 4),
                      "phase1_test_false_alarms": round(float((s[y == 0] >= t).mean()), 4)}
        res["ops"][op] = row
    return res


def print_model(name: str, r: dict) -> None:
    t = r["thresholds"]
    print(f"\n== {name}   threshold @5% lab FA {t['lab_fa5']:.4f} | @1% lab FA {t['lab_fa1']:.4f} | own {t['own']:.4f}")
    print(f"{'laundering':24s} {'AUC':>6s} | {'recall':>6s} {'splice':>6s} {'copy':>6s} {'color':>6s} {'blur':>6s} "
          f"{'labFA':>6s} | {'rec@1%':>6s} {'FA@1%':>6s} | {'own rec':>7s} {'own FA':>6s} | {'IoU':>5s}")
    for op, m in r["ops"].items():
        a, b, o = m["lab_fa5"], m["lab_fa1"], m["own"]
        print(f"{op:24s} {m['auc_phase1_test']:6.3f} | {a['recall']:6.1%} {a['splice']:6.1%} {a['copy_move']:6.1%} "
              f"{a['color_shift']:6.1%} {a['blur']:6.1%} {a['lab_false_alarms']:6.1%} | {b['recall']:6.1%} "
              f"{b['lab_false_alarms']:6.1%} | {o['recall']:7.1%} {o['lab_false_alarms']:6.1%} | {m['iou']:5.3f}")


def main():
    ap = argparse.ArgumentParser(description="GDD detectors on the lab's EuroSAT tiles (same protocol as phase 1)")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--ops", nargs="+", default=list(LAUNDERING))
    ap.add_argument("--n-cal", type=int, default=2000)
    ap.add_argument("--n-lab", type=int, default=2000)
    ap.add_argument("--no-pad256", action="store_true", help="skip the 'padded to 256' variant of GDD models")
    ap.add_argument("--limit", type=int, default=None, help="test tiles (quick check)")
    ap.add_argument("--out", default=str(OUT), help="results file (JSON)")
    a = ap.parse_args()
    out = Path(a.out)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    with np.load(NPZ) as z:
        te = np.where(z["split"] == "test")[0]
        if a.limit:
            te = te[np.linspace(0, len(te) - 1, a.limit).astype(int)]
        test = {k: z[k][te] for k in ("images", "labels", "masks", "attack")}
    cal, lab = load_unseen(a.n_cal, a.n_lab)
    print(f"phase-1 test: {len(te)} tiles {dict(zip(*np.unique(test['attack'], return_counts=True)))} | "
          f"lab tiles never seen: {len(cal)} calibration + {len(lab)} false-alarm test | device {dev}", flush=True)
    report = {"protocol": __doc__.split("\n\n")[1], "n_test": int(len(te)), "n_cal": len(cal), "n_lab": len(lab),
              "models": {}}
    for path in a.models:
        for pad in ([False] if a.no_pad256 else [False, True]):
            det = Detector(path, dev, pad256=pad)
            if pad and not det.gdd:
                continue
            t0 = time.time()
            r = evaluate(det, test, cal, lab, a.ops)
            r["seconds"] = round(time.time() - t0, 1)
            report["models"][det.name] = r
            print_model(det.name, r)
            print(f"   [{r['seconds']:.0f}s]", flush=True)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
