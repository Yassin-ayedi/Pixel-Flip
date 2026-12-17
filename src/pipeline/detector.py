"""Couche 2 du recepteur : UNE interface pour les deux detecteurs du projet.

    det = load_detector("outputs/gdd/gdd_convnext_dinov3_v5.pt", "lab/services/receiver/detector.json")
    d = det.detect(image_uint8)        # Detection : score, seuils, profil de format, masque

* Phase 1 (ForensicUNet, RGB+SRM+ELA, vignettes 64) : un seul seuil, stocke dans le checkpoint.
* v5 (EncUNet, encodeur DINOv3 ConvNeXt-Tiny, RGB) : un MEME modele lit deux formats de produit,
  chacun avec ses propres seuils, calibres sur des images reelles de CE format (detector.json,
  ecrit par src.pipeline.calibrate_detector) :
    s2_64      tuile Sentinel-2 64x64 (EuroSAT) lue a sa taille native ; score = 1 - P(authentique)
    tiled_256  tout le reste : TOUTES les vignettes 256 (la derniere recalee sur le bord, petites
               images completees par reflexion, comme a la calibration) ; regle split_max =
               max(moyenne P(synthetique), max P(retouchee))
  Deux niveaux : score >= suspect -> SUSPECTED (alarme) ; review <= score < suspect -> REVIEW
  (un analyste regarde : ce n'est pas une alarme).

Le seuil interne du checkpoint v5 (choisi sur des recadrages 256, regle max) n'est JAMAIS utilise :
sans detector.json, ou si detector.json a ete calibre pour un autre fichier de poids, le chargement
echoue (fail closed). Chargement en weights_only=True : un fichier de poids piege ne peut pas
executer de code.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch

CROP = 256
BATCH = 4          # vignettes par passe : borne la memoire sur le recepteur (1 vCPU, 3 Go)

PHASE1_LIMITATIONS = [
    "Detector trained on synthetic manipulations of EuroSAT RGB tiles (splice, copy-move, "
    "colour shift); validity outside these attack types is not established.",
]
V5_LIMITATIONS = [
    "Detector v5 (UNet on a DINOv3 ConvNeXt-Tiny encoder) was trained on the GDD aerial benchmark "
    "(splice, copy-move, inpainting and fully regenerated edits; images from several AI generators) "
    "and on forged EuroSAT Sentinel-2 tiles. Its thresholds hold only for the two calibrated formats: "
    "64x64 Sentinel-2 tiles, and larger images read as 256 px tiles.",
    "Measured weak spots: copy-move and blur edits on 64 px tiles; very large images from sources "
    "never seen in training (aerial photos of other cities and sensors) raise more false alarms.",
]


@dataclass
class Detection:
    score: float
    mask_prob: np.ndarray                 # (H, W) float32 dans [0, 1], taille de l'image
    suspect: float                        # seuil d'alarme (SUSPECTED)
    review: float                         # debut de la bande REVIEW
    profile: str                          # profil de format calibre applique
    kind: Optional[str] = None            # v5 : 'edited' (retouche locale) / 'synthetic' (image IA)
    tiles: int = 1
    timings: dict = field(default_factory=dict)

    @property
    def level(self) -> str:
        """'alarm' | 'review' | 'clear'."""
        return "alarm" if self.score >= self.suspect else "review" if self.score >= self.review else "clear"


class PhaseOneDetector:
    """ForensicUNet de phase 1 : vignettes 64, score image = max des vignettes, un seul seuil."""
    name = "phase-1 ForensicUNet"
    multi_format = False

    def __init__(self, model, threshold: float):
        self.model, self.threshold = model, float(threshold)
        self.limitations = list(PHASE1_LIMITATIONS)

    def detect(self, image: np.ndarray) -> Detection:
        from src.pipeline.analyze import detect
        score, mask, t = detect(self.model, image)
        return Detection(float(score), mask, self.threshold, self.threshold, "phase1_64", None,
                         int(t.get("tiles", 1)), t)


def _norm(batch: np.ndarray) -> torch.Tensor:
    """(N, H, W, 3) uint8/float -> (N, 3, H, W) normalise (x - 0.5) / 0.25, comme a l'entrainement."""
    t = batch.astype(np.float32).transpose(0, 3, 1, 2) / 255.0
    return torch.from_numpy(((t - 0.5) / 0.25).astype(np.float32))


def tile_grid(image: np.ndarray, crop: int = CROP):
    """Meme pavage que src.gdd.evaluate_gdd._tiles (calibration), SANS sous-echantillonnage :
    une retouche ne peut pas se cacher dans une vignette non lue."""
    a = image.astype(np.float32)
    h, w = a.shape[:2]
    if h < crop or w < crop:
        a = np.pad(a, ((0, max(0, crop - h)), (0, max(0, crop - w)), (0, 0)), mode="reflect")
    H, W = a.shape[:2]
    xs = list(range(0, W - crop + 1, crop)) or [0]
    ys = list(range(0, H - crop + 1, crop)) or [0]
    if xs[-1] != W - crop:
        xs.append(W - crop)
    if ys[-1] != H - crop:
        ys.append(H - crop)
    return a, [(x, y) for y in ys for x in xs]


class GDDDetector:
    """v5 : un modele, plusieurs formats de produit, des seuils par format (detector.json)."""
    multi_format = True

    def __init__(self, model, settings: dict):
        self.model = model.eval()
        self.settings = settings
        self.profiles = settings["profiles"]
        self.name = settings.get("detector", "v5 EncUNet (DINOv3 ConvNeXt-Tiny)")
        self.limitations = list(V5_LIMITATIONS)
        defaults = [n for n, p in self.profiles.items() if not p.get("match")]
        if len(defaults) != 1:
            raise ValueError("detector.json needs exactly one default profile (no 'match')")
        self.default = defaults[0]
        for n, p in self.profiles.items():
            if not 0.0 < float(p["review"]) <= float(p["suspect"]) <= 1.0:
                raise ValueError(f"profile {n}: thresholds must satisfy 0 < review <= suspect <= 1")
            if p["input"] not in ("native", "tiles256"):
                raise ValueError(f"profile {n}: unknown input {p['input']!r}")

    def profile_for(self, w: int, h: int) -> str:
        for n, p in self.profiles.items():
            m = p.get("match")
            if m and m.get("width") == w and m.get("height") == h:
                return n
        return self.default

    @torch.no_grad()
    def detect(self, image: np.ndarray) -> Detection:
        h, w = image.shape[:2]
        name = self.profile_for(w, h)
        p = self.profiles[name]
        t0 = time.perf_counter()
        prep = 0.0
        if p["input"] == "native":
            x = _norm(image[None])
            prep = time.perf_counter() - t0
            c, m = self.model(x)
            P = torch.softmax(c, 1)[0].numpy()
            score = float(1.0 - P[0])
            kind = "synthetic" if P[2] > P[1] else "edited"
            mask = torch.sigmoid(m)[0, 0].numpy()
            n = 1
        else:
            a, boxes = tile_grid(image)
            acc = np.zeros(a.shape[:2], np.float32)
            cnt = np.zeros(a.shape[:2], np.float32)
            probs = []
            for i in range(0, len(boxes), BATCH):
                bx = boxes[i:i + BATCH]
                tp = time.perf_counter()
                x = _norm(np.stack([a[y:y + CROP, x0:x0 + CROP] for x0, y in bx]))
                prep += time.perf_counter() - tp
                c, m = self.model(x)
                probs.append(torch.softmax(c, 1).numpy())
                for (x0, y), q in zip(bx, torch.sigmoid(m)[:, 0].numpy()):
                    acc[y:y + CROP, x0:x0 + CROP] += q
                    cnt[y:y + CROP, x0:x0 + CROP] += 1
            P = np.concatenate(probs)
            syn, edit = float(P[:, 2].mean()), float(P[:, 1].max())
            score = max(syn, edit)
            kind = "synthetic" if syn >= edit else "edited"
            mask = (acc / np.maximum(cnt, 1))[:h, :w]
            n = len(boxes)
        total = time.perf_counter() - t0
        return Detection(score, mask.astype(np.float32), float(p["suspect"]), float(p["review"]), name, kind, n,
                         {"signals_ms": 1000 * prep, "model_ms": 1000 * (total - prep), "tiles": n})


def load_detector(model_path, settings_path=None):
    """Phase 1 ou v5 selon le fichier de poids. v5 exige detector.json, calibre pour CE fichier."""
    ck = torch.load(model_path, map_location="cpu", weights_only=True)
    if "class_names" not in ck:                                  # phase 1 (ForensicUNet binaire)
        from src.models.forensic_unet import ForensicUNet
        m = ForensicUNet(base=ck["base"])
        m.load_state_dict(ck["state_dict"])
        return PhaseOneDetector(m.eval(), float(ck["threshold"]))
    if settings_path is None or not Path(settings_path).is_file():
        raise RuntimeError(f"{Path(model_path).name}: per-format thresholds (detector.json) are required; "
                           "the checkpoint's own crop threshold is never used")
    settings = json.loads(Path(settings_path).read_text(encoding="utf-8"))
    from src.security.model_integrity import file_sha256
    actual = file_sha256(model_path)
    if settings.get("model_sha256") != actual:
        raise RuntimeError(f"detector.json was calibrated for model {str(settings.get('model_sha256'))[:12]}..., "
                           f"this file is {actual[:12]}...")
    from src.models.enc_unet import build_from_checkpoint
    model = build_from_checkpoint(ck)
    del ck
    return GDDDetector(model, settings)
