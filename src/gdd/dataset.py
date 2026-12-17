"""Chargement de GDD pour l'entrainement du detecteur 3 classes.

Classes : 0 = authentique, 1 = retouchee (edit local, avec masque), 2 = synthetique
(image entierement generee par IA, pas de masque).

Points de conception (voir discussion phase 2) :
  * Recadrage a la resolution NATIVE (jamais d'agrandissement). Pour une image retouchee,
    le recadrage contient toujours une partie de la zone retouchee (sinon on apprendrait
    "ce crop propre est retouche", ce qui est faux).
  * Blanchiment (laundering) applique a TOUTES les classes avec la meme probabilite, pour
    que la presence de compression JPEG ne porte aucune information de classe (dans GDD brut,
    seules certaines images reelles sont en JPEG : raccourci a neutraliser).
  * Apres blanchiment, on prend le crop final 256 a un decalage aleatoire 0-7 px, pour que
    la phase de la grille 8x8 du JPEG ne soit pas alignee de la meme facon reel/faux.
  * (v4) Changement d'echelle REEL (agrandissement ET reduction, x0.5 a x3, filtre au hasard),
    applique a TOUTES les classes avec la meme probabilite. L'experience de la resolution (v3) a
    montre que le detecteur repondait a l'image AGRANDIE (une vraie image agrandie 512->1254
    passait de 0.27 a 0.96) : en entrainement, seules des fausses avaient cette texture. Le
    blanchiment existant ne faisait que reduire-puis-restaurer (un flou), jamais agrandir.
"""
from __future__ import annotations

import csv
import io
import math
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset

Image.MAX_IMAGE_PIXELS = None

AUTHENTIC, EDITED, SYNTHETIC = 0, 1, 2
CLASS_NAMES = ("authentic", "edited", "synthetic")
#: type de retouche tenu en reserve (jamais en entrainement/validation, test seulement).
DEFAULT_HOLDOUT = ("object-splice",)


def _label_of(row: dict) -> int:
    if row["label"] == "real":
        return AUTHENTIC
    return EDITED if row.get("manipulation_type") else SYNTHETIC


def load_split(root: Path, csv_name: str, holdout=DEFAULT_HOLDOUT,
               min_side: int = 256, drop_small: bool = True) -> list[dict]:
    """Lit un CSV de detection et retourne les enregistrements gardes.

    drop_small=True : retire les images dont un cote < min_side (entrainement/validation).
    En test on garde tout (le pavage gere les petites images)."""
    root = Path(root)
    recs = []
    for row in csv.DictReader(open(root / csv_name, encoding="utf-8")):
        if row.get("manipulation_type") in holdout:
            continue
        img = root / row["image_filepath"]
        recs.append({
            "image": img,
            "label": _label_of(row),
            "mask": (root / row["mask_filepath"]) if row.get("mask_filepath") else None,
            "manip": row.get("manipulation_type") or None,
            "generator": row.get("generator") or None,
            "source": row.get("source_dataset") or None,
        })
    if drop_small:
        kept = []
        for r in recs:
            with Image.open(r["image"]) as im:
                if min(im.size) >= min_side:
                    kept.append(r)
        recs = kept
    return recs


# --------------------------------------------------------------------------
# Blanchiment (identique pour les 3 classes)
# --------------------------------------------------------------------------
def _launder(img: Image.Image, rng: random.Random) -> Image.Image:
    # JPEG sur une grande part de TOUTES les classes : neutralise le raccourci "JPEG = reel".
    if rng.random() < 0.7:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=rng.randint(60, 95))
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    k = rng.random()
    if k < 0.25:                                   # reechantillonnage
        w, h = img.size
        f = rng.uniform(0.5, 0.9)
        img = img.resize((max(8, int(w * f)), max(8, int(h * f))), Image.BILINEAR).resize((w, h), Image.BILINEAR)
    elif k < 0.40:                                 # bruit
        a = np.asarray(img, np.float32) + rng.uniform(1, 5) * np.random.randn(*np.asarray(img).shape)
        img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    elif k < 0.55:                                 # flou
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.2)))
    return img


class GDDCrops(Dataset):
    """Recadrages pour l'entrainement. Chaque element : (image 3x256x256 float, label, masque 256x256)."""

    def __init__(self, records: list[dict], crop: int = 256, launder: bool = True,
                 repeat_edited: int = 3, seed: int = 0, fixed: bool = True,
                 rescale_p: float = 0.0, scale_range: tuple = (0.5, 3.0)):
        """fixed=True : meme recadrage/blanchiment a chaque passe (validation).
        fixed=False : tirage nouveau a chaque passe (entrainement : plus de variete).
        rescale_p : probabilite d'un changement d'echelle reel (0 = comportement v1-v3 inchange,
        aucun tirage aleatoire supplementaire). scale_range : facteurs min/max (log-uniforme)."""
        self.fixed = fixed
        self.rescale_p = rescale_p
        self.scale_range = scale_range
        # Les images retouchees sont peu nombreuses : on les repete pour equilibrer.
        self.items = []
        for r in records:
            self.items += [r] * (repeat_edited if r["label"] == EDITED else 1)
        self.crop = crop
        self.pad = 8                               # marge pour le decalage de phase JPEG
        self.launder = launder
        self.base_seed = seed

    def __len__(self) -> int:
        return len(self.items)

    def _crop_box(self, w: int, h: int, mask: Optional[np.ndarray], rng: random.Random,
                  side: Optional[int] = None):
        """Boite (left, top) de taille `side` (defaut crop+pad). Pour une retouche, contient une
        partie du masque."""
        side = side or (self.crop + self.pad)
        if mask is not None and mask.any():
            ys, xs = np.nonzero(mask)
            cy, cx = int(rng.choice(ys)), int(rng.choice(xs))     # un pixel retouche au hasard
            left = min(max(cx - side // 2, 0), max(w - side, 0))
            top = min(max(cy - side // 2, 0), max(h - side, 0))
        else:
            left = rng.randint(0, max(w - side, 0))
            top = rng.randint(0, max(h - side, 0))
        return left, top, side

    def __getitem__(self, i: int):
        r = self.items[i]
        rng = random.Random(self.base_seed * 1_000_003 + i) if self.fixed else random.Random()
        img = Image.open(r["image"]).convert("RGB")
        w, h = img.size
        mask_full = None
        if r["mask"] is not None:
            mask_full = np.asarray(Image.open(r["mask"]).convert("L")) > 127
            if mask_full.shape != (h, w):
                mask_full = np.asarray(Image.fromarray(mask_full.astype(np.uint8) * 255).resize((w, h))) > 127
        side = self.crop + self.pad
        src_side = side
        if self.rescale_p and rng.random() < self.rescale_p:
            lo, hi = self.scale_range
            s = math.exp(rng.uniform(math.log(lo), math.log(hi)))      # s > 1 : agrandir ; s < 1 : reduire
            src_side = max(16, int(round(side / s)))
            src_side = min(src_side, max(side, min(w, h)))              # pas plus grand que l'image
        left, top, src_side = self._crop_box(w, h, mask_full, rng, side=src_side)
        img = img.crop((left, top, left + src_side, top + src_side))
        mask = None
        if mask_full is not None:
            mask = Image.fromarray((mask_full[top:top + src_side, left:left + src_side].astype(np.uint8)) * 255)
        if src_side != side:                                            # boite source -> side x side
            filt = rng.choice((Image.BILINEAR, Image.BICUBIC, Image.LANCZOS))
            img = img.resize((side, side), filt)
            if mask is not None:
                mask = mask.resize((side, side), Image.NEAREST)
        if self.launder:
            img = _launder(img, rng)
            img = img.resize((side, side)) if img.size != (side, side) else img
        # decalage de phase puis crop final
        off = rng.randint(0, self.pad)
        img = img.crop((off, off, off + self.crop, off + self.crop))
        x = torch.from_numpy(np.asarray(img, np.float32).transpose(2, 0, 1) / 255.0)
        x = (x - 0.5) / 0.25
        if r["label"] == SYNTHETIC:
            m = torch.zeros(self.crop, self.crop)          # pas de masque pour le synthetique
        elif mask is not None:
            m = torch.from_numpy((np.asarray(mask.crop((off, off, off + self.crop, off + self.crop))) > 127)
                                 .astype(np.float32))
        else:
            m = torch.zeros(self.crop, self.crop)          # authentique : masque vide
        return x, r["label"], m
