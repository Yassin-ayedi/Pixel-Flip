"""Defense (S3) : detection de quasi-doublons par empreinte perceptuelle (dHash).

La memoire anti-rejeu de la couche 1 ne compare que des hash SHA-256 exacts : un simple
re-encodage ou quelques pixels modifies suffisent a la contourner (voir reports (security assessment),
S3). Une empreinte PERCEPTUELLE reste quasi identique apres re-compression, redimensionnement
leger ou modification de quelques pixels : on peut ainsi reconnaitre une image deja acceptee,
renvoyee comme neuve.

dHash (difference hash) : on reduit l'image en niveaux de gris a (taille+1 x taille), puis on
compare chaque pixel a son voisin de droite -> un bit par comparaison. Deux images proches
donnent peu de bits differents (distance de Hamming faible) ; deux scenes differentes en
donnent beaucoup. Pur Pillow + numpy, aucune dependance nouvelle.

Choix du seuil : par defaut 12 bits sur 256 (~5 %). Verifie empiriquement : une image
re-encodee ou a quelques pixels pres reste < 6 bits ; deux tuiles EuroSAT differentes sont
a > 90 bits.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

HASH_SIDE = 16                       # 16x16 -> 256 bits
NEAR_DUP_BITS = 12                   # distance de Hamming max pour un quasi-doublon


def dhash(image_path, side: int = HASH_SIDE) -> str:
    """Empreinte perceptuelle en hexadecimal (side*side bits)."""
    img = Image.open(image_path).convert("L").resize((side + 1, side), Image.BILINEAR)
    a = np.asarray(img, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()           # comparaison au voisin de droite
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return format(value, f"0{(side * side) // 4}x")


def hamming(a_hex: str, b_hex: str) -> int:
    return bin(int(a_hex, 16) ^ int(b_hex, 16)).count("1")


def nearest(phash: str, index: list[dict]) -> tuple[int, dict | None]:
    """Entree la plus proche de l'index (liste de {image_id, phash, ...}) et sa distance."""
    best_d, best = 256, None
    for e in index:
        d = hamming(phash, e["phash"])
        if d < best_d:
            best_d, best = d, e
    return best_d, best


def load_index(path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def append_index(path, image_id: str, phash: str, accepted_at: str) -> None:
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps({"image_id": image_id, "phash": phash, "accepted_at": accepted_at}) + "\n")
