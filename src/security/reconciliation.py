"""Defense (S2 extension) : reconciliation avec le journal de signatures.

Le poste de signature inscrit CHAQUE signature legitime dans signing_log.jsonl (image_id,
sha256, key_id, signed_at), publie a cote des produits. Un faux signe HORS du poste avec la
cle volee n'y figure jamais. Le recepteur verifie que chaque produit accepte (cle de confiance)
figure bien au journal ; s'il manque apres un court delai de grace -> KEY_COMPROMISE.

Ce controle NE REGARDE PAS les pixels : il attrape le faux meme quand le blanchiment a evade la
couche 2 (voir reports (security assessment)). Delai de grace : le poste publie l'image puis inscrit
la ligne du journal juste apres ; on laisse donc passer quelques tours avant de crier au loup,
pour ne pas accuser un produit legitime dont la ligne n'est pas encore ecrite.
"""
from __future__ import annotations

import json


def parse_signing_log(data: bytes | None) -> set[tuple[str, str]]:
    """Ensemble des (key_id, sha256) presents au journal. data=None (journal absent) -> vide."""
    pairs: set[tuple[str, str]] = set()
    if not data:
        return pairs
    for line in data.decode("utf-8", "replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            e = json.loads(line)
            pairs.add((e.get("key_id"), e.get("sha256")))
        except ValueError:
            pass
    return pairs


def is_logged(key_id: str, sha256: str, log_pairs: set[tuple[str, str]]) -> bool:
    return (key_id, sha256) in log_pairs
