"""Defense (S6) : plausibilite geographique des metadonnees.

La couche 1 verifie que les coordonnees sont des NOMBRES valides (lat in [-90,90], lon in
[-180,180]) et que l'horodatage est frais. Elle ne verifie PAS que le lieu est plausible : un
faux signe avec la cle volee peut revendiquer n'importe ou (une inondation a des coordonnees que
le satellite n'a jamais survolees, ou en pleine mer). La cryptographie prouve l'origine, pas la
VERITE de ce qui est affirme.

Ce controle semantique compare le lieu revendique a la zone d'interet (AOI) que le segment sol
image reellement. Hors zone -> REVIEW GEO_IMPLAUSIBLE (pas REJECTED : une tache exceptionnelle
hors AOI peut etre legitime, un humain tranche).
"""
from __future__ import annotations

import json
from pathlib import Path


def load_aoi(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def check(lat, lon, aoi) -> tuple[bool, str]:
    """(plausible, detail). plausible=True si pas d'AOI, pas de coords, ou dans la zone."""
    if aoi is None:
        return True, "no AOI configured"
    if not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
        return True, "no numeric coordinates to check"
    inside = (aoi["lat_min"] <= lat <= aoi["lat_max"] and aoi["lon_min"] <= lon <= aoi["lon_max"])
    box = f"[{aoi['lat_min']}..{aoi['lat_max']}, {aoi['lon_min']}..{aoi['lon_max']}]"
    return inside, f"claimed ({lat}, {lon}) {'inside' if inside else 'OUTSIDE'} AOI {box}"
