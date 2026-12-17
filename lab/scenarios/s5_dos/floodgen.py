"""S5 - Deni de service / entrees malveillantes (tourne sur eo-attacker).

L'attaquant ne cherche pas a tromper le verdict : il veut FAIRE TOMBER le recepteur (1 vCPU,
3 Go) ou le faire boucler, pour que plus aucune image ne soit verifiee. On fabrique des fichiers
piege, signes avec la cle volee (pour que seule la couche FORMAT soit en cause), et on verifie
que la couche 1 les rejette AVANT tout decodage et que le service reste debout.

Pieges produits :
  bomb       : PNG minuscule declarant 50000x50000 px (bombe de decompression)
  huge       : fichier de 105 Mo (au-dessus de max_file_size_mb = 100)
  malformed  : bons octets magiques PNG puis du charabia (echec de decodage)
  wrongmagic : contenu JPEG dans un fichier .png (octets magiques incoherents)

Dependances : Python 3, cryptography (signature). Sans cle volee, les fichiers sont quand meme
produits (le verdict portera aussi SIG_MISSING).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import secrets
import struct
import zlib
from datetime import datetime, timezone
from pathlib import Path

SIGNING_PREFIX = b"TSYP14-IMG-MANIFEST-v1\n"


def _chunk(typ: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + typ + data + struct.pack(">I", zlib.crc32(typ + data) & 0xffffffff)


def bomb_png(w: int, h: int) -> bytes:
    """PNG valide en-tete declarant wxh enormes, corps minuscule : bombe de decompression."""
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)        # 8 bits, RGB
    idat = _chunk(b"IDAT", zlib.compress(b"\x00" * 16))
    return sig + _chunk(b"IHDR", ihdr) + idat + _chunk(b"IEND", b"")


def make_payload(mode: str) -> bytes:
    if mode == "bomb":
        return bomb_png(50000, 50000)                          # 2.5e9 px >> max_pixels
    if mode == "huge":
        return b"\x89PNG\r\n\x1a\n" + os.urandom(105 * 1024 * 1024)   # 105 Mo > 100
    if mode == "malformed":
        return b"\x89PNG\r\n\x1a\n" + os.urandom(4096)         # magie PNG puis charabia
    if mode == "wrongmagic":
        return b"\xff\xd8\xff\xe0" + os.urandom(2048)          # octets JPEG dans un .png
    raise SystemExit(f"unknown mode {mode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["bomb", "huge", "malformed", "wrongmagic"])
    ap.add_argument("--key", help="cle volee (PEM) pour signer ; sinon pas de signature")
    ap.add_argument("--key-id", default="eo-ground-s2-2026a")
    ap.add_argument("--out", default="/tmp/dos")
    a = ap.parse_args()

    data = make_payload(a.mode)
    now = datetime.now(timezone.utc).replace(microsecond=0)
    image_id = f"S5-{now:%Y%m%dT%H%M%S}-{a.mode.upper()}"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"{image_id}.png").write_bytes(data)

    ts = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = {
        "manifest_version": 1, "image_id": image_id, "file_name": f"{image_id}.png",
        "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data),
        "metadata": {"timestamp": ts, "sensor_id": "WV-VHR", "latitude": 48.2, "longitude": 11.6},
        "key_id": a.key_id, "nonce": secrets.token_hex(16), "signed_at": ts,
    }
    (out / f"{image_id}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if a.key:
        from cryptography.hazmat.primitives import serialization
        key = serialization.load_pem_private_key(Path(a.key).read_bytes(), password=None)
        body = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        sig = key.sign(SIGNING_PREFIX + body.encode("utf-8"))
        (out / f"{image_id}.manifest.sig").write_text(base64.b64encode(sig).decode() + "\n", encoding="ascii")
    print(f"payload {a.mode}: {len(data)} bytes -> {image_id}", flush=True)
    print(image_id)


if __name__ == "__main__":
    main()
