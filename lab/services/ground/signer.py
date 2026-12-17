"""Signing station: the trust anchor of the ground segment.

On first start it generates a random Ed25519 key in its own volume (/keys). The
private key never leaves this container; only the public key is exported
(public_key.json) and enrolled on the receiver out of band.

For each job in the spool outbox it signs the image with the Phase 1 signer
(src/pipeline/sender.py) and publishes image, manifest and signature to the
distribution area. Files are prepared in a staging folder and moved into
place, image last, so the distribution server never shows a half-written product.
Every signature is appended to signing_log.jsonl (used later to detect a stolen key).
"""
from __future__ import annotations

import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from src.pipeline.sender import sign_image

OUTBOX = Path(os.environ.get("OUTBOX", "/spool/outbox"))
STAGING = Path(os.environ.get("STAGING", "/dist/staging"))
PRODUCTS = Path(os.environ.get("PRODUCTS", "/dist/products"))
KEY_DIR = Path(os.environ.get("KEY_DIR", "/keys"))
KEY_ID = os.environ.get("KEY_ID", "eo-ground-s2-2026a")
POLL = 1.0


def load_or_create_key() -> Ed25519PrivateKey:
    path = KEY_DIR / "signing_key.pem"
    if path.exists():
        key = serialization.load_pem_private_key(path.read_bytes(), password=None)
        print(f"signer: loaded key {KEY_ID}", flush=True)
    else:
        key = Ed25519PrivateKey.generate()
        path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                           serialization.NoEncryption()))
        path.chmod(0o600)
        print(f"signer: generated a NEW random key {KEY_ID}", flush=True)
    pub = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
    (KEY_DIR / "public_key.json").write_text(json.dumps({"key_id": KEY_ID, "public_key_hex": pub}, indent=2),
                                             encoding="utf-8")
    print(f"signer: public key {pub}", flush=True)
    return key


def sign_job(key: Ed25519PrivateKey, meta_path: Path) -> None:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    image_id = meta["image_id"]
    src_png = OUTBOX / f"{image_id}.png"
    staged = STAGING / f"{image_id}.png"
    shutil.copyfile(src_png, staged)
    observed = datetime.strptime(meta["observed"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    signed_at = datetime.now(timezone.utc).replace(microsecond=0)
    m_path, s_path = sign_image(staged, image_id, observed=observed, signed_at=signed_at, key_id=KEY_ID,
                                sensor_id=meta["sensor_id"], latitude=meta["latitude"],
                                longitude=meta["longitude"], private_key=key)
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    for p in (m_path, s_path, staged):                 # image last
        os.replace(p, PRODUCTS / p.name)
    with (PRODUCTS / "signing_log.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps({"image_id": image_id, "sha256": manifest["sha256"], "key_id": KEY_ID,
                              "signed_at": manifest["signed_at"]}) + "\n")
    src_png.unlink()
    meta_path.unlink()
    print(f"signed    {image_id}  sha256 {manifest['sha256'][:16]}...  key {KEY_ID}", flush=True)


if __name__ == "__main__":
    for d in (OUTBOX, STAGING, PRODUCTS, KEY_DIR):
        d.mkdir(parents=True, exist_ok=True)
    key = load_or_create_key()
    while True:
        for meta_path in sorted(OUTBOX.glob("*.meta.json")):
            if (OUTBOX / meta_path.name.replace(".meta.json", ".png")).exists():
                sign_job(key, meta_path)
        time.sleep(POLL)
