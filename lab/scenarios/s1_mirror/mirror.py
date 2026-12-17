"""S1 - Miroir de distribution compromis (tourne sur eo-attacker, Kali).

L'attaquant controle un miroir/CDN par lequel passent les produits. Il relaie le vrai
serveur de distribution du segment sol (192.168.56.10:8080) mais altere les images au
passage. Il ne possede PAS la cle privee de l'emetteur : toute alteration casse donc la
provenance, et la couche 1 du recepteur la rejette.

Quatre modes, du plus simple au plus elabore :
  hash_mismatch : image modifiee, manifeste et signature d'origine      -> HASH_MISMATCH
  sig_invalid   : image modifiee + hash du manifeste corrige, vieille sig -> SIG_INVALID
  key_unknown   : image modifiee, manifeste re-signe avec la cle de l'attaquant -> KEY_UNKNOWN
  sig_missing   : image modifiee, signature supprimee                    -> SIG_MISSING

    python3 mirror.py --mode hash_mismatch --upstream http://192.168.56.10:8080 --port 8080

Dependances : Python 3, Pillow. cryptography seulement pour key_unknown (ignore sinon).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

SIGNING_PREFIX = b"TSYP14-IMG-MANIFEST-v1\n"          # label public, reconstitue par l'attaquant
ATTACKER_KEY_ID = "attacker-forged-key"

ARGS = None
_ATTACKER_KEY = None


def signing_input(manifest: dict) -> bytes:
    body = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return SIGNING_PREFIX + body.encode("utf-8")


def fetch(path: str) -> bytes | None:
    try:
        with urllib.request.urlopen(ARGS.upstream + path, timeout=8) as r:
            return r.read()
    except Exception:
        return None


def tamper_image(png: bytes) -> bytes:
    """Colle un bloc vif dans un coin (fausse 'retouche' visible)."""
    im = Image.open(io.BytesIO(png)).convert("RGB")
    a = np.asarray(im).copy()
    h, w = a.shape[:2]
    bh, bw = max(4, h // 4), max(4, w // 4)
    a[h - bh:h, w - bw:w] = [220, 30, 30]
    out = io.BytesIO()
    Image.fromarray(a).save(out, format="PNG")
    return out.getvalue()


def attacker_key():
    global _ATTACKER_KEY
    if _ATTACKER_KEY is None:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        _ATTACKER_KEY = Ed25519PrivateKey.generate()
    return _ATTACKER_KEY


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):          # silencieux
        pass

    def _send(self, body: bytes, ctype: str, code: int = 200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path
        up = fetch(path)
        mode = ARGS.mode
        if up is None:
            self.send_response(502); self.end_headers(); return

        # Listing : relaye tel quel (memes identifiants de produits).
        if path.rstrip("/").endswith("/products"):
            self._send(up, "application/json"); return

        if path.endswith(".png"):
            self._send(tamper_image(up), "image/png"); return

        if path.endswith(".manifest.json"):
            if mode == "hash_mismatch":
                self._send(up, "application/json"); return          # manifeste d'origine
            manifest = json.loads(up)
            base = path.rsplit(".manifest.json", 1)[0] + ".png"
            tam = tamper_image(fetch(base))
            manifest["sha256"] = hashlib.sha256(tam).hexdigest()     # hash de l'image modifiee
            manifest["size_bytes"] = len(tam)
            if mode == "key_unknown":
                manifest["key_id"] = ATTACKER_KEY_ID
            self._send((json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode(), "application/json")
            return

        if path.endswith(".manifest.sig"):
            if mode == "sig_missing":
                self.send_response(404); self.end_headers(); return
            if mode == "key_unknown":
                base = path.rsplit(".manifest.sig", 1)[0]
                manifest = json.loads(fetch(base + ".manifest.json"))
                tam = tamper_image(fetch(base + ".png"))
                manifest["sha256"] = hashlib.sha256(tam).hexdigest()
                manifest["size_bytes"] = len(tam)
                manifest["key_id"] = ATTACKER_KEY_ID
                import base64
                sig = attacker_key().sign(signing_input(manifest))
                self._send(base64.b64encode(sig) + b"\n", "text/plain"); return
            self._send(up, "text/plain"); return                     # sig d'origine (invalide)

        self._send(up, "application/octet-stream")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True,
                    choices=["hash_mismatch", "sig_invalid", "key_unknown", "sig_missing"])
    ap.add_argument("--upstream", default="http://192.168.56.10:8080")
    ap.add_argument("--port", type=int, default=8080)
    ARGS = ap.parse_args()
    print(f"S1 mirror: mode={ARGS.mode} upstream={ARGS.upstream} port={ARGS.port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", ARGS.port), Handler).serve_forever()
