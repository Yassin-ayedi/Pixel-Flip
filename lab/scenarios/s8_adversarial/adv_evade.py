"""S8 - Adversarial evasion of the v5 detector (MITRE ATLAS AML.T0015 / AML.T0043).

Unlike laundering (S2 --launder), the attacker OPTIMISES a perturbation against the model to
drive its score under the alarm threshold while the forgery stays visible. Worst case, realistic
assumption: the attacker exfiltrated the weights (S4 compromise) or the model is public, so the
attack is white-box.

v5 reads plain RGB (no hand-made, non-differentiable signals as in phase 1), so the whole
pipeline is differentiable: PGD with a bounded L-infinity budget on the full image, through the
receiver's own tiling (256 px tiles) and its own image score max(mean P(synthetic), max P(edited)).

1. take a REAL product from the distribution server (or --image), paste a block of another
   product into it (the same visible forgery as S2's forge.py);
2. PGD against the deployed model and per-format thresholds (detector.json);
3. measure the score before/after on the receiver's true detect(), plus a JPEG "squeeze" check;
4. save the adversarial PNG for delivery (run_s8.sh signs it with the S2 stolen key).

    python -m lab.scenarios.s8_adversarial.adv_evade --eps 4 --steps 60      # from the repo root
"""
from __future__ import annotations

import argparse
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.pipeline.detector import CROP, load_detector, tile_grid

MODEL = "outputs/gdd/gdd_convnext_dinov3_v5.pt"
CONFIG = "lab/services/receiver/detector.json"


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=15) as r:
        return r.read()


def two_real_products(upstream: str) -> tuple[np.ndarray, np.ndarray, str]:
    listing = json.loads(fetch(upstream + "/products/"))
    pngs = sorted(e["name"] for e in listing if e.get("type") == "file" and e["name"].endswith(".png")
                  and e["name"].startswith("VHR-") and "FORGED" not in e["name"] and "ADV" not in e["name"])
    if len(pngs) < 2:
        raise SystemExit("need at least 2 real products on the distribution server")
    load = lambda n: np.asarray(Image.open(io.BytesIO(fetch(upstream + "/products/" + n))).convert("RGB"))
    return load(pngs[-2]).copy(), load(pngs[-3] if len(pngs) > 2 else pngs[-1]), pngs[-2]


def splice(target: np.ndarray, donor: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Same visible forgery as forge.py: a block of another image pasted in (a 'structure' that
    was not there)."""
    h, w = target.shape[:2]
    bh, bw = max(8, h // 3), max(8, w // 3)
    y, x = int(rng.integers(0, h - bh + 1)), int(rng.integers(0, w - bw + 1))
    dh, dw = donor.shape[:2]
    bh, bw = min(bh, dh), min(bw, dw)
    dy, dx = int(rng.integers(0, dh - bh + 1)), int(rng.integers(0, dw - bw + 1))
    out = target.copy()
    out[y:y + bh, x:x + bw] = donor[dy:dy + bh, dx:dx + bw]
    return out


def jpeg(a: np.ndarray, q: int) -> np.ndarray:
    buf = io.BytesIO(); Image.fromarray(a).save(buf, format="JPEG", quality=q)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--upstream", default="http://192.168.56.10:8080")
    ap.add_argument("--image", help="attack this local image instead of a live product")
    ap.add_argument("--eps", type=float, default=4.0, help="L-infinity budget in grey levels (0-255)")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--lr", type=float, default=0.5, help="PGD step in grey levels")
    ap.add_argument("--seed", type=int, default=8)
    ap.add_argument("--out", default="outputs/s8/adv.png")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    det = load_detector(a.model, a.config)
    rng = np.random.default_rng(a.seed)
    if a.image:
        target = np.asarray(Image.open(a.image).convert("RGB"))
        donor, src = target[::-1, ::-1].copy(), a.image          # pasted from elsewhere in the same image
    else:
        target, donor, src = two_real_products(a.upstream)
    forged = splice(target, donor, rng)
    d0 = det.detect(forged)
    print(f"target {src}  {forged.shape[1]}x{forged.shape[0]}  profile {d0.profile}  "
          f"alarm threshold {d0.suspect:.3f}", flush=True)
    print(f"spliced forgery score (receiver pipeline): {d0.score:.3f}  -> {d0.level.upper()}", flush=True)

    dev = torch.device(a.device)
    model = det.model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    native = d0.profile == "s2_64"
    padded, boxes = (forged.astype(np.float32), []) if native else tile_grid(forged)   # the receiver's own tiling
    x0 = torch.from_numpy(padded / 255.0).float().permute(2, 0, 1).unsqueeze(0).to(dev)
    eps, step = a.eps / 255.0, a.lr / 255.0
    x = x0.clone()
    h, w = forged.shape[:2]
    for i in range(a.steps):
        x.requires_grad_(True)
        z = (x - 0.5) / 0.25                                       # same normalisation as _norm
        if native:
            batch = z
        else:
            batch = torch.cat([z[:, :, y:y + CROP, x0_:x0_ + CROP] for x0_, y in boxes])
        c, _ = model(batch)
        P = torch.softmax(c.float(), 1)
        score = torch.maximum(P[:, 2].mean(), P[:, 1].max())         # the receiver's image score
        if native:
            score = 1 - P[0, 0]
        # Loss: cross-entropy of every tile toward 'authentic'. It does not saturate when the model
        # is certain (P(edited) = 1.000 gives a zero softmax gradient, so PGD on the score stalls).
        loss = torch.nn.functional.cross_entropy(c.float(), torch.zeros(len(c), dtype=torch.long, device=dev),
                                                 reduction="sum")
        g, = torch.autograd.grad(loss, x)
        with torch.no_grad():
            x = x - step * g.sign()
            x = torch.max(torch.min(x, x0 + eps), x0 - eps).clamp(0, 1)
        x = x.detach()
        if i % 10 == 0:
            print(f"  step {i:3d}  score {score.item():.3f}  loss {loss.item():.2f}", flush=True)
    model.cpu()
    adv = (x[0].permute(1, 2, 0).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)[:h, :w]
    d1 = det.detect(adv)
    diff = adv.astype(int) - forged.astype(int)
    print(f"adversarial score (receiver pipeline): {d1.score:.3f}  -> {d1.level.upper()}  "
          f"(L-inf {int(np.abs(diff).max())}, RMSE {float(np.sqrt((diff ** 2).mean())):.2f} grey levels)", flush=True)
    for q in (90, 75, 50):
        print(f"  defense check, JPEG q{q} squeeze before scoring: {det.detect(jpeg(adv, q)).score:.3f}", flush=True)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(adv).save(out)
    Image.fromarray(forged).save(out.with_name(out.stem + "_forged_only.png"))
    print(f"evaded alarm threshold {d1.suspect:.3f}? "
          f"{'YES - attacker wins layer 2' if d1.score < d1.suspect else 'NO - detector held'}", flush=True)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
