"""Analyse de bout en bout d'une image recue (v0.1).

    python -m src.pipeline.analyze --image X.png --manifest X.manifest.json

Couche 1, provenance (src/security) : l'image vient-elle d'un emetteur de
confiance, et est-elle intacte depuis la signature ? Un echec arrete tout :
un contenu dont l'origine n'est pas prouvee n'est pas analyse comme fiable.
Couche 2, pixels (src/pipeline/detector.py : v5 ou ForensicUNet de phase 1) : l'image
a-t-elle ete retouchee AVANT d'etre signee ? La signature ne peut pas le voir ; le detecteur, si.
v5 rend deux niveaux : SUSPECTED (alarme) et REVIEW (bande ou un analyste regarde).

Sorties : rapport JSON, rapport HTML autonome, image avec le masque superpose.
Un score de modele n'est jamais une preuve.
"""
from __future__ import annotations

import argparse
import base64
from html import escape
import io
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

from src.forensics.signals import forensic_inputs
from src.models.forensic_unet import ForensicUNet
from src.security import security_assessment as sa
from src.security.adapter import DEFAULT_CONFIG_DIR, to_validation_report
from src.utils.contracts import (ClassificationOutput, ForensicReport, LocalizationOutput,
                                 ValidationStatus)

TILE = 64                      # taille des vignettes EuroSAT vues a l'entrainement
MASK_THRESHOLD = 0.5
DEFAULT_MODEL = "outputs/forensic_unet_robust.pt"
LIMITATIONS = [
    "A model score is evidence for an analyst, never proof of manipulation or authenticity.",
    "Provenance checks prove origin and integrity since signing; they cannot see edits made "
    "before signing, nor protect against a stolen signing key.",
]


def load_model(path=DEFAULT_MODEL):
    ckpt = torch.load(path, map_location="cpu")
    model = ForensicUNet(base=ckpt["base"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, float(ckpt["threshold"])


def load_rgb_uint8(path) -> np.ndarray:
    """Image 8 bits RGB (H, W, 3). Les GeoTIFF multibandes ou 16 bits passent par
    le pretraitement (choix des bandes RGB, normalisation) puis sont quantifies."""
    try:
        with Image.open(path) as im:
            if im.mode in ("RGB", "RGBA", "L", "P"):
                return np.asarray(im.convert("RGB"), dtype=np.uint8)
    except Exception:
        pass
    from src.preprocessing.preprocess import load_image, normalize_to_unit, select_bands
    arr, dtype = load_image(path)
    rgb, _ = select_bands(arr)
    x, _ = normalize_to_unit(rgb, dtype)
    return (np.clip(x, 0, 1) * 255).round().astype(np.uint8).transpose(1, 2, 0)


def _tile_starts(n: int) -> list[int]:
    if n <= TILE:
        return [0]
    starts = list(range(0, n - TILE + 1, TILE))
    if starts[-1] != n - TILE:
        starts.append(n - TILE)          # derniere vignette alignee sur le bord
    return starts


@torch.no_grad()
def detect(model, image: np.ndarray) -> tuple[float, np.ndarray, dict]:
    """Analyse par vignettes de 64x64 (comme a l'entrainement).
    Score image = maximum des scores des vignettes ; masque = moyenne des recouvrements."""
    h, w = image.shape[:2]
    if h < TILE or w < TILE:
        tiles, boxes = [image], [(0, 0, h, w)]
    else:
        tiles, boxes = [], []
        for y in _tile_starts(h):
            for x in _tile_starts(w):
                tiles.append(image[y:y + TILE, x:x + TILE])
                boxes.append((y, x, TILE, TILE))
    t0 = time.perf_counter()
    inputs = forensic_inputs(np.stack(tiles))
    t1 = time.perf_counter()
    cls_logits, mask_logits = model(inputs)
    t2 = time.perf_counter()
    scores = torch.sigmoid(cls_logits).numpy()
    probs = torch.sigmoid(mask_logits)[:, 0].numpy()
    acc, cnt = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    for p, (y, x, th, tw) in zip(probs, boxes):
        acc[y:y + th, x:x + tw] += p[:th, :tw]
        cnt[y:y + th, x:x + tw] += 1
    return float(scores.max()), acc / np.maximum(cnt, 1), {
        "signals_ms": 1000 * (t1 - t0), "model_ms": 1000 * (t2 - t1), "tiles": len(tiles)}


def _overlay(image: np.ndarray, mask_prob: np.ndarray, kind: Optional[str] = None) -> np.ndarray:
    out = image.astype(np.float32).copy()
    red = np.array([230, 30, 30], np.float32)
    if kind == "synthetic":              # image IA : c'est TOUTE l'image, on l'encadre
        b = max(2, min(image.shape[:2]) // 24)
        for sl in ((slice(0, b), slice(None)), (slice(-b, None), slice(None)),
                   (slice(None), slice(0, b)), (slice(None), slice(-b, None))):
            out[sl] = red
        return out.clip(0, 255).astype(np.uint8)
    flagged = mask_prob >= MASK_THRESHOLD
    out[flagged] = 0.45 * out[flagged] + 0.55 * red
    return out.clip(0, 255).astype(np.uint8)


def _flagged(c) -> bool:
    """Regions dessinees quand le score atteint la bande REVIEW (ou le seuil, s'il n'y en a qu'un)."""
    if c is None:
        return False
    low = c.review_threshold if c.review_threshold is not None else c.threshold
    return c.score >= low


def _heatmap(mask_prob: np.ndarray) -> np.ndarray:
    p = mask_prob.clip(0, 1)
    return np.stack([255 * p, 40 * (1 - p), 90 * (1 - p)], -1).astype(np.uint8)


def _png_b64(arr: np.ndarray, min_side: int = 256) -> str:
    im = Image.fromarray(arr)
    f = max(1, min_side // max(1, min(im.size)))
    if f > 1:
        im = im.resize((im.width * f, im.height * f), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _verdict(v, c) -> tuple[str, str]:
    codes = ", ".join(v.reason_codes)
    if v.status is ValidationStatus.FAILED:
        return "REJECTED", (f"Provenance or integrity check failed ({codes}). The content cannot be "
                            "trusted, so it is not passed to the analysts or the models.")
    score, thr = c.score, c.threshold
    rev = c.review_threshold if c.review_threshold is not None else thr
    what = {"synthetic": "AI generation (whole image)", "edited": "a local edit"}.get(c.kind, "manipulation")
    if score >= thr:
        pixel = f"pixel evidence of {what} (model score {score:.2f} >= alarm threshold {thr:.2f})"
    elif score >= rev:
        pixel = f"weak pixel evidence of {what} (score {score:.2f} in the review band {rev:.2f} to {thr:.2f})"
    else:
        pixel = f"no pixel evidence of the tested manipulation types (score {score:.2f} < {rev:.2f})"
    if v.status is ValidationStatus.REVIEW:
        return "REVIEW", f"Signed by a trusted key, but metadata checks failed ({codes}); {pixel}. A human must review."
    if score >= thr:
        return "SUSPECTED", ("Origin and integrity verified, yet " + pixel +
                             ": the image was most likely manipulated before it was signed.")
    if score >= rev:
        return "REVIEW", ("Origin and integrity verified, but " + pixel +
                          ". Not an alarm: an analyst should look at the marked area.")
    return "NOT_DETECTED", "Origin and integrity verified; " + pixel + "."


def analyze(image_path, manifest_path, sig_path=None, *, config_dir=DEFAULT_CONFIG_DIR,
            ledger: Optional[dict] = None, now=None, model=None, threshold: Optional[float] = None,
            model_path=DEFAULT_MODEL, out_dir: Optional[str] = None,
            ground_truth_mask: Optional[np.ndarray] = None, detector=None,
            detector_config=None) -> ForensicReport:
    """detector : objet de src.pipeline.detector (recepteur). Sinon (model, threshold) de phase 1,
    ou chargement de model_path (+ detector_config pour v5)."""
    from src.pipeline.detector import PhaseOneDetector, load_detector
    cfg = Path(config_dir)
    if detector is None:
        detector = (PhaseOneDetector(model, threshold) if model is not None
                    else load_detector(model_path, detector_config))
    t0 = time.perf_counter()
    result = sa.assess(image_path, manifest_path,
                       sig_path if sig_path is not None else sa.default_sig_path(manifest_path),
                       trust_store=sa.load_trust_store(cfg / "trusted_keys.json"),
                       policy=sa.load_policy(cfg / "policy.json"),
                       ledger=ledger if ledger is not None else sa.load_ledger(cfg / "ledger.json"),
                       now=now or sa.load_reference_time(cfg / "reference_time.txt"))
    t_sec = 1000 * (time.perf_counter() - t0)
    v = to_validation_report(result)
    report = ForensicReport(validation=v, limitations=list(detector.limitations) + list(LIMITATIONS),
                            timings_ms={"security_ms": t_sec})
    image = None
    if v.status is not ValidationStatus.FAILED:
        image = load_rgb_uint8(image_path)
        d = detector.detect(image)
        report.classification = ClassificationOutput(
            score=d.score, threshold=d.suspect, decision=d.score >= d.suspect, review_threshold=d.review,
            profile=d.profile, kind=d.kind, detector=detector.name)
        report.localization = LocalizationOutput(mask_prob=d.mask_prob,
                                                 mask_binary=(d.mask_prob >= MASK_THRESHOLD).astype(np.uint8))
        report.timings_ms.update(d.timings)
        if ground_truth_mask is not None:
            from src.utils.metrics import segmentation_metrics
            report.artifacts["iou_vs_ground_truth"] = segmentation_metrics(
                report.localization.mask_binary, ground_truth_mask)["iou"]
    report.timings_ms["total_ms"] = 1000 * (time.perf_counter() - t0)
    report.verdict, report.explanation = _verdict(v, report.classification)
    if v.status is ValidationStatus.PASSED and report.verdict == "REVIEW":
        report.warnings.append("PIXEL_REVIEW")
    if out_dir:
        write_outputs(report, image, Path(out_dir), Path(image_path).stem)
    return report


def report_to_dict(r: ForensicReport) -> dict:
    d = {"verdict": r.verdict, "explanation": r.explanation,
         "validation": {**asdict(r.validation), "status": r.validation.status.value},
         "classification": asdict(r.classification) if r.classification else None,
         "localization": None, "warnings": r.warnings, "limitations": r.limitations,
         "timings_ms": r.timings_ms, "artifacts": r.artifacts}
    if r.localization is not None:
        m = r.localization.mask_binary
        ys, xs = np.nonzero(m)
        d["localization"] = {"flagged_fraction": float(m.mean()),
                             "bbox_yxhw": [int(ys.min()), int(xs.min()), int(np.ptp(ys) + 1), int(np.ptp(xs) + 1)]
                             if len(ys) else None, "shape": list(m.shape)}
    return d


def write_outputs(r: ForensicReport, image: Optional[np.ndarray], out: Path, stem: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if image is not None and r.localization is not None and _flagged(r.classification):
        Image.fromarray(_overlay(image, r.localization.mask_prob, r.classification.kind)).save(
            out / f"{stem}_overlay.png")
        r.artifacts["overlay_png"] = str(out / f"{stem}_overlay.png")
    r.artifacts["report_json"] = str(out / f"{stem}_report.json")
    r.artifacts["report_html"] = str(out / f"{stem}_report.html")
    (out / f"{stem}_report.json").write_text(json.dumps(report_to_dict(r), indent=2), encoding="utf-8")
    (out / f"{stem}_report.html").write_text(render_html([(stem, r, image)], "Forensic report"), encoding="utf-8")


_CSS = """
:root{--bg:#0a0d11;--pane:#0f141a;--head:#141b23;--line:#233040;--line2:#1a2430;--ink:#c9d3dd;--dim:#6f8193;
--hl:#e8eef4;--cyan:#4fb3d9;--nom:#3fb950;--wrn:#e3b341;--sus:#f0883e;--alm:#f85149;
--mono:"Cascadia Mono","JetBrains Mono",Consolas,"DejaVu Sans Mono",ui-monospace,monospace;color-scheme:dark}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:12px/1.45 var(--mono)}
.bar{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;align-items:baseline;padding:6px 12px;
background:#0d1218;border-bottom:1px solid var(--line)}
.sys{color:var(--bg);background:var(--cyan);font-weight:700;padding:1px 6px;letter-spacing:.08em;margin-right:10px}
.ttl{color:var(--hl);font-weight:600;letter-spacing:.14em}.dim{color:var(--dim)}
main{max-width:1180px;margin:0 auto;padding:14px 12px 32px}
.intro{color:var(--dim);margin:0 0 12px}
.pane{background:var(--pane);border:1px solid var(--line);margin:0 0 12px}
h2{margin:0;padding:5px 8px;font-size:11px;font-weight:600;letter-spacing:.12em;color:var(--dim);background:var(--head);
border-bottom:1px solid var(--line);display:flex;gap:10px;align-items:center;flex-wrap:wrap}
h2 .id{color:var(--hl)}h3{margin:0 0 6px;font-size:11px;letter-spacing:.12em;color:var(--dim);font-weight:600}
.st{font-weight:700;letter-spacing:.06em;padding:0 6px}.st-NOT_DETECTED{color:var(--nom);border:1px solid var(--nom)}
.st-REVIEW{color:var(--bg);background:var(--wrn)}.st-SUSPECTED{color:var(--bg);background:var(--sus)}
.st-REJECTED{color:#fff;background:var(--alm)}
.l1-PASSED{color:var(--nom)}.l1-REVIEW{color:var(--wrn)}.l1-FAILED{color:var(--alm)}
.body{display:grid;grid-template-columns:auto minmax(0,1fr);gap:16px;padding:12px}
.frames{display:flex;gap:8px;flex-wrap:wrap}.frames figure{margin:0;width:176px}
.frames img{width:176px;height:176px;image-rendering:pixelated;display:block;border:1px solid var(--line);background:#000}
.frames .off{opacity:.25}
figcaption{font-size:10px;color:var(--dim);letter-spacing:.08em;margin-top:3px;text-transform:uppercase}
dl{margin:0;display:grid;grid-template-columns:max-content minmax(0,1fr);gap:2px 14px;align-content:start}
dt{color:var(--dim);font-size:10px;letter-spacing:.1em;padding-top:2px}dd{margin:0;color:var(--hl);overflow-wrap:anywhere}
.assess{margin:0 12px 12px;padding:6px 10px;border-left:3px solid var(--nom);background:#0c1117}
.assess.v-SUSPECTED{border-left-color:var(--sus)}.assess.v-REVIEW{border-left-color:var(--wrn)}
.assess.v-REJECTED{border-left-color:var(--alm)}.assess p{margin:0}
.checks{padding:0 12px 12px}.checks ul{list-style:none;margin:0;padding:0;display:grid;
grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:2px 14px}
.checks li{display:flex;gap:7px;align-items:center;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.checks li i{flex:none;width:8px;height:8px;background:var(--nom)}.checks li.f{color:var(--alm)}.checks li.f i{background:var(--alm)}
.checks .step{color:var(--dim);font-size:10px;letter-spacing:.06em;min-width:66px;text-transform:uppercase}
.tim{padding:6px 12px;border-top:1px solid var(--line2);color:var(--dim);font-size:11px}
.lim{margin:0;padding:8px 12px 10px 28px}.lim li{margin:2px 0}
@media (max-width:760px){.body{grid-template-columns:minmax(0,1fr)}}
@media print{:root{--bg:#fff;--pane:#fff;--head:#f1f3f5;--line:#c9ced4;--line2:#e3e6ea;--ink:#1d2329;--dim:#5b6670;
--hl:#000;--nom:#1a7f37;--sus:#bc4c00;--alm:#cf222e;--wrn:#9a6700;color-scheme:light}
.pane{break-inside:avoid}.bar{background:#fff}.assess{background:#fff}}
"""


def _check_list(checks) -> str:
    items = []
    for c in checks:
        ok = bool(c.get("passed"))
        code = "" if ok else f" · {escape(str(c.get('code', 'FAIL')))}"
        tip = escape(f"{c.get('step')}: {c.get('check')} {c.get('detail', '')}".strip())
        items.append(f'<li class="{"" if ok else "f"}" title="{tip}"><i></i><span class="step">{escape(str(c.get("step")))}</span>'
                     f'{escape(str(c.get("check")))}{code}</li>')
    return "".join(items)


def _card(name: str, r: ForensicReport, image: Optional[np.ndarray], note: str = "") -> str:
    v = r.validation
    ev = v.evidence
    flagged = r.localization is not None and _flagged(r.classification)
    c = r.classification
    frames = ""
    if image is not None:
        frames += (f'<figure><img alt="received image" src="data:image/png;base64,{_png_b64(image)}">'
                   f'<figcaption>RX image · {image.shape[1]}×{image.shape[0]}</figcaption></figure>')
        # Regions are drawn only when the image score reaches the threshold, otherwise the page would contradict the verdict.
        if flagged and c.kind == "synthetic":
            frames += (f'<figure><img alt="whole image flagged" src="data:image/png;base64,{_png_b64(_overlay(image, r.localization.mask_prob, "synthetic"))}">'
                       '<figcaption>L2 · whole image flagged (AI-generated)</figcaption></figure>')
        elif flagged:
            frames += (f'<figure><img alt="flagged regions" src="data:image/png;base64,{_png_b64(_overlay(image, r.localization.mask_prob))}">'
                       '<figcaption>L2 · flagged regions (red)</figcaption></figure>'
                       f'<figure><img alt="pixel probability map" src="data:image/png;base64,{_png_b64(_heatmap(r.localization.mask_prob))}">'
                       '<figcaption>L2 · pixel probability map</figcaption></figure>')
        elif r.localization is not None:
            frames += (f'<figure><img class="off" alt="" src="data:image/png;base64,{_png_b64(image)}">'
                       '<figcaption>L2 · No region flagged (score below threshold)</figcaption></figure>')
    else:
        frames = '<p class="dim">IMAGE NOT ANALYSED · REJECTED AT LAYER 1</p>'
    codes = ", ".join(v.reason_codes)
    if c is None:
        l2 = "not computed (rejected before analysis)"
    elif c.review_threshold is not None and c.review_threshold < c.threshold:
        l2 = f"{c.score:.4f} · review ≥ {c.review_threshold:.4f} · alarm ≥ {c.threshold:.4f}"
    else:
        l2 = f"{c.score:.4f} / {c.threshold:.4f}"
    rows = [
        ("STATUS", f'<span class="st st-{escape(r.verdict)}">{escape(r.verdict)}</span>'),
        ("L1 PROVENANCE", f'<span class="l1-{v.status.value}">{v.status.value}</span>' + (f" · {escape(codes)}" if codes else "")),
        ("L2 SCORE / THR", l2),
        ("L2 DETECTOR", escape(f"{c.detector or '-'} · {c.profile or '-'}" + (f" · {c.kind}" if c.kind else ""))
         if c else "-"),
        ("IMAGE FILE", escape(str(ev.get("image_file") or "-"))),
        ("SHA-256", escape(v.sha256 or "-")),
        ("KEY", escape(str(ev.get("key_id") or "-"))),
        ("POLICY", escape(str(ev.get("policy_version") or "-"))),
        ("ASSESSED", escape(str(ev.get("assessed_at") or "-"))),
        ("MODULE", escape(str(ev.get("module_version") or "-"))),
    ]
    if "iou_vs_ground_truth" in r.artifacts:
        rows.append(("IOU VS TRUTH", f"{r.artifacts['iou_vs_ground_truth']:.2f}"))
    fields = "".join(f"<dt>{k}</dt><dd>{val}</dd>" for k, val in rows)
    checks = ev.get("checks", [])
    passed = sum(1 for ch in checks if ch.get("passed"))
    t = r.timings_ms
    note_html = f'<p class="intro" style="margin:8px 12px 0">{escape(note)}</p>' if note else ""
    return f"""<section class="pane"><h2>PRODUCT <span class="id">{escape(name)}</span>
<span class="st st-{escape(r.verdict)}">{escape(r.verdict)}</span></h2>{note_html}
<div class="body"><div class="frames">{frames}</div><dl>{fields}</dl></div>
<div class="assess v-{escape(r.verdict)}"><h3>ASSESSMENT</h3><p>{escape(r.explanation)}</p></div>
<div class="checks"><h3>L1 CHECKS · {passed}/{len(checks)} PASS</h3><ul>{_check_list(checks)}</ul></div>
<div class="tim">PROC ms · security {t.get('security_ms', 0):.1f} · signals {t.get('signals_ms', 0):.1f} ·
model {t.get('model_ms', 0):.1f} · total {t.get('total_ms', 0):.1f} (CPU)</div></section>"""


def render_html(items, title: str, intro: str = "") -> str:
    cards = "".join(_card(*it) for it in items)  # (nom, rapport, image[, note])
    lims = items[0][1].limitations if items and items[0][1].limitations else LIMITATIONS
    lim = "".join(f"<li>{escape(x)}</li>" for x in lims)
    stamp = time.strftime("%Y-%jT%H:%M:%SZ", time.gmtime())
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title><style>{_CSS}</style></head>
<body><header class="bar"><span><span class="sys">EO-RX</span><span class="ttl">{escape(title.upper())}</span></span>
<span class="dim">GENERATED {stamp}</span></header>
<main><p class="intro">{escape(intro) if intro else 'Two-layer check: provenance (signature, hash, metadata, replay) then pixel forensics (layer 2 detector named on each product).'}</p>
{cards}<section class="pane"><h2>LIMITS</h2><ul class="lim">{lim}</ul></section></main></body></html>"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Two-layer analysis of one received image")
    ap.add_argument("--image", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--sig")
    ap.add_argument("--config-dir", default=str(DEFAULT_CONFIG_DIR))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--detector-config", help="per-format thresholds of a v5 model (detector.json)")
    ap.add_argument("--now", help="assessment time YYYY-MM-DDTHH:MM:SSZ (default: reference_time.txt)")
    ap.add_argument("--out", default="outputs/reports")
    a = ap.parse_args()
    rep = analyze(a.image, a.manifest, a.sig, config_dir=a.config_dir, now=a.now,
                  model_path=a.model, detector_config=a.detector_config, out_dir=a.out)
    print(f"{rep.verdict}: {rep.explanation}")
    print(f"Report: {rep.artifacts.get('report_html')}")
