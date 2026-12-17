"""Receiver service (eo-receiver): downloads new products and runs both layers on each.

A thin wrapper around the Phase 1 code. For every new product on the distribution
server it downloads <id>.png, <id>.manifest.json and <id>.manifest.sig, calls
src.pipeline.analyze.analyze() (layer 1: 22 provenance checks, layer 2: detector v5 with
per-format thresholds from detector.json: SUSPECTED = alarm, REVIEW = an analyst looks),
writes the JSON and HTML reports, records PASSED images in the ledger (replay memory)
and appends one event per product to events.jsonl for the SOC dashboard.

Configuration (environment, set by the systemd unit):
  DIST_URL    distribution server listing, default http://eo-ground:8080/products/
  CONFIG_DIR  trusted_keys.json and policy.json (public keys only)
  STATE_DIR   ledger.json, processed.json, events.jsonl, incoming/, reports/
  MODEL       deployed detector weights
  DETECTOR_CONFIG  per-format thresholds of a v5 model (pinned with the config, defense S9)
Start-up order (defense S4): pinned hashes of the weights and config FIRST, then the model is
loaded (weights_only: a planted file cannot run code), then the canary self-test.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.environ.get("APP_DIR", "/opt/eo-receiver"))

from src.pipeline.analyze import analyze              # noqa: E402
from src.pipeline.detector import load_detector       # noqa: E402
from src.security import security_assessment as sa    # noqa: E402
from src.security import near_duplicate as nd         # noqa: E402  (defense S3)
from src.security import model_integrity as mi        # noqa: E402  (defense S4)
from src.security import reconciliation as rc         # noqa: E402  (defense S2 extension)
from src.security import plausibility as pl           # noqa: E402  (defense S6)

DIST_URL = os.environ.get("DIST_URL", "http://eo-ground:8080/products/")
CONFIG_DIR = Path(os.environ.get("CONFIG_DIR", "/etc/eo-receiver"))
STATE_DIR = Path(os.environ.get("STATE_DIR", "/var/lib/eo-receiver"))
MODEL = os.environ.get("MODEL", "/opt/eo-receiver/model/gdd_convnext_dinov3_v5.pt")
DETECTOR_CONFIG = Path(os.environ.get("DETECTOR_CONFIG", str(CONFIG_DIR / "detector.json")))
POLL = float(os.environ.get("POLL", "5"))
MAX_PER_CYCLE = int(os.environ.get("MAX_PER_CYCLE", "5"))   # produits traites au plus par tour
MAX_DOWNLOAD = 110 * 1024 * 1024        # above the policy's 100 MB limit: layer 1 decides
PIN_PATH = Path(os.environ.get("MODEL_PIN", str(CONFIG_DIR / "model.sha256")))   # defense S4
CANARY_DIR = Path(os.environ.get("CANARY_DIR", str(CONFIG_DIR / "canary")))      # defense S4
CANARY_EVERY = int(os.environ.get("CANARY_EVERY", "60"))   # re-test the detector every N cycles
PHASH_INDEX = STATE_DIR / "phash_index.jsonl"              # defense S3 (accepted-image fingerprints)
SIGNING_LOG_URL = DIST_URL + "signing_log.jsonl"          # defense S2-ext (station's signature log)
RECON_PENDING = STATE_DIR / "pending_recon.json"          # products awaiting reconciliation
RECON_GRACE = int(os.environ.get("RECON_GRACE", "3"))     # cycles to wait for the log line to appear
AOI = pl.load_aoi(CONFIG_DIR / "aoi.json")                # defense S6 (geographic plausibility)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch(url: str) -> bytes | None:
    """None if the file does not exist (a missing manifest or signature is for layer 1 to judge)."""
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return r.read(MAX_DOWNLOAD)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def list_products() -> list[str]:
    listing = json.loads(fetch(DIST_URL) or b"[]")
    return sorted(e["name"][:-4] for e in listing if e.get("type") == "file" and e["name"].endswith(".png"))


def download(image_id: str) -> tuple[Path, Path, Path]:
    folder = STATE_DIR / "incoming" / image_id
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in (f"{image_id}.png", f"{image_id}.manifest.json", f"{image_id}.manifest.sig"):
        p = folder / name
        data = fetch(DIST_URL + name)
        if data is not None:
            p.write_bytes(data)
        paths.append(p)
    return tuple(paths)


def process(image_id: str, detector) -> dict:
    image, manifest, sig = download(image_id)
    ledger_path = STATE_DIR / "ledger.json"
    now = utc_now()
    report = analyze(image, manifest, sig, config_dir=CONFIG_DIR, ledger=sa.load_ledger(ledger_path),
                     now=now, detector=detector, out_dir=str(STATE_DIR / "reports"))
    v = report.validation
    if v.status.value == "PASSED":
        sa.record_accepted(ledger_path, {"security_status": "PASSED", "image_id": v.image_id,
                                         "evidence": {"image_sha256": v.sha256}}, now)
    c = report.classification
    # Claimed acquisition data, for display only (from the manifest as received: it may be forged).
    claimed = {}
    try:
        m = json.loads(manifest.read_text(encoding="utf-8"))
        md = m.get("metadata") or {}
        claimed = {"sensor_id": md.get("sensor_id"), "lat": md.get("latitude"), "lon": md.get("longitude"),
                   "observed": md.get("timestamp"), "signed_at": m.get("signed_at")}
    except (OSError, ValueError, AttributeError):
        pass
    verdict, reason_codes = report.verdict, list(v.reason_codes) + list(report.warnings)   # + PIXEL_REVIEW
    near_dup = None
    geo = None
    # Defense S6 : plausibilite geographique. Un faux (cle volee) peut revendiquer un lieu
    # ou le satellite n'est jamais passe. Hors zone d'interet -> REVIEW GEO_IMPLAUSIBLE.
    if v.status.value == "PASSED":
        try:
            ok_geo, detail = pl.check(claimed.get("lat"), claimed.get("lon"), AOI)
            if not ok_geo:
                reason_codes = reason_codes + ["GEO_IMPLAUSIBLE"]
                geo = detail
                if verdict == "NOT_DETECTED":
                    verdict = "REVIEW"
        except Exception as exc:
            print(f"geo check skipped for {image_id}: {type(exc).__name__}: {exc}", flush=True)
    # Defense S3 : quasi-doublon. Une image qui passe la couche 1 et n'a PAS l'air retouchee
    # (NOT_DETECTED) peut etre une image deja acceptee, renvoyee comme neuve avec un hash change.
    # On compare son empreinte perceptuelle a celles des images deja acceptees.
    if v.status.value == "PASSED" and verdict == "NOT_DETECTED":
        try:
            ph = nd.dhash(image)
            dist, match = nd.nearest(ph, nd.load_index(PHASH_INDEX))
            if match is not None and dist <= nd.NEAR_DUP_BITS:
                verdict = "REVIEW"
                reason_codes = reason_codes + ["NEAR_DUPLICATE"]
                near_dup = {"matches": match["image_id"], "distance_bits": dist}
            else:
                nd.append_index(PHASH_INDEX, image_id, ph, now)   # nouvelle image propre acceptee
        except Exception as exc:          # une empreinte ratee ne doit jamais bloquer le service
            print(f"near-dup check skipped for {image_id}: {type(exc).__name__}: {exc}", flush=True)
    event = {
        "time": now, "image_id": image_id, "verdict": verdict, "layer1": v.status.value,
        "reason_codes": reason_codes, "key_id": v.evidence.get("key_id"), "sha256": v.sha256, **claimed,
        "score": round(c.score, 4) if c else None, "threshold": round(c.threshold, 4) if c else None,
        "review_threshold": round(c.review_threshold, 4) if c and c.review_threshold is not None else None,
        "profile": c.profile if c else None, "kind": c.kind if c else None,
        "near_duplicate": near_dup, "geo": geo,
        "timings_ms": {k: round(x, 1) for k, x in report.timings_ms.items() if isinstance(x, (int, float))},
        "report_html": report.artifacts.get("report_html"), "explanation": report.explanation,
    }
    with (STATE_DIR / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")
    return event


def emit_alert(reason_code: str, detail: dict) -> None:
    """Ecrit un evenement d'alerte (visible sur le tableau SOC)."""
    event = {"time": utc_now(), "image_id": f"ALERT-{reason_code}", "verdict": "ALERT",
             "layer1": "-", "reason_codes": [reason_code], "detail": detail}
    with (STATE_DIR / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def files_ok() -> tuple[bool, dict]:
    """Defenses S4 + S9 : empreintes epinglees des poids et de la config, AVANT tout chargement."""
    det = {}
    pin_ok, actual, pinned = mi.verify_pin(MODEL, PIN_PATH)
    det["model_sha256"] = actual
    if pinned is None:
        det["pin"] = "not configured (skipped)"      # deploiement sans epinglage : on avertit
    elif not pin_ok:
        det["pin"] = f"MISMATCH (pinned {pinned[:12]}..., actual {actual[:12]}...)"
        return False, det
    else:
        det["pin"] = "ok"
    cfg_ok, cfg_det = mi.verify_config(CONFIG_DIR, CONFIG_DIR / "config.sha256")   # defense S9
    det.update(cfg_det)
    if not cfg_ok:
        return False, det
    return True, det


def integrity_ok(detector) -> tuple[bool, dict]:
    """Defense S4 : empreintes epinglees + test canari sur le modele charge. (ok, details)."""
    ok, det = files_ok()
    if not ok:
        return False, det
    if CANARY_DIR.exists():
        can_ok, can = mi.canary_check(detector, CANARY_DIR)
        det["canary"] = can
        if not can_ok:
            return False, det
    else:
        det["canary"] = "not configured (skipped)"
    return True, det


def halt_untrusted(reason_code: str, detail: dict) -> None:
    """Fail CLOSED : on cesse de rendre des verdicts et on alerte en boucle (jamais 'au vert')."""
    print(f"ALERT {reason_code}: {detail}", flush=True)
    emit_alert(reason_code, detail)
    while True:                                      # le detecteur n'est pas digne de confiance :
        print(f"HALTED ({reason_code}): detector untrusted, issuing no verdicts", flush=True)
        time.sleep(max(POLL, 10))                    # aucun produit n'est traite


def load_pending() -> dict:
    if RECON_PENDING.exists():
        try:
            return json.loads(RECON_PENDING.read_text(encoding="utf-8"))
        except ValueError:
            return {}
    return {}


def reconcile(pending: dict) -> None:
    """Defense S2-ext : rapproche les produits acceptes du journal de signatures.
    Un produit signe avec une cle de confiance mais ABSENT du journal, apres le delai de
    grace, declenche KEY_COMPROMISE (le faux a ete signe hors du poste, avec une cle volee)."""
    if not pending:
        return
    try:
        log_pairs = rc.parse_signing_log(fetch(SIGNING_LOG_URL))
    except Exception as e:          # journal injoignable : on reessaie au tour suivant
        print(f"reconcile: signing log unreachable ({e})", flush=True)
        return
    for image_id in list(pending):
        rec = pending[image_id]
        if rc.is_logged(rec["key_id"], rec["sha256"], log_pairs):
            del pending[image_id]                       # present au journal : legitime
        else:
            rec["cycles"] = rec.get("cycles", 0) + 1
            if rec["cycles"] >= RECON_GRACE:
                emit_alert("KEY_COMPROMISE", {"image_id": image_id, "key_id": rec["key_id"],
                           "sha256": rec["sha256"],
                           "detail": "accepted with a trusted key but absent from the signing log"})
                print(f"ALERT KEY_COMPROMISE {image_id} key={rec['key_id']} (not in signing log)", flush=True)
                del pending[image_id]
    RECON_PENDING.write_text(json.dumps(pending), encoding="utf-8")


def main() -> None:
    for d in (STATE_DIR / "incoming", STATE_DIR / "reports"):
        d.mkdir(parents=True, exist_ok=True)
    ledger_path = STATE_DIR / "ledger.json"
    if not ledger_path.exists():
        ledger_path.write_text('{"entries": []}\n', encoding="utf-8")
    processed_path = STATE_DIR / "processed.json"
    fresh = not processed_path.exists()
    processed = set(json.loads(processed_path.read_text())) if not fresh else set()
    if fresh:
        # Premier demarrage : on marque les produits DEJA publies comme vus, pour ne jamais
        # traiter d'un coup tout un historique (ce qui saturait l'unique vCPU et plantait la VM).
        try:
            processed = set(list_products())
            processed_path.write_text(json.dumps(sorted(processed)), encoding="utf-8")
            print(f"receiver: fresh start, {len(processed)} existing products marked as seen", flush=True)
        except (urllib.error.URLError, OSError, ValueError):
            processed = set()
    try:                                              # ids des cles de confiance (defense S2-ext)
        store = json.loads((CONFIG_DIR / "trusted_keys.json").read_text(encoding="utf-8"))
        trusted_ids = {k["key_id"] for k in store.get("keys", [])}
    except (OSError, ValueError):
        trusted_ids = set()
    pending = load_pending()
    ok, det = files_ok()                              # defense S4/S9 : empreintes AVANT chargement
    if not ok:                                        # ne revient jamais (fail closed)
        config_bad = (str(det.get("config_pin", "")).startswith("MISMATCH")
                      and not str(det.get("pin", "")).startswith("MISMATCH"))   # only the config changed
        halt_untrusted("CONFIG_TAMPERED" if config_bad else "DETECTOR_INTEGRITY", det)   # S9 vs S4
    try:
        detector = load_detector(MODEL, DETECTOR_CONFIG)
    except Exception as exc:                          # poids illisibles / seuils d'un autre modele
        halt_untrusted("DETECTOR_INTEGRITY", {"load": f"{type(exc).__name__}: {exc}"})
    ok, det = integrity_ok(detector)                  # defense S4 : canari au demarrage
    print(f"receiver: integrity {'OK' if ok else 'FAILED'} {det}", flush=True)
    if not ok:
        halt_untrusted("DETECTOR_INTEGRITY", det)
    profiles = getattr(detector, "profiles", None)
    thr = (" | ".join(f"{n}: review {p['review']:.3f} alarm {p['suspect']:.3f}" for n, p in profiles.items())
           if profiles else f"threshold {detector.threshold:.3f}")
    print(f"receiver: model {Path(MODEL).name} ({detector.name}); {thr}; polling {DIST_URL} every {POLL:.0f} s",
          flush=True)
    cycle = 0
    while True:
        cycle += 1
        if CANARY_EVERY and cycle % CANARY_EVERY == 0:   # defense S4 : re-test periodique
            ok, det = integrity_ok(detector)
            if not ok:
                halt_untrusted("DETECTOR_INTEGRITY", det)
        try:
            new = [i for i in list_products() if i not in processed]
        except (urllib.error.URLError, OSError, ValueError) as e:
            print(f"receiver: distribution server unreachable ({e}); retrying", flush=True)
            time.sleep(POLL)
            continue
        # On traite au plus MAX_PER_CYCLE produits par tour : un eventuel retard s'ecoule
        # doucement sans saturer l'unique vCPU (ce qui plantait la VM).
        for image_id in new[:MAX_PER_CYCLE]:
            try:
                e = process(image_id, detector)
                codes = ",".join(e["reason_codes"]) or "-"
                score = (f"{e['score']:.3f} (review {e['review_threshold']:.3f} alarm {e['threshold']:.3f} "
                         f"{e['profile']})" if e["score"] is not None else "not run")
                print(f"{e['verdict']:<13} {image_id}  layer1={e['layer1']:<6} codes={codes}  "
                      f"score={score}  {e['timings_ms'].get('total_ms', 0):.0f} ms", flush=True)
                if e["layer1"] == "PASSED" and e.get("key_id") in trusted_ids:   # a reconcilier
                    pending[image_id] = {"key_id": e["key_id"], "sha256": e["sha256"], "cycles": 0}
            except Exception as exc:          # one bad product must never stop the service
                print(f"ERROR         {image_id}  {type(exc).__name__}: {exc}", flush=True)
            processed.add(image_id)
            processed_path.write_text(json.dumps(sorted(processed)), encoding="utf-8")
        reconcile(pending)                    # defense S2-ext : chaque tour
        time.sleep(POLL)


if __name__ == "__main__":
    main()
