"""SOC dashboard (eo-receiver): a live view of every verdict the receiver service produces.

Read-only. It serves the page in static/ and a small JSON API over the receiver's state
folder (events.jsonl, reports/, incoming/). It never changes a verdict, the ledger or
the trust store.

    /                         the dashboard page
    /api/events?limit=N       the N most recent events, newest last
    /api/stream               Server-Sent Events: one message per new verdict
    /api/stats                totals, verdict counts, timing
    /api/trust                trusted keys (public part only)
    /api/products/{id}/image   received image          /overlay  flagged regions (if any)
                              both as a small cached JPEG preview; ?full=1 returns the original file
    /api/products/{id}/report  Phase 1 HTML report     /json     Phase 1 JSON report
    /api/attack-map           reason code -> kill-chain phase, ATT&CK / ATLAS technique

Run (systemd unit eo-dashboard): uvicorn dashboard:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import statistics
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

STATE = Path(os.environ.get("STATE_DIR", "/var/lib/eo-receiver"))
CONFIG = Path(os.environ.get("CONFIG_DIR", "/etc/eo-receiver"))
STATIC = Path(__file__).with_name("static")
DIST_URL = os.environ.get("DIST_URL", "http://eo-ground:8080/products/")
MODEL = os.environ.get("MODEL", "/opt/eo-receiver/model/gdd_convnext_dinov3_v5.pt")
EVENTS = STATE / "events.jsonl"
ID_RE = re.compile(r"[A-Za-z0-9._-]{1,128}")   # product IDs only: no paths, no traversal

# Reason code -> (kill-chain phase, technique, plain explanation).
# Technique IDs from MITRE ATT&CK / ATLAS; check them on attack.mitre.org before slides.
ATTACK_MAP: dict[str, tuple[str, str, str]] = {
    "HASH_MISMATCH": ("Delivery", "T1565.002 Transmitted Data Manipulation",
                      "The image changed after it was signed."),
    "SIG_INVALID": ("Delivery", "T1565.002 Transmitted Data Manipulation",
                    "The manifest or its signature was altered."),
    "SIG_MISSING": ("Delivery", "T1553 Subvert Trust Controls", "The product arrived without a signature."),
    "KEY_UNKNOWN": ("Delivery", "T1553 Subvert Trust Controls", "Signed with a key the receiver does not trust."),
    "KEY_REVOKED": ("Delivery", "T1553 Subvert Trust Controls", "Signed with a revoked (compromised) key."),
    "KEY_NOT_VALID": ("Delivery", "T1553 Subvert Trust Controls", "Signed outside the key's validity period."),
    "MANIFEST_INVALID": ("Delivery", "T1565.002 Transmitted Data Manipulation", "The manifest is malformed."),
    "FORMAT_MAGIC": ("Delivery", "T1036.008 Masquerade File Type",
                     "The file content does not match its extension."),
    "FORMAT_EXTENSION": ("Delivery", "T1036.008 Masquerade File Type", "File type not allowed by the policy."),
    "FORMAT_SIZE": ("Exploitation", "T1499 Endpoint Denial of Service", "File size outside the allowed limits."),
    "FORMAT_DIMENSIONS": ("Exploitation", "T1499 Endpoint Denial of Service",
                          "Image dimensions too large (decompression bomb guard)."),
    "FORMAT_DECODE": ("Exploitation", "T1499 Endpoint Denial of Service", "The image could not be decoded safely."),
    "FORMAT_MISSING": ("Delivery", "-", "The image file is missing."),
    "META_MISSING_FIELD": ("Delivery", "T1565 Data Manipulation (metadata)", "A required metadata field is missing."),
    "META_LATITUDE": ("Delivery", "T1565 Data Manipulation (metadata)", "Implausible latitude."),
    "META_LONGITUDE": ("Delivery", "T1565 Data Manipulation (metadata)", "Implausible longitude."),
    "META_SENSOR": ("Delivery", "T1565 Data Manipulation (metadata)", "Sensor not allowed for this key."),
    "META_TIME_INVALID": ("Delivery", "T1565 Data Manipulation (metadata)", "Unreadable acquisition time."),
    "META_TIME_FUTURE": ("Delivery", "T1565 Data Manipulation (metadata)", "Acquisition time is in the future."),
    "META_TIME_STALE": ("Delivery", "T1565 Data Manipulation (metadata)", "Acquisition time is too old."),
    "META_FILENAME": ("Delivery", "T1565 Data Manipulation (metadata)", "File name does not match the manifest."),
    "REPLAY_ID": ("Delivery", "Replay (no direct ATT&CK ID)", "This product ID was already accepted."),
    "REPLAY_CONTENT": ("Delivery", "Replay (no direct ATT&CK ID)", "This exact image was already accepted."),
    "NEAR_DUPLICATE": ("Delivery", "Replay (no direct ATT&CK ID)",
                       "Same picture as an earlier product (perceptual fingerprint): an old image re-sent as new."),
    "GEO_IMPLAUSIBLE": ("Delivery", "T1565 Data Manipulation (metadata)",
                        "Claimed location is outside the area the station images."),
    "KEY_COMPROMISE": ("Actions on objectives", "T1552.004 Private Keys (stolen signing key)",
                       "Accepted with a trusted key, but absent from the station's signing log: the key is used elsewhere."),
    "DETECTOR_INTEGRITY": ("Persistence", "AML.T0018 Manipulate AI Model",
                           "Detector weights changed or canary self-test failed: receiver halted, no verdicts issued."),
    "CONFIG_TAMPERED": ("Defense evasion", "T1562.001 Impair Defenses",
                        "Policy or trust store differs from its pinned hash: receiver halted, no verdicts issued."),
    # Verdict without a reason code: valid signature, but pixel evidence of an edit before signing.
    "PIXEL_REVIEW": ("Actions on objectives", "T1565.001 Stored Data Manipulation (possible)",
                     "Valid signature; weak pixel evidence (review band, not an alarm): an analyst should look."),
    "SUSPECTED": ("Actions on objectives", "T1565.001 Stored Data Manipulation (edited before signing)",
                  "Valid signature, but the pixels show signs of an edit made before signing."),
}

app = FastAPI(title="EO Trust SOC", docs_url=None, redoc_url=None)

# Defense (S7): per-client request-rate limit (token bucket). A normal browser polls slowly and
# stays well under the cap; a single-source flood is throttled with 429. App-layer only -- a real
# volumetric DDoS is handled at the network layer (CDN / firewall), outside this prototype.
RL_RATE = float(os.environ.get("RL_RATE", "5"))      # tokens/s per IP (matched to 1-vCPU capacity)
RL_BURST = float(os.environ.get("RL_BURST", "10"))   # bucket capacity (short burst allowance)
_buckets: dict[str, tuple[float, float]] = {}        # ip -> (tokens, last_seen_monotonic)
_rl_lock = threading.Lock()


@app.middleware("http")
async def rate_limit(request: Request, call_next):
    ip = request.client.host if request.client else "?"
    now = time.monotonic()
    with _rl_lock:
        tokens, last = _buckets.get(ip, (RL_BURST, now))
        tokens = min(RL_BURST, tokens + (now - last) * RL_RATE)
        if tokens < 1.0:
            _buckets[ip] = (tokens, now)
            return JSONResponse({"error": "rate limited"}, status_code=429)
        _buckets[ip] = (tokens - 1.0, now)
    return await call_next(request)


app.mount("/static", StaticFiles(directory=STATIC), name="static")


# events.jsonl only grows: parse it once, then read only the bytes appended since the last call.
# (Re-parsing the whole multi-MB log on every poll saturated the 1-vCPU receiver VM.)
_ev_lock = threading.Lock()
_ev_cache: dict = {"ino": None, "pos": 0, "events": []}


def read_events() -> list[dict]:
    if not EVENTS.exists():
        return []
    with _ev_lock:
        st = EVENTS.stat()
        if st.st_ino != _ev_cache["ino"] or st.st_size < _ev_cache["pos"]:   # rotated / truncated
            _ev_cache.update(ino=st.st_ino, pos=0, events=[])
        if st.st_size > _ev_cache["pos"]:
            with EVENTS.open("rb") as f:
                f.seek(_ev_cache["pos"])
                chunk = f.read()
            end = chunk.rfind(b"\n") + 1          # keep a half-written last line for next time
            for line in chunk[:end].splitlines():
                try:
                    _ev_cache["events"].append(json.loads(line))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
            _ev_cache["pos"] += end
        return list(_ev_cache["events"])


def product_file(image_id: str, path: Path) -> FileResponse:
    if not ID_RE.fullmatch(image_id) or not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/events")
def events(limit: int = 200) -> list[dict]:
    return read_events()[-max(1, min(limit, 2000)):]


@app.get("/api/stats")
def stats() -> dict:
    ev = read_events()
    counts: dict[str, int] = {}
    for e in ev:
        counts[e["verdict"]] = counts.get(e["verdict"], 0) + 1
    totals = [e["timings_ms"]["total_ms"] for e in ev if "total_ms" in e.get("timings_ms", {})][-200:]
    return {
        "total": len(ev),
        "by_verdict": counts,
        "alerts": sum(v for k, v in counts.items() if k != "NOT_DETECTED"),
        "mean_ms": round(statistics.fmean(totals), 1) if totals else None,
        "p95_ms": round(sorted(totals)[int(0.95 * (len(totals) - 1))], 1) if totals else None,
    }


@app.get("/api/trust")
def trust() -> list[dict]:
    store = json.loads((CONFIG / "trusted_keys.json").read_text(encoding="utf-8"))
    return [{k: v for k, v in key.items() if "private" not in k.lower()} for key in store.get("keys", [])]


@app.get("/api/health")
def health() -> dict:
    """Status of each stage of the chain, as seen from the receiver."""
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(DIST_URL, timeout=2) as r:
            dist_ok = r.status == 200
    except (urllib.error.URLError, OSError):
        dist_ok = False
    dist_ms = round(1000 * (time.perf_counter() - t0), 1)
    ev = read_events()
    last_age = None
    if ev:
        last = datetime.strptime(ev[-1]["time"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        last_age = round((datetime.now(timezone.utc) - last).total_seconds())
    try:
        keys = json.loads((CONFIG / "trusted_keys.json").read_text(encoding="utf-8")).get("keys", [])
    except (OSError, ValueError):
        keys = []
    return {
        "distribution": {"url": DIST_URL, "ok": dist_ok, "ms": dist_ms},
        "receiver": {"last_event_age_s": last_age, "events": len(ev)},
        "trust_store": {"active": sum(k.get("status") == "active" for k in keys),
                        "revoked": sum(k.get("status") == "revoked" for k in keys)},
        "model": {"file": Path(MODEL).name, "present": Path(MODEL).is_file()},
        "ledger": {"entries": _ledger_size()},
    }


def _ledger_size() -> int:
    try:
        return len(json.loads((STATE / "ledger.json").read_text(encoding="utf-8")).get("entries", []))
    except (OSError, ValueError):
        return 0


@app.get("/api/attack-map")
def attack_map() -> dict:
    return {code: {"phase": p, "technique": t, "meaning": m} for code, (p, t, m) in ATTACK_MAP.items()}


# The console shows images in boxes about 300 px wide, but products are up to 1024 px PNGs (1-3 MB). Sending the
# originals made the inspector slow on the 1-vCPU VM, so the console gets a JPEG preview, built once and kept in
# memory (the dashboard has no writable disk). Products never change after receipt, so the browser may cache them.
PREVIEW_SIDE = 512
PREVIEW_CACHE = 128
_prev: dict[str, tuple[bytes, str]] = {}      # path -> (JPEG preview, original "WxH")
_prev_lock = threading.Lock()


def preview(image_id: str, path: Path, full: bool) -> Response:
    if not ID_RE.fullmatch(image_id) or not path.is_file():
        raise HTTPException(404)
    cache = {"Cache-Control": "private, max-age=86400, immutable"}
    if full:
        return FileResponse(path, headers=cache)
    key = str(path)
    with _prev_lock:
        hit = _prev.get(key)
    if hit is None:
        import io
        from PIL import Image
        with Image.open(path) as im:
            size = f"{im.width}x{im.height}"
            im = im.convert("RGB")
            im.thumbnail((PREVIEW_SIDE, PREVIEW_SIDE), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=85)
        hit = (buf.getvalue(), size)
        with _prev_lock:
            if len(_prev) >= PREVIEW_CACHE:
                _prev.pop(next(iter(_prev)))
            _prev[key] = hit
    return Response(hit[0], media_type="image/jpeg", headers={**cache, "X-Original-Size": hit[1]})


@app.get("/api/products/{image_id}/image")
def image(image_id: str, full: bool = False) -> Response:
    return preview(image_id, STATE / "incoming" / image_id / f"{image_id}.png", full)


@app.get("/api/products/{image_id}/overlay")
def overlay(image_id: str, full: bool = False) -> Response:
    return preview(image_id, STATE / "reports" / f"{image_id}_overlay.png", full)


@app.get("/api/products/{image_id}/report")
def report_html(image_id: str) -> FileResponse:
    return product_file(image_id, STATE / "reports" / f"{image_id}_report.html")


@app.get("/api/products/{image_id}/json")
def report_json(image_id: str) -> FileResponse:
    return product_file(image_id, STATE / "reports" / f"{image_id}_report.json")


@app.get("/api/stream")
async def stream() -> StreamingResponse:
    """Push each new line of events.jsonl as it is written (Server-Sent Events)."""
    async def gen():
        pos = EVENTS.stat().st_size if EVENTS.exists() else 0
        buf, idle = "", 0
        yield "retry: 3000\n\n"
        while True:
            await asyncio.sleep(0.5)
            idle += 1
            if not EVENTS.exists():
                continue
            size = EVENTS.stat().st_size
            if size < pos:                       # file was reset
                pos, buf = 0, ""
            if size > pos:
                with EVENTS.open(encoding="utf-8") as f:
                    f.seek(pos)
                    buf += f.read()
                    pos = f.tell()
                *lines, buf = buf.split("\n")
                for line in lines:
                    if line.strip():
                        yield f"data: {line}\n\n"
                idle = 0
            elif idle >= 30:                     # comment line every 15 s keeps proxies from closing it
                yield ": keep-alive\n\n"
                idle = 0
    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
