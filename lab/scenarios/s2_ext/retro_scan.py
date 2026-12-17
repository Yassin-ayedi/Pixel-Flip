"""Reponse (S2 extension) : balayage retroactif (tourne SUR eo-receiver).

Revoquer la cle arrete les NOUVEAUX faux, mais des faux ont pu etre acceptes AVANT l'alerte.
Le balayage retroactif relit le journal d'evenements, retrouve tout produit PASSED signe par la
cle compromise depuis l'instant estime de compromission, et le re-signale pour revue
(RETRO_FLAGGED). Les verdicts passes 'NOT_DETECTED' qui etaient en fait des faux sont ainsi
rouverts.

    sudo python3 retro_scan.py eo-ground-s2-2026a 2026-12-05T22:00:00Z
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

STATE = Path("/var/lib/eo-receiver")
EVENTS = STATE / "events.jsonl"


def _t(s):
    try:
        return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except (ValueError, TypeError):
        return None


def main():
    key_id, since = sys.argv[1], sys.argv[2]
    ra = _t(since)
    if ra is None:
        raise SystemExit("since must be YYYY-MM-DDTHH:MM:SSZ")
    flagged = []
    for line in EVENTS.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("layer1") != "PASSED" or e.get("key_id") != key_id:
            continue
        t = _t(e.get("signed_at") or e.get("time"))
        if t is not None and t >= ra and not e.get("image_id", "").startswith("RETRO-"):
            flagged.append(e["image_id"])
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with EVENTS.open("a", encoding="utf-8") as f:
        for iid in flagged:
            f.write(json.dumps({"time": now, "image_id": f"RETRO-{iid}", "verdict": "REVIEW",
                                "layer1": "-", "reason_codes": ["RETRO_FLAGGED"],
                                "detail": f"signed by revoked key {key_id}; re-review"}) + "\n")
    print(f"retro-scan: {len(flagged)} product(s) signed by {key_id} since {since} re-flagged for review")
    for iid in flagged:
        print(f"   RETRO_FLAGGED {iid}")


if __name__ == "__main__":
    main()
