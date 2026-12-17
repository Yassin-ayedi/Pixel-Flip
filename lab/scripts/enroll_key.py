"""Enroll the ground station's PUBLIC key in the receiver's trust store (out of band).

This is the trust-anchor ceremony of the lab: the public key travels from the signing
station to the receiver through the operator (this script, over Vagrant's management
SSH), never through the product network the attacker can reach. The private key
never leaves the signer container.

    python lab/scripts/enroll_key.py          # from the repository root, with the lab running
"""
from __future__ import annotations

import base64
import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
COMPOSE = "/opt/ttp/lab/services/ground/compose.yaml"
SENSORS = ["WV-VHR"]


def vagrant_ssh(machine: str, command: str) -> str:
    out = subprocess.run(["vagrant", "ssh", machine, "-c", command], cwd=LAB, capture_output=True,
                         text=True, check=True)
    return out.stdout.replace("\r", "")


def fmt(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


if __name__ == "__main__":
    raw = vagrant_ssh("eo-ground", f"sudo docker compose -f {COMPOSE} exec -T signer cat /keys/public_key.json")
    pub = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    now = datetime.now(timezone.utc).replace(microsecond=0)
    store = {"keys": [{
        "key_id": pub["key_id"],
        "public_key_hex": pub["public_key_hex"],
        "status": "active",
        "allowed_sensors": SENSORS,
        "valid_from": fmt(now - timedelta(days=1)),
        "valid_until": fmt(now + timedelta(days=365)),
    }]}
    b64 = base64.b64encode(json.dumps(store, indent=2).encode()).decode()
    vagrant_ssh("eo-receiver", f"sudo mkdir -p /etc/eo-receiver && echo {b64} | base64 -d | "
                               "sudo tee /etc/eo-receiver/trusted_keys.json >/dev/null")
    print(f"enrolled {pub['key_id']} (public key {pub['public_key_hex'][:16]}...) on eo-receiver")
