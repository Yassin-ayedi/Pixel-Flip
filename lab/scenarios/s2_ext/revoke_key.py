"""Reponse (S2 extension) : revocation de cle (tourne SUR eo-receiver, action SOC).

Quand la reconciliation leve KEY_COMPROMISE, le SOC revoque la cle : on passe son statut a
'revoked' dans le magasin de confiance et on note 'revoked_at'. La couche 1 refuse alors tout
produit signe avec cette cle (code KEY_REVOKED) -- y compris les vrais : le segment sol est
arrete jusqu'a l'enrolement d'une nouvelle cle (rotation). C'est le prix d'une cle compromise.

    sudo python3 revoke_key.py /etc/eo-receiver/trusted_keys.json eo-ground-s2-2026a revoke
    sudo python3 revoke_key.py /etc/eo-receiver/trusted_keys.json eo-ground-s2-2026a restore
"""
import json
import sys
from datetime import datetime, timezone


def main():
    path, key_id, action = sys.argv[1], sys.argv[2], sys.argv[3]
    d = json.load(open(path, encoding="utf-8"))
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    found = False
    for k in d.get("keys", []):
        if k.get("key_id") == key_id:
            found = True
            if action == "revoke":
                k["status"] = "revoked"; k["revoked_at"] = now
            else:
                k["status"] = "active"; k.pop("revoked_at", None)
    if not found:
        raise SystemExit(f"key_id {key_id} not in trust store")
    json.dump(d, open(path, "w", encoding="utf-8"), indent=2)
    print(f"{action} {key_id} at {now}")


if __name__ == "__main__":
    main()
