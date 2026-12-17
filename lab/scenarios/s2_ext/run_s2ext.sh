#!/usr/bin/env bash
# S2 extension (run from the host, lab up). The attack a signature cannot stop, taken further:
# the attacker LAUNDERS the forgery to evade layer 2, and the system still catches it with the
# signing log, then revokes the key and re-scans the past.
#
#   bash run_s2ext.sh launder          # laundered forgery -> KEY_COMPROMISE (not in signing log)
#   bash run_s2ext.sh revoke           # SOC revokes the stolen key
#   bash run_s2ext.sh attack-revoked   # new forgery -> REJECTED KEY_REVOKED (layer 1)
#   bash run_s2ext.sh retro <sinceUTC> # re-flag everything the key signed since the compromise
#   bash run_s2ext.sh restore          # key active again (lab back to normal)
#   bash run_s2ext.sh cleanup
set -uo pipefail
LAB="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
V="/c/Program Files/Vagrant/bin/vagrant"
IMG="nginx:1.27-alpine"
KEYID="eo-ground-s2-2026a"
TRUST=/etc/eo-receiver/trusted_keys.json
STATE="$LAB/scenarios/s2_ext/.last_id"
# An authorised trust-store change (revoke/restore) is re-pinned by the SOC, or defense S9 halts the receiver.
REPIN="sudo env PYTHONPATH=/opt/eo-receiver /opt/venv/bin/python -c 'from src.security.model_integrity import pin_config; pin_config(\"/etc/eo-receiver\",\"/etc/eo-receiver/config.sha256\")' && sudo chmod a+rX /etc/eo-receiver/config.sha256"
cd "$LAB" || exit 1
att () { timeout 120 "$V" ssh eo-attacker --no-tty -c "$1" </dev/null 2>/dev/null | tr -d '\r'; }
gnd () { timeout 120 "$V" ssh eo-ground  --no-tty -c "$1" </dev/null 2>/dev/null | tr -d '\r'; }
rcv () { timeout 120 "$V" ssh eo-receiver --no-tty -c "$1" </dev/null 2>/dev/null | tr -d '\r'; }

ensure_tools () {
  B=$(base64 -w0 scenarios/s2_stolen_key/forge.py); att "echo $B | base64 -d > /tmp/forge.py"
  att "test -f /tmp/stolen_key.pem && echo keyok || echo nokey" >/dev/null
}

forge_inject () {   # $1 = extra forge args (e.g. --launder); prints id
  local id
  id=$(att "python3 /tmp/forge.py --key /tmp/stolen_key.pem --upstream http://192.168.56.10:8080 --out /tmp/forged_ext $1 | tail -1")
  [ -z "$id" ] && { echo ""; return 1; }
  att "cd /tmp/forged_ext && setsid nohup python3 -m http.server 8097 >/tmp/s7.log 2>&1 </dev/null & disown; sleep 1" >/dev/null
  gnd "sudo docker run --rm -v eo-ground_dist:/d $IMG sh -c 'cd /d/products && for e in png manifest.json manifest.sig; do wget -q -T 8 -O $id.\$e.part http://192.168.56.66:8097/$id.\$e && mv $id.\$e.part $id.\$e; done'" >/dev/null
  att "pkill -f '8097' 2>/dev/null" >/dev/null
  echo "$id" | tee -a "$STATE" >/dev/null
  echo "$id"
}

case "${1:-}" in
  launder)
    ensure_tools
    echo "=== laundered forgery (evades layer 2 for some splices); caught by the signing log"
    ID=$(forge_inject "--launder"); [ -z "$ID" ] && { echo "forge failed (run S2 setup first)"; exit 1; }
    echo "forged+injected $ID; waiting ~45s for layer 2 verdict + reconciliation ..."; sleep 45
    rcv "sudo journalctl -u eo-receiver -o cat --no-pager -n 400 | grep -F '$ID'"
    echo "(expect: a layer-2 verdict, AND ALERT KEY_COMPROMISE -- not in the signing log)";;
  revoke)
    echo "=== SOC revokes the stolen key $KEYID"
    B=$(base64 -w0 scenarios/s2_ext/revoke_key.py)
    rcv "echo $B | base64 -d | sudo tee /opt/revoke_key.py >/dev/null && sudo python3 /opt/revoke_key.py $TRUST $KEYID revoke && $REPIN && sudo systemctl restart eo-receiver && echo restarted";;
  attack-revoked)
    ensure_tools
    echo "=== new forgery after revocation (expect REJECTED KEY_REVOKED)"
    ID=$(forge_inject ""); [ -z "$ID" ] && { echo "forge failed"; exit 1; }
    echo "forged+injected $ID; waiting ~40s ..."; sleep 40
    rcv "sudo journalctl -u eo-receiver -o cat --no-pager -n 400 | grep -F '$ID'";;
  retro)
    SINCE="${2:?usage: retro <YYYY-MM-DDTHH:MM:SSZ>}"
    echo "=== retro-scan: re-flag everything $KEYID signed since $SINCE"
    B=$(base64 -w0 scenarios/s2_ext/retro_scan.py)
    rcv "echo $B | base64 -d | sudo tee /opt/retro_scan.py >/dev/null && sudo python3 /opt/retro_scan.py $KEYID $SINCE";;
  restore)
    rcv "sudo python3 /opt/revoke_key.py $TRUST $KEYID restore && $REPIN && sudo systemctl restart eo-receiver && echo restored";;
  cleanup)
    for ID in $(cat "$STATE" 2>/dev/null); do
      gnd "sudo docker run --rm -v eo-ground_dist:/d $IMG sh -c 'rm -f /d/products/$ID.*'"
    done
    rcv "sudo python3 /opt/revoke_key.py $TRUST $KEYID restore 2>/dev/null; $REPIN; sudo rm -f /opt/revoke_key.py /opt/retro_scan.py; sudo systemctl restart eo-receiver; echo cleaned"
    att "rm -rf /tmp/forged_ext 2>/dev/null; echo att_cleaned"
    rm -f "$STATE";;
  *) echo "usage: bash run_s2ext.sh {launder | revoke | attack-revoked | retro <sinceUTC> | restore | cleanup}";;
esac
