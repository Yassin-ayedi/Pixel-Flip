#!/usr/bin/env bash
# S6 orchestration (run from the host, lab up). Geographic lie: a validly-signed product that
# claims a place the satellite never imaged. Crypto says fine; the plausibility check catches it.
#
#   bash run_s6.sh setup
#   bash run_s6.sh mode spoof       # coords outside the AOI (0,0) -> REVIEW GEO_IMPLAUSIBLE
#   bash run_s6.sh mode plausible   # coords inside the AOI        -> NOT_DETECTED (control)
#   bash run_s6.sh cleanup
set -uo pipefail
LAB="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
V="/c/Program Files/Vagrant/bin/vagrant"
IMG="nginx:1.27-alpine"
STATE="$LAB/scenarios/s6_geo/.last_id"
cd "$LAB" || exit 1
att () { timeout 120 "$V" ssh eo-attacker --no-tty -c "$1" </dev/null 2>/dev/null | tr -d '\r'; }
gnd () { timeout 120 "$V" ssh eo-ground  --no-tty -c "$1" </dev/null 2>/dev/null | tr -d '\r'; }
rcv () { timeout 120 "$V" ssh eo-receiver --no-tty -c "$1" </dev/null 2>/dev/null | tr -d '\r'; }

do_setup () {
  echo "copying geospoof.py to attacker (reuses the stolen key from S2)"
  B=$(base64 -w0 scenarios/s6_geo/geospoof.py)
  att "echo $B | base64 -d > /tmp/geospoof.py && test -f /tmp/stolen_key.pem && echo ready || echo 'need S2 stolen key'"
}

do_mode () {
  M="${1:?mode required}"
  declare -A WANT=( [spoof]="REVIEW GEO_IMPLAUSIBLE" [plausible]="NOT_DETECTED (control)" )
  echo "=== S6 mode $M (expect ${WANT[$M]})"
  ID=$(att "python3 /tmp/geospoof.py --key /tmp/stolen_key.pem --mode $M --upstream http://192.168.56.10:8080 --out /tmp/geospoof | tail -1")
  [ -z "$ID" ] && { echo "forge failed"; return 1; }
  echo "$ID" | tee -a "$STATE"
  att "cd /tmp/geospoof && setsid nohup python3 -m http.server 8099 >/tmp/s9.log 2>&1 </dev/null & disown; sleep 1" >/dev/null
  gnd "sudo docker run --rm -v eo-ground_dist:/d $IMG sh -c 'cd /d/products && for e in png manifest.json manifest.sig; do wget -q -T 10 -O $ID.\$e.part http://192.168.56.66:8099/$ID.\$e && mv $ID.\$e.part $ID.\$e; done'" >/dev/null
  att "pkill -f '8099' 2>/dev/null" >/dev/null
  echo "waiting ~40s for the verdict ..."; sleep 40
  rcv "sudo journalctl -u eo-receiver -o cat --no-pager -n 400 | grep -F '$ID' | tail -2"
}

case "${1:-}" in
  setup) do_setup;;
  mode)  do_mode "${2:-}";;
  cleanup)
    for ID in $(cat "$STATE" 2>/dev/null); do
      gnd "sudo docker run --rm -v eo-ground_dist:/d $IMG sh -c 'rm -f /d/products/$ID.*'"
    done
    att "rm -rf /tmp/geospoof /tmp/geospoof.py 2>/dev/null; echo cleaned"
    rm -f "$STATE";;
  *) echo "usage: bash run_s6.sh {setup | mode <spoof|plausible> | cleanup}";;
esac
