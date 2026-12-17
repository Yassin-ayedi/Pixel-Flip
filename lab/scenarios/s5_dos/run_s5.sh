#!/usr/bin/env bash
# S5 orchestration (run from the host, lab up). Denial-of-service / malicious inputs: try to crash
# or hang the receiver with trap files; confirm layer 1 rejects them before decoding and the
# service keeps running.
#
#   bash run_s5.sh setup
#   bash run_s5.sh mode bomb        # 50000x50000 decompression bomb -> FORMAT_DIMENSIONS
#   bash run_s5.sh mode huge        # 105 MB file                    -> FORMAT_SIZE
#   bash run_s5.sh mode malformed   # PNG magic then garbage         -> FORMAT_DECODE
#   bash run_s5.sh mode wrongmagic  # JPEG bytes in a .png           -> FORMAT_MAGIC
#   bash run_s5.sh all              # all four, then a health check
#   bash run_s5.sh health           # service alive + still assessing legit traffic?
#   bash run_s5.sh cleanup
set -uo pipefail
LAB="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
V="/c/Program Files/Vagrant/bin/vagrant"
IMG="nginx:1.27-alpine"
STATE="$LAB/scenarios/s5_dos/.last_id"
cd "$LAB" || exit 1
att () { timeout 180 "$V" ssh eo-attacker --no-tty -c "$1" </dev/null 2>/dev/null | tr -d '\r'; }
gnd () { timeout 180 "$V" ssh eo-ground  --no-tty -c "$1" </dev/null 2>/dev/null | tr -d '\r'; }
rcv () { timeout 120 "$V" ssh eo-receiver --no-tty -c "$1" </dev/null 2>/dev/null | tr -d '\r'; }

do_setup () {
  echo "copying floodgen.py to attacker"
  B=$(base64 -w0 scenarios/s5_dos/floodgen.py)
  att "echo $B | base64 -d > /tmp/floodgen.py && python3 -c 'import cryptography;print(\"deps ok\")'"
}

do_mode () {
  M="${1:?mode required}"
  declare -A WANT=( [bomb]=FORMAT_DIMENSIONS [huge]=FORMAT_SIZE [malformed]=FORMAT_DECODE [wrongmagic]=FORMAT_MAGIC )
  echo "=== S5 mode $M (expect REJECTED ${WANT[$M]}, service survives)"
  K=""; att "test -f /tmp/stolen_key.pem && echo yes || echo no" | grep -q yes && K="--key /tmp/stolen_key.pem"
  ID=$(att "python3 /tmp/floodgen.py --mode $M $K --out /tmp/dos | tail -1")
  [ -z "$ID" ] && { echo "payload gen failed"; return 1; }
  echo "$ID" | tee -a "$STATE"
  att "cd /tmp/dos && setsid nohup python3 -m http.server 8098 >/tmp/s8.log 2>&1 </dev/null & disown; sleep 1" >/dev/null
  gnd "sudo docker run --rm -v eo-ground_dist:/d $IMG sh -c 'cd /d/products && for e in png manifest.json manifest.sig; do wget -q -T 15 -O $ID.\$e.part http://192.168.56.66:8098/$ID.\$e 2>/dev/null && mv $ID.\$e.part $ID.\$e; done; ls $ID.* 2>/dev/null | wc -l'"
  att "pkill -f '8098' 2>/dev/null" >/dev/null
  echo "waiting ~40s for the verdict ..."; sleep 40
  rcv "sudo journalctl -u eo-receiver -o cat --no-pager -n 400 | grep -F '$ID' | tail -2"
}

do_health () {
  echo "=== receiver health after the flood"
  rcv "systemctl is-active eo-receiver; echo mem:; free -m | awk 'NR==2{print \$3\"/\"\$2\" MB used\"}'; echo latest:; sudo journalctl -u eo-receiver -o cat --no-pager -n 4 | grep -E 'NOT_DETECTED|SUSPECTED|REJECTED' | tail -3"
}

case "${1:-}" in
  setup) do_setup;;
  mode)  do_mode "${2:-}";;
  all)   for m in bomb huge malformed wrongmagic; do do_mode "$m"; echo; done; do_health;;
  health) do_health;;
  cleanup)
    for ID in $(cat "$STATE" 2>/dev/null); do
      gnd "sudo docker run --rm -v eo-ground_dist:/d $IMG sh -c 'rm -f /d/products/$ID.*'"
    done
    att "rm -rf /tmp/dos /tmp/floodgen.py 2>/dev/null; echo cleaned"
    rm -f "$STATE";;
  *) echo "usage: bash run_s5.sh {setup | mode <bomb|huge|malformed|wrongmagic> | all | health | cleanup}";;
esac
