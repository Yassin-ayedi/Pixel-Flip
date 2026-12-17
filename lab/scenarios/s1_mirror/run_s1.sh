#!/usr/bin/env bash
# S1 orchestration (run from the host, lab up). The attacker runs a compromised mirror; the
# receiver is pointed at it; new products flow tampered -> layer 1 rejects them.
#
#   bash run_s1.sh setup                 # copy mirror to attacker, install deps
#   bash run_s1.sh mode hash_mismatch    # run one mode, show the receiver's verdict
#   bash run_s1.sh mode sig_invalid
#   bash run_s1.sh mode key_unknown
#   bash run_s1.sh mode sig_missing
#   bash run_s1.sh revert                # point the receiver back at the real ground station
set -uo pipefail
LAB="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
V="/c/Program Files/Vagrant/bin/vagrant"
ATT=192.168.56.66
cd "$LAB" || exit 1
g () { timeout 90 "$V" ssh eo-attacker --no-tty -c "$1" </dev/null 2>/dev/null | tr -d '\r'; }
r () { timeout 90 "$V" ssh eo-receiver --no-tty -c "$1" </dev/null 2>/dev/null | tr -d '\r'; }

case "${1:-}" in
setup)
  echo "copying mirror.py to attacker + installing deps"
  B=$(base64 -w0 scenarios/s1_mirror/mirror.py)
  g "echo $B | base64 -d > /tmp/mirror.py && sudo apt-get install -y -q python3-cryptography >/dev/null 2>&1; python3 -c 'import PIL,numpy,cryptography;print(\"deps ok\")'"
  ;;
mode)
  M="${2:?mode required}"
  declare -A WANT=( [hash_mismatch]=HASH_MISMATCH [sig_invalid]=SIG_INVALID [key_unknown]=KEY_UNKNOWN [sig_missing]=SIG_MISSING )
  echo "=== S1 mode $M (expect ${WANT[$M]})"
  g "pkill -f '^python3 /tmp/[m]irror.py' 2>/dev/null; sleep 1; setsid nohup python3 /tmp/mirror.py --mode $M --upstream http://192.168.56.10:8080 --port 8080 </dev/null >/tmp/mirror.log 2>&1 & sleep 2; echo started; head -1 /tmp/mirror.log"
  echo "pointing receiver at the attacker mirror ($ATT)"
  r "sudo mkdir -p /etc/systemd/system/eo-receiver.service.d; printf '[Service]\nEnvironment=DIST_URL=http://$ATT:8080/products/\n' | sudo tee /etc/systemd/system/eo-receiver.service.d/dist.conf >/dev/null; sudo systemctl daemon-reload; sudo systemctl restart eo-receiver; echo repointed"
  echo "waiting ~80s for new tampered products to be assessed..."
  sleep 80
  echo "--- latest receiver verdicts:"
  r "sudo journalctl -u eo-receiver -o cat --no-pager -n 6"
  ;;
revert)
  echo "pointing receiver back at the real ground station + stopping mirror"
  r "sudo rm -f /etc/systemd/system/eo-receiver.service.d/dist.conf; sudo systemctl daemon-reload; sudo systemctl restart eo-receiver; echo reverted"
  g "pkill -f '^python3 /tmp/[m]irror.py' 2>/dev/null; echo mirror_stopped"
  ;;
*)
  echo "usage: bash run_s1.sh {setup | mode <hash_mismatch|sig_invalid|key_unknown|sig_missing> | revert}"
  ;;
esac
