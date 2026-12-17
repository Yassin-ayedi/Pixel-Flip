#!/usr/bin/env bash
# Start the receiver with a clean history (for a demo), from the host. Nothing is deleted: the
# event log, ledger, fingerprints, stored products and reports are MOVED into
#   /var/lib/eo-receiver/archive-<UTC time>/
# on the receiver VM. On its fresh start the receiver marks every product already on the
# distribution server as seen, so only new products are assessed; the console starts empty.
#
#   bash lab/scripts/reset_receiver_history.sh
# Undo: stop eo-receiver, move the files back from the archive folder, start it again.
set -euo pipefail
LAB=$(cd "$(dirname "$0")/.." && pwd)
V="/c/Program Files/Vagrant/bin/vagrant"
cd "$LAB"
"$V" ssh eo-receiver --no-tty -c '
set -e
S=/var/lib/eo-receiver
A=$S/archive-$(date -u +%Y%m%dT%H%M%SZ)
sudo systemctl stop eo-receiver
sudo -u eo-receiver mkdir -p "$A"
for f in events.jsonl ledger.json phash_index.jsonl pending_recon.json processed.json incoming reports; do
  [ -e "$S/$f" ] && sudo mv "$S/$f" "$A/"
done
sudo -u eo-receiver touch "$S/events.jsonl"
sudo systemctl start eo-receiver
sudo systemctl restart eo-dashboard
echo "history archived in $A; receiver restarting (ready in about 2 min)"
' </dev/null 2>/dev/null | tr -d '\r'
