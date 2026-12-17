#!/usr/bin/env bash
# Install the per-minute clock resync (called by common.sh; can be re-run on a live VM:
#   sudo bash /opt/ttp/lab/provision/install_timesync.sh
set -euo pipefail
D=/opt/ttp/lab/provision/files
install -m 0755 "$D/eo-timesync.sh" /usr/local/sbin/eo-timesync.sh
install -m 0644 "$D/eo-timesync.service" /etc/systemd/system/eo-timesync.service
install -m 0644 "$D/eo-timesync.timer" /etc/systemd/system/eo-timesync.timer
systemctl daemon-reload
systemctl enable --now eo-timesync.timer >/dev/null
echo "eo-timesync.timer: $(systemctl is-active eo-timesync.timer)"
