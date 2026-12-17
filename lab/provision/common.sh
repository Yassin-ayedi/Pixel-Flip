#!/usr/bin/env bash
# Base packages shared by eo-ground and eo-receiver (Ubuntu 24.04).
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

apt-get update -q
apt-get install -y -q ca-certificates curl jq tcpdump net-tools chrony
timedatectl set-timezone UTC
# Under CPU load (NEM mode) the 1-vCPU VMs lose clock ticks faster than chrony's default slew
# catches up: the receiver drifted 5 min behind the ground station and flagged every product
# META_TIME_FUTURE. Step the clock whenever it is more than 1 s off, not only at boot.
echo "makestep 1 -1" > /etc/chrony/conf.d/eo-lab-step.conf
systemctl restart chrony
# ... and force a fresh measurement + step every minute (chrony kept trusting stale samples).
bash /opt/ttp/lab/provision/install_timesync.sh

# Kernel boot options. The box ships leftovers from its image build
# ("autoinstall ds=nocloud-net;s=http://10.0.2.2:8648/ubuntu/"): the ";" cuts the line in
# GRUB, so anything after it was silently dropped. Replace the whole line with:
#   no_timer_check  skip the early IO-APIC timer check; on VirtualBox over the Windows
#                   hypervisor (NEM mode) it sometimes failed with
#                   "Kernel panic - not syncing: IO-APIC + timer doesn't work!".
WANT='GRUB_CMDLINE_LINUX_DEFAULT="no_timer_check"'
if ! grep -qx "$WANT" /etc/default/grub; then
  sed -i "s|^GRUB_CMDLINE_LINUX_DEFAULT=.*|$WANT|" /etc/default/grub
  update-grub
fi
grep '^GRUB_CMDLINE_LINUX_DEFAULT' /etc/default/grub

echo "common provisioning done on $(hostname)"
