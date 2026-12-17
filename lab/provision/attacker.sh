#!/usr/bin/env bash
# eo-attacker: lab network address and network attack tooling (Kali rolling).
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
LAB_IP="${1:?usage: attacker.sh <lab ip>}"

# Lab interface: the second adapter (the first is Vagrant's NAT). Kali uses
# NetworkManager, which Vagrant does not configure, so set a static address here.
LAB_IF=$(ip -o link show | awk -F': ' '$2 ~ /^(eth|enp)/ {print $2}' | sed -n 2p)
if ! nmcli -t -f NAME con show | grep -qx eo-lab; then
  nmcli con add type ethernet ifname "$LAB_IF" con-name eo-lab \
    ipv4.method manual ipv4.addresses "$LAB_IP/24" ipv4.never-default yes ipv6.method disabled
fi
nmcli con up eo-lab
ip -4 -br addr show "$LAB_IF"

apt-get update -q
# dsniff provides arpspoof; mitmproxy for HTTP interception; python libs to forge files.
apt-get install -y -q dsniff mitmproxy tcpdump nmap python3-pil python3-numpy curl jq
echo "attacker provisioning done"
