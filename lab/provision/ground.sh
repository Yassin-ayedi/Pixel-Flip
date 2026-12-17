#!/usr/bin/env bash
# eo-ground: container runtime for the producer, signing station and distribution server.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

apt-get install -y -q docker.io docker-compose-v2
systemctl enable --now docker
usermod -aG docker vagrant

docker --version
docker compose version
echo "ground provisioning done"
