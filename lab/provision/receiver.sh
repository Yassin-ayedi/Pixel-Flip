#!/usr/bin/env bash
# eo-receiver: Python environment for the two-layer verifier (CPU only).
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

apt-get install -y -q python3-venv python3-pip

VENV=/opt/venv
if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
fi
"$VENV/bin/pip" install -q --upgrade pip
# CPU-only PyTorch wheels (much smaller than the CUDA build).
"$VENV/bin/pip" install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu
"$VENV/bin/pip" install -q numpy pillow cryptography matplotlib psutil pytest rasterio fastapi "uvicorn[standard]"
# Detector v5: DINOv3 ConvNeXt architecture (the version that loaded and scored v5 on the dev laptop).
"$VENV/bin/pip" install -q "transformers==5.4.0"
chown -R vagrant:vagrant "$VENV"
grep -q '/opt/venv/bin/activate' /home/vagrant/.bashrc || echo 'source /opt/venv/bin/activate' >> /home/vagrant/.bashrc

"$VENV/bin/python" -c "import torch, numpy, PIL, cryptography; print('torch', torch.__version__, 'numpy', numpy.__version__)"
echo "receiver provisioning done"
