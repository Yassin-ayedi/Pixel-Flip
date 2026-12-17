#!/usr/bin/env bash
# Install the SOC dashboard on eo-receiver (after the receiver service).
# Run inside the VM:  sudo bash /opt/ttp/lab/services/dashboard/deploy.sh
# Then open http://192.168.56.20:8000 from the host.
set -euo pipefail
REPO=/opt/ttp
APP=/opt/eo-dashboard

/opt/venv/bin/python -c "import fastapi, uvicorn" 2>/dev/null || {
  echo "== installing FastAPI and uvicorn into /opt/venv"
  /opt/venv/bin/pip install -q --timeout 120 --retries 10 fastapi "uvicorn[standard]"
}

echo "== installing dashboard to $APP"
rm -rf "$APP"
mkdir -p "$APP"
cp -r "$REPO/lab/services/dashboard/dashboard.py" "$REPO/lab/services/dashboard/static" "$APP/"
chmod -R a+rX,go-w "$APP"

cp "$REPO/lab/services/dashboard/eo-dashboard.service" /etc/systemd/system/eo-dashboard.service
systemctl daemon-reload
systemctl enable eo-dashboard >/dev/null 2>&1
systemctl restart eo-dashboard
systemctl --no-pager --lines=0 status eo-dashboard | head -3
# uvicorn takes several seconds to start on a 1-vCPU machine
for i in $(seq 1 30); do
  curl -fsS -o /dev/null http://127.0.0.1:8000/api/stats 2>/dev/null && { echo "== dashboard answers on port 8000"; exit 0; }
  sleep 2
done
echo "== dashboard did not answer within 60 s: sudo journalctl -u eo-dashboard"; exit 1
