#!/usr/bin/env bash
# Install the receiver service on eo-receiver from the shared repository (/opt/ttp).
# Run inside the VM:  sudo bash /opt/ttp/lab/services/receiver/deploy.sh
# The code is COPIED (installed), so the running service does not depend on the shared folder.
set -euo pipefail
REPO=/opt/ttp
APP=/opt/eo-receiver
# Layer 2 = detector v5 (weights under the DINOv3 licence: they stay inside the lab, never published)
# + its per-format thresholds (detector.json, written by src.pipeline.calibrate_detector).
WEIGHTS="$REPO/outputs/gdd/gdd_convnext_dinov3_v5.pt"
DETCFG="$REPO/lab/services/receiver/detector.json"
MODEL_FILE=$(basename "$WEIGHTS")

echo "== python packages: v5 needs transformers (DINOv3 ConvNeXt architecture)"
if ! /opt/venv/bin/python -c "import transformers" 2>/dev/null; then
  /opt/venv/bin/pip install -q "transformers==5.4.0"
fi
/opt/venv/bin/python -c "import transformers; print('   transformers', transformers.__version__)"

id eo-receiver >/dev/null 2>&1 || useradd --system --no-create-home --shell /usr/sbin/nologin eo-receiver

echo "== installing code to $APP"
rm -rf "$APP/src"
mkdir -p "$APP/model"
cp -r "$REPO/src" "$APP/src"
rm -rf "$APP/src/security/test_data" "$APP/src/security/test_results"
find "$APP/src" -name __pycache__ -type d -prune -exec rm -rf {} +
cp "$REPO/lab/services/receiver/receiver_service.py" "$APP/"
[ -f "$WEIGHTS" ] || { echo "missing model weights: $WEIGHTS"; exit 1; }
[ -f "$DETCFG" ] || { echo "missing detector thresholds: $DETCFG"; exit 1; }
rm -f "$APP"/model/*.pt "$APP"/model/*.orig          # only the deployed detector stays
cp "$WEIGHTS" "$APP/model/"

echo "== configuration in /etc/eo-receiver"
mkdir -p /etc/eo-receiver /var/lib/eo-receiver
cp "$REPO/lab/services/receiver/policy.json" /etc/eo-receiver/policy.json
cp "$DETCFG" /etc/eo-receiver/detector.json
# defense S6: area-of-interest the ground segment actually images (producer: 48.20,11.60 +-0.25)
[ -f /etc/eo-receiver/aoi.json ] || printf '{"lat_min":47.5,"lat_max":48.9,"lon_min":10.9,"lon_max":12.3}\n' > /etc/eo-receiver/aoi.json
chown -R eo-receiver:eo-receiver /var/lib/eo-receiver

echo "== defense S4: pin the model hash + build the canary self-test"
sha256sum "$APP/model/$MODEL_FILE" | awk '{print $1}' > /etc/eo-receiver/model.sha256
echo "   pinned $(cat /etc/eo-receiver/model.sha256 | cut -c1-16)..."
rm -rf /etc/eo-receiver/canary                       # one clean + one tampered image PER FORMAT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PYTHONPATH="$APP" /opt/venv/bin/python - "$APP/model/$MODEL_FILE" /etc/eo-receiver/detector.json <<'PY' || { echo "   FAILED: canary pair not clean-cut; the service would halt at start. Fix before deploying."; exit 1; }
import csv, glob, sys
from src.pipeline.detector import load_detector
from src.security.model_integrity import make_canaries
det = load_detector(sys.argv[1], sys.argv[2])
srcs = {"sentinel2_64": sorted(glob.glob("/opt/ttp/data/raw/eurosat/EuroSAT_RGB/*/*.jpg"))[:40]}
if det.multi_format:                                 # v5 also reads high-res products (xBD 512 px)
    gdd = "/opt/ttp/data/raw/gdd"
    rows = csv.DictReader(open(f"{gdd}/test_indomain_detection.csv", encoding="utf-8"))
    srcs["highres_512"] = [f"{gdd}/{r['image_filepath']}" for r in rows
                           if r["label"] == "real" and r["source_dataset"] == "xbd"][:40]
print("   canary:", make_canaries(det, srcs, "/etc/eo-receiver/canary"))
PY
chmod -R a+rX /etc/eo-receiver

cp "$REPO/lab/services/receiver/eo-receiver.service" /etc/systemd/system/eo-receiver.service
systemctl daemon-reload
if [ ! -f /etc/eo-receiver/trusted_keys.json ]; then
  echo "== no trust store yet: enroll the ground station key first (lab/scripts/enroll_key.py), then run this again"
  exit 2
fi

echo "== defense S9: pin the config (policy + trust store + AOI)"
PYTHONPATH="$APP" /opt/venv/bin/python - <<'PY'
from src.security.model_integrity import pin_config
lines = pin_config("/etc/eo-receiver", "/etc/eo-receiver/config.sha256")
print(f"   pinned {len(lines)} config files")
PY
chmod a+rX /etc/eo-receiver/config.sha256

systemctl enable eo-receiver >/dev/null 2>&1
systemctl restart eo-receiver
sleep 2
systemctl --no-pager --lines=0 status eo-receiver | head -3
echo "== deployed. Follow the log with: sudo journalctl -u eo-receiver -f"
