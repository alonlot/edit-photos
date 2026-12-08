#!/usr/bin/env bash
# Install dependencies and download the local models (no API keys needed).
set -euo pipefail
cd "$(dirname "$0")/.."
pip install -q -r requirements.txt
mkdir -p models
dl() { [ -s "models/$2" ] || curl -fsSL --retry 3 -o "models/$2" "$1"; }
dl https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx face_detection_yunet_2023mar.onnx
dl https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx face_recognition_sface_2021dec.onnx
# Segmentation models (rembg downloads them into models/ on first use, ~1 GB each for BiRefNet).
python3 - <<'PY'
import os; os.environ["U2NET_HOME"] = os.path.abspath("models")
from rembg import new_session
for m in ("birefnet-portrait", "birefnet-general"):
    new_session(m); print("ready:", m)
PY
echo "setup done"
