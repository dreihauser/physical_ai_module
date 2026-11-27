#!/usr/bin/env bash
# 取得物:
#   1. カメラの物体検出モデル YOLOX-tiny（COCO, Apache-2.0）→ src/physical_ai_module/models/
#   2. シミュレーション用の人のモデル（Gazebo Fuel "Walking person" / "Standing person", CC0）→ src/pam_sim/models/
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/src/physical_ai_module/models"
URL=https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx
SHA=427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7
[ -f yolox_tiny.onnx ] || curl -fSL -o yolox_tiny.onnx "$URL"
echo "$SHA  yolox_tiny.onnx" | sha256sum -c -
[ "${1:-}" = "--detector-only" ] && exit 0
mkdir -p "$ROOT/src/pam_sim/models" && cd "$ROOT/src/pam_sim/models"
for pair in "walking_person:Walking%20person" "standing_person:Standing%20person"; do
  dir=${pair%%:*}; name=${pair#*:}
  [ -f "$dir/model.config" ] && continue
  tmp=$(mktemp -d)
  curl -fSL -o "$tmp/m.zip" "https://fuel.gazebosim.org/1.0/OpenRobotics/models/$name.zip"
  mkdir -p "$dir" && (cd "$dir" && unzip -q "$tmp/m.zip") && rm -rf "$tmp"
done
ls "$ROOT/src/pam_sim/models"
