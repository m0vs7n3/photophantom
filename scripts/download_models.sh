#!/usr/bin/env bash
# Download CoreML model weights into Models/ (weights are gitignored).
# Requirements: curl, unzip, python3 with huggingface_hub (`python3 -m pip install huggingface_hub`).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p Models

echo "[1/4] DepthAnythingV2 Metric Indoor Small (Baseline) — GitHub release weights-v1"
DA2_ZIP="${TMPDIR:-/tmp}/DepthAnythingV2MetricIndoorSmallF16.mlpackage.zip"
curl -fL --retry 3 -o "$DA2_ZIP" \
  "https://github.com/m0vs7n3/photophantom/releases/download/weights-v1/DepthAnythingV2MetricIndoorSmallF16.mlpackage.zip"
unzip -q -o "$DA2_ZIP" -d Models
rm -f "$DA2_ZIP"

python3 - <<'PY'
from pathlib import Path
import shutil, tempfile, zipfile
from huggingface_hub import snapshot_download, hf_hub_download

# [2/4] MoGe-2 ViT-S Normal (live capture preview prior). MoGe weights: CC BY-NC-SA 4.0.
print("[2/4] ebowwa/moge-2-vits-normal-coreml — MoGe-2 ViT-S Normal")
moge_dir = Path(snapshot_download(
    repo_id="ebowwa/moge-2-vits-normal-coreml",
    allow_patterns=["moge_vits_normal.mlpackage/**"],
))
src_w = moge_dir / "moge_vits_normal.mlpackage/Data/com.apple.CoreML/weights/weight.bin"
dst_w = Path("Models/MoGe2ViTSNormal.mlpackage/Data/com.apple.CoreML/weights/weight.bin")
dst_w.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(src_w, dst_w)

# [3/4] MoGe-3 ViT-L Normal (HQ post-capture prior pass). MoGe weights: CC BY-NC-SA 4.0.
print("[3/4] ebowwa/moge-3-coreml — MoGe-3 ViT-L Normal")
moge3_dir = Path(snapshot_download(
    repo_id="ebowwa/moge-3-coreml",
    allow_patterns=["moge3_vitl.mlpackage/**"],
))
src3 = moge3_dir / "moge3_vitl.mlpackage"
dst3 = Path("Models/MoGe3ViTLNormal.mlpackage")
if dst3.exists():
    shutil.rmtree(dst3)
shutil.copytree(src3, dst3, ignore=shutil.ignore_patterns("._*", ".DS_Store"))

# [4/4] MoGe-2 ViT-L Normal (optional benchmark reproduction, Kaziko mixed fp16 package).
print("[4/4] Kaziko/moge-2-vitl-normal-coreml — MoGe-2 ViT-L Normal (benchmark reference)")
zpath = hf_hub_download(repo_id="Kaziko/moge-2-vitl-normal-coreml", filename="moge2-vitl-normal-mixed.mlpackage.zip")
with tempfile.TemporaryDirectory() as td:
    with zipfile.ZipFile(zpath) as z:
        z.extractall(td)
    src_pkg = Path(td) / "moge2-vitl-normal-mixed.mlpackage"
    dst_pkg = Path("Models/MoGe2ViTLNormal.mlpackage")
    if dst_pkg.exists():
        shutil.rmtree(dst_pkg)
    dst_pkg.mkdir(parents=True)
    shutil.copy2(src_pkg / "Manifest.json", dst_pkg / "Manifest.json")
    shutil.copytree(src_pkg / "Data", dst_pkg / "Data", ignore=shutil.ignore_patterns("._*", ".DS_Store"))
print("All weights ready under Models/. Next: xcodegen generate")
PY
