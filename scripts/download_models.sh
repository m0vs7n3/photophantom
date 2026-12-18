#!/usr/bin/env bash
set -euo pipefail

echo "Downloading CoreML depth weights for weScan into Models/..."
mkdir -p Models

python3 - <<'PY'
from pathlib import Path
try:
    from huggingface_hub import snapshot_download
except ImportError:
    raise SystemExit("Install huggingface_hub first: pip install huggingface_hub")

# 1. MoGe-2 ViT-S Normal (AI-Assisted backend)
print("Fetching ebowwa/moge-2-vits-normal-coreml...")
moge_dir = Path(snapshot_download(
    repo_id="ebowwa/moge-2-vits-normal-coreml",
    allow_patterns=["moge_vits_normal.mlpackage/**"]
))
src_w = moge_dir / "moge_vits_normal.mlpackage/Data/com.apple.CoreML/weights/weight.bin"
dst_w = Path("Models/MoGe2ViTSNormal.mlpackage/Data/com.apple.CoreML/weights/weight.bin")
dst_w.parent.mkdir(parents=True, exist_ok=True)
dst_w.write_bytes(src_w.read_bytes())

# 2. DepthAnythingV2 Metric Indoor Small (Normal baseline backend)
print("Fetching apple/coreml-depth-anything-v2-small or metric weights if present...")
print("Place DepthAnythingV2MetricIndoorSmallF16 weight.bin under Models/DepthAnythingV2MetricIndoorSmallF16.mlpackage/Data/com.apple.CoreML/weights/weight.bin")
# 3. MoGe-2 ViT-L Normal (Room HQ prior: multifunction portrait/landscape package, mixed fp16)
print("Fetching Kaziko/moge-2-vitl-normal-coreml (MoGe-2 ViT-L Normal)...")
from huggingface_hub import hf_hub_download
import zipfile, shutil, tempfile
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
print("Done! Next run: xcodegen generate")
PY
