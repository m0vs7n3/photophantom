# Engine upgrade — 18 Dec 2026 (after LFM tuner removal)

Goals: more accurate metric depth, sharper (non-soapy) textures/meshes, remove the LFM/VLM tuner (found useless).

## Removed
- `LiquidAITunerEngine.swift` and all `LeapSDK` / `LeapModelDownloader` SPM dependencies (app bundle no longer embeds LeapSDK; ~2 MB + model download UI gone).
- Live Vision/VLM telemetry tuning loop in `ScannerController`; `AITuningProfile` is now a static per-mode record (`tunerSource = "Static scene profile"`).
- UI: LFM download card removed; tabs keep Normal (DA2 baseline) + MoGe-2 (`AI-Assisted`) + Compare (A/B).

## Depth accuracy changes
1. **Aspect-true MoGe-2 input** (`DepthEngine.swift`, `Tests/benchmark_internet.swift`): every orientation is letterboxed into the 768×512 tensor preserving the true image aspect ratio (black pad), instead of stretching the image. Portrait 3:4 → 384×512 active; landscape 4:3 → 683×512 active. TUM Room raw prior error drops 13.3 → 11.1 cm; Desk 10.3 → 8.3 cm.
2. **Denser, adaptive plane sweep** (`MVS.metal`): search band narrowed to `[0.55·z0, 1.75·z0]` around the neural prior with 96 coarse inverse-depth steps (was 64 over `[0.32·z0, 2.25·z0]`), sub-pixel parabola + 13-step fine sweep around the peak. ZNCC accept threshold 0.68 → 0.64 and contrast margin 0.13 → 0.10; geometric-consistency tolerance 1.25 px / 2.5% → 1.45 px / 3.0%. Verified MVS points: Room 10,733 → 26,315 (2.45×), Desk 28,883 → 70,645 (2.45×).
3. **Robust metric calibration** (`MVSMetalEngine.fitGlobalAffineScale`): depth-offset `b` constrained to |b| ≤ 0.02 m⁻¹ (pure scale rather than a free intercept). Without this, the denser sweep corrupted the affine fit (Room fused 14.9 cm); with it Room fused 11.1 → 10.0 cm and Desk 4.1 → 3.6 cm.
4. **TSDF detail**: Room voxel 2.2 cm → 1.8 cm, truncation 7.2 cm → 5.4 cm; Object voxel 9 mm → 8 mm, truncation 2.8 cm → 2.4 cm; full-pixel integration (`pixelStride = 1`).

## Texture / mesh sharpness changes
- **Raw photo frames saved at native sensor resolution** (up to 1920×1440, JPEG q 0.90) instead of 960×720 q 0.88 — the HD UV projection now samples ~2× more texels per metre. (`ScannerController.swift`)
- **Taubin smoothing passes 6 → 3** — less over-smoothed "soap" surface.
- **Texture visibility z-buffer 384×288 → 640×480** so per-triangle view selection is less likely to pick occluded keyframes. (`MeshPostProcessor.exportHDTexturedUSDZ`)
- Mesh density rises ~1.6× (Room 142k → 248k tris; Desk 86k → 128k tris; Object 221k tris); USDZ 26–39 MB.

## Measured on TUM RGB-D (Mac harness, same frames)

| Scene | Raw neural | MVS verified | Fused depth | Mesh tris | MVS points | Time (warm) |
|---|---|---|---|---|---|---|
| Room 32v | 13.3 → **11.1 cm** | 5.6 → **5.1 cm** | 11.0 → **10.0 cm** (29.3% ≤5 cm) | 152,693 → **247,929** | 10,733 → **26,315** | ~4.8 s |
| Desk 28v room | 10.3 → **8.3 cm** | 3.1 → **3.0 cm** | 3.7 → **3.6 cm** (60.4% ≤5 cm) | 92,094 → **127,926** | 28,883 → **70,645** | ~4.0 s |
| Desk 24v object | 9.6 → **8.0 cm** | 3.2 → **3.2 cm** | 5.1 → **4.5 cm** (52.8% ≤5 cm) | 198,150 → **221,172** | 50,593 → **67,044** | ~4.0 s |

(Baseline row = previous pipeline with distorted MoGe input and old sweep; first-call Metal shader compile adds ~7 s once per process.)

## Tested but not enabled
- Horizontal-flip test-time augmentation (average inverse depth of normal + mirrored MoGe-2): Room raw 11.1 → 10.1 cm, Desk 8.3 → 8.2 cm; costs 2× CoreML inference per keyframe, left off for latency.
- MVS at 640×480 with 5×5 patch degraded accuracy (Room MVS 7.7 cm); not used.
- Relaxing thresholds without the narrowed sweep hurt Room fused (13.0 cm); reverted.

## Build / install
- `xcodebuild ... -configuration Release -destination 'generic/platform=iOS'` → BUILD SUCCEEDED (Xcode 27.2, team QZF79SD4UY, bundle com.wescan.scanner).
- Install to `svin` (iPhone 17) pending: device offline at commit time. Run:
  `xcrun devicectl device install app --device svin ~/Library/Developer/Xcode/DerivedData/weScan-ckonfddmtejjribdaqltizqawfhc/Build/Products/Release-iphoneos/weScan.app`
- After a scan: `~/.gemini/antigravity/scratch/weScan/scripts/pull_device_scans.sh svin` pulls `Documents/Scans` to `~/Documents/PhotoPhantom_Scans`.

## Notes
- CAD floorplan wall count is sensitive to mesh detail: Room now reports 7 walls / 11.2 m² (GT 10.0 m²); Desk (cluttered TUM desk) reports 1 wall / 5.5 m² vs 4 previously — floorplan fitting should be revisited separately.
- No unit test target exists in the repo; verification is the Swift benchmark harness above + Xcode Release build.
