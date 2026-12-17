# `PhotoPhantom` — Zero-to-Hero CV Finals Oral Defense Cheat Sheet

> **Read this whole page once before walking in.** Everything you need — the 30-second pitch, plain-English intuition for every computer vision stage, why you chose each library/model, exact numbers from our verified runs, and sharp answers to tough professor questions — is right here.

---

## 1. Your 30-Second Elevator Pitch (Say This First!)
> "Most mobile phones don't have a LiDAR scanner, yet cloud 3D models like VGGT, DUSt3R, or LingBot-Map need heavy server GPUs. We built **PhotoPhantom**, a **100% on-device non-LiDAR 3D scanner running live on iPhone 17 under 13 seconds**. We combine **ARKit 6-DoF camera tracking**, a CoreML **MoGe-2 ViT-S metric depth prior** (which cut raw room depth error by **4.7×**, from 63.2 cm to 13.3 cm), custom **Metal GPU Plane-Sweep Multi-View Stereo** (locking accuracy down to **3.1–5.6 cm**), and **TSDF volumetric fusion + CAD floorplan extraction** — all steered live by an on-device **Liquid AI LFM2.5-VL** + Vision scene tuner inside a 3-tab **Normal vs AI-Assisted vs Compare** app."

---

## 2. Architecture & Every Technique Explained (From Absolute Zero)

Think of building a 3D model from regular iPhone video like **building a sculpture from photographs** in 6 stages:

### Stage 1 — Camera Poses (`ARKit` Visual-Inertial Odometry, 60 Hz)
- **Plain English:** Before placing points in 3D, we must know *where the phone was* and *where it pointed* for every photo. Apple's **ARKit** fuses camera pixels (optical flow / visual features) with the iPhone IMU (gyroscope + accelerometer) to output metric 6-DoF pose matrices $T_{cw} = [R \mid t]$ and camera intrinsics $K$ (`focal_x, focal_y, cx, cy`).
- **Why not COLMAP/ORB-SLAM3 on iPhone?** COLMAP takes minutes of offline feature matching; ORB-SLAM3 is GPL-3.0 licensed and heavy for real-time App Store code. Using ARKit gives free, drift-bounded metric poses at 60 FPS so our pipeline finishes in **3.8–12.2 s**.
- **Critical bug we fixed (`ScannerController.swift`):** In our previous Room Mode, a frame was captured every `0.65 m` OR every `16°` wrist turn. Standing still and turning your wrist produces **zero translation baseline ($t \approx 0$)** — geometrically you cannot triangulate depth without moving sideways! We lowered baseline to **`0.24 m`**, gated rotation keyframes with `(dist ≥ 0.10 m && deg ≥ minDeg) || deg ≥ 38°`, and increased room keyframe capacity to **`28`**.

### Stage 2 — Neural Metric Depth Prior (`CoreML` + `MoGe-2 ViT-S` vs `DepthAnythingV2`)
- **Plain English:** A single 2D photo loses distance (is that a giant cup far away or a tiny cup close up?). A neural depth model looks at semantics, shadows, and perspective cues to guess **metric distance in meters for every pixel**.
- **Why we replaced Depth Anything V2 with MoGe-2 ViT-S:**
  - `Depth Anything V2 Metric Indoor Small` (Normal tab baseline, 47 MB) had **63.2 cm** median error on TUM Room (`58.2 cm` on Desk).
  - We benchmarked `DepthPro2-S` (`19.4 cm`, `28.4 ms/fr`) and `DA3-Small-3views` (`20.9 cm`, `91.6 ms/fr`), and **`MoGe-2 ViT-S Normal`** (`69 MB FP16`) won cleanly with **`13.3 cm` raw error on TUM Room (`4.7×` better)** and **`10.3 cm` on TUM Desk** (`~62.3 ms/fr`).
- **Critical bug we fixed (`DepthEngine.swift`):** When capturing upright in portrait orientation, `clampedToExtent()` smeared vertical edge pixels horizontally across CoreML's landscape tensor, causing fake vertical stripes/walls in the depth map. Replacing it with **black letterboxing + 2 px inset cropping** fixed the edge hallucinations completely.

### Stage 3 — Custom Metal GPU Plane-Sweep MVS (`MVSMetalEngine.swift` + `MVSMetalKernels.txt`)
- **Plain English:** Neural depth makes educated guesses, so flat walls bend slightly and scales drift (`10–13 cm`). **Multi-View Stereo (MVS)** uses *real geometry*: take a pixel in reference frame $c$, sweep candidate depths $d \in [d_{\min}, d_{\max}]$ around the MoGe-2 guess, project each candidate depth into `5–8` nearby frames via homography/reprojection, and measure **ZNCC (Zero-Mean Normalized Cross-Correlation)** patch similarity.
- **Why ZNCC?** Subtracting patch mean and dividing by standard deviation makes matching **invariant to auto-exposure / brightness shifts** when moving an iPhone around a room!
- **Result:** Fitting a sub-pixel parabola around the peak ZNCC score plus bilateral filtering drops error from **`13.3 cm → 5.6 cm` on TUM Room** and **`10.3 cm → 3.1 cm` on TUM Desk**.
- **Why we still keep Neural Depth:** On completely blank white drywall, ZNCC sees identical white pixels at every depth (zero gradient). Where MVS confidence is low, `MVSMetalEngine` falls back gracefully using `priorTrustWeight` toward the MoGe-2 prior!

### Stage 4 — Weighted 3D TSDF Volumetric Fusion & Marching Cubes
- **Plain English:** You now have 24–32 noisy depth maps from different angles. Instead of dumping raw point clouds together (which look like ugly overlapping dots), **TSDF (Truncated Signed Distance Function)** divides 3D space into a voxel grid. Every voxel stores: *how close am I to the nearest surface?* (positive in front, negative behind, zero right ON the surface) plus a running confidence weight:
  $$D_{\text{new}}(x) = \frac{W(x) D(x) + w_k d_k(x)}{W(x) + w_k}$$
- **Marching Cubes** walks across the voxel grid where the distance crosses zero ($D(x) = 0$) and stitches smooth connected triangles — turning dots into a **watertight solid mesh**.

### Stage 5 — Mesh Cleanup, Planar Wall Snapping & Texture Atlas (`MeshPostProcessor.swift`)
- Removes tiny floating blobs ("floaters"), smooths staircase voxel artifacts with **Taubin smoothing** (which doesn't shrink the object like naive Laplacian smoothing), snaps large vertical wall segments via **Manhattan planar projection** (`planarSnapStrength`) while leaving furniture untouched, and projects real high-res `raw_XX.jpg` camera pixels back onto triangles into an **Apple USDZ** 3D file you can preview in AR.

### Stage 6 — Automated CAD Floorplan Extraction (`CADFloorPlanGenerator.swift`)
- Slices the 3D mesh vertically above the floor, builds a top-down 2D orthographic occupancy grid, detects dominant straight lines with **2D Hough / orthogonal clustering**, and exports vector **`DXF` (AutoCAD), `SVG`, and `JSON`** floorplans (e.g., **7 walls, 10.0 m²** on TUM Room).

### Bonus AI Layer — Real-Time Liquid AI Scene Tuner (`LiquidAITunerEngine.swift`)
- **Two-tier real-time loop:**
  1. **Always-On Tier (1.5 Hz):** Apple Vision/Accelerate computes **Laplacian texture variance** (blank walls vs wood desk), **glare fraction**, horizontal/vertical gradient ratio, and ARKit plane/speed stats.
  2. **On-Device VLM Tier (~3.5 s):** Uses **`Liquid4All LeapSDK` + `LFM2.5-VL-450M` (`Q4_0`)** running purely on iPhone. It reads a live JPEG snapshot and outputs structured JSON controlling **`keyframeBaselineMeters`**, **`priorTrustWeight`**, and **`planarSnapStrength`** in real time.

---

## 3. How to Answer Comparisons to Famous CV Papers (If Prof Asks!)

| Tool / Paper | One-Sentence Explanation | Why We Used or Beat It |
| :--- | :--- | :--- |
| **COLMAP** | Classical Structure-from-Motion + PatchMatch MVS | Offline & slow (minutes). We run on-device in `3.8–12.2 s`. |
| **ORB-SLAM3** | Classical visual-inertial SLAM (`IEEE T-RO 2021`) | Great benchmark reference, but GPL-3.0 license prevents shipping in our iOS app. |
| **VGGT** (`CVPR'25 Best Paper`) / **DUSt3R** (`CVPR'24`) | Feed-forward multi-view 3D transformers predicting pose + pointmap directly | Too big for non-LiDAR mobile VRAM in real time (`>4 GB` GPU). Great server/offline benchmark. |
| **LingBot-Map** (`ECCV'26`) | Streaming transformer with paged KV-cache memory for 10,000 frames @ 20 FPS | CUDA/FlashInfer dependency keeps it server-side; inspired our streaming window mindset. |
| **3DGS / 2DGS / Brush / SuGaR / SuperSplat / gsplat** | Differentiable Gaussian splats for photoreal novel view rendering & surface meshing | **Complementary!** Splatting is for rendering & mesh extraction *after* camera poses/points; our USDZ mesh pipeline is faster (`<13s`) for CAD dimensions and metric surfaces on phone. |
| **EndoSLAM / PhantomMap Proposal** | Dual-scale research question: can one pipeline map rooms AND silicone colon phantoms? | Our proposal (`phantommap_research_proposal.docx`) motivated designing weak-texture fallbacks & failure analysis for specular surfaces! |

---

## 4. Top 12 Likely Professor Questions & Winning Answers

1. **Q: Why didn't you just use Apple LiDAR?**
   > "Standard iPhones (like our iPhone 17 base test device) do not have LiDAR, and external cameras like USB endoscopes don't have LiDAR either. Solving monocular + MVS reconstruction on standard RGB + IMU generalizes everywhere."

2. **Q: What happens when you point the phone at a blank white wall with zero texture?**
   > "Classical MVS ZNCC fails on textureless walls because all pixels match equally. Our `LiquidAITunerEngine` detects low Laplacian texture variance, boosts `priorTrustWeight` up to `0.45` so `MoGe-2` depth guides the surface, and boosts `planarSnapStrength` up to `0.85` to keep the wall flat."

3. **Q: If `MoGe-2` already predicts depth in 62 ms, why spend Metal GPU time on Plane-Sweep MVS?**
   > "Monocular depth priors drift in metric scale (`13.3 cm` median error on TUM Room, `10.3 cm` on Desk). Plane-Sweep MVS uses epipolar geometry across `5–8` real viewpoints to lock textured surfaces down to **`3.1–5.6 cm` median error**."

4. **Q: How is depth scale determined — didn't your monocular model guess arbitrary scale?**
   > "Two safeguards: first, `MoGe-2 ViT-S Normal` has a learned metric head (`13.3 cm` raw error without GT scaling); second, ARKit VIO fuses metric IMU acceleration with optical flow to give metric camera translations $t_{cw}$, so MVS triangulation automatically operates in **true meters**."

5. **Q: What if ARKit tracking drifts over a whole apartment?**
   > "We acknowledge no global loop closure / bundle adjustment runs after scan end (unlike ORB-SLAM3). Adding lightweight keyframe pose-graph optimization or LingBot-Map-style trajectory memory is the direct next step."

6. **Q: Why TSDF + Marching Cubes instead of Poisson Surface Reconstruction or 3D Gaussian Splatting?**
   > "3DGS optimizes thousands of iterations for view synthesis and struggles with clean flat CAD walls (`2DGS`/`SuGaR` fix this offline, slower). TSDF runs in a single GPU pass under a second, naturally averages noisy MVS outliers via weights, and feeds directly into CAD wall slicing."

7. **Q: Isn't running an LLM/VLM (`LFM2.5-VL-450M`) every 3.5 seconds too slow on iPhone?**
   > "Only the slow scene-policy hints run on `LFM2.5-VL` asynchronously (~3.5 s cadence) using 4-bit `Q4_0` quantization via `LeapSDK`. The actual capture loop and heuristic Vision telemetry never block—they run smoothly at `1.5–60 Hz` even if the VLM isn't loaded."

8. **Q: How do you ensure a fair comparison between `Normal` and `AI-Assisted` modes in your app?**
   > "We built `DualComparisonRunner`: every scan saves its exact `raw_XX.jpg` frames and `keyframes.json` ARKit poses. Pressing **Run Counterpart** replays the *exact same frames and poses* through the other depth model (`DA2` vs `MoGe-2`) and links them for Split 3D and CAD Diff inspection."

9. **Q: Why did Room Mode fail initially and how did you debug it scientifically?**
   > "Two concrete root causes: (1) a `0.65 m` baseline + ungated `16°` wrist-turn rule triggered zero-baseline rotation keyframes where triangulation blows up (`→` fixed to `0.24 m` + translation gate), and (2) `CIImage clampedToExtent()` smeared vertical portrait borders horizontally (`→` fixed with clean black letterboxing)."

10. **Q: How does this connect to your written proposal (`PhantomMap` / Endoscopy)?**
    > "Notice the proposal asks whether one reconstruction stack transfers between phone rooms and specular/textureless silicone colon phantoms. Building non-LiDAR failure defenses (glare detection, low-texture prior fallback, real-time AI parameter adaptation) on iPhone is Track B of that dual-scale benchmark."

11. **Q: Did you evaluate on ground-truth geometry or just visual demos?**
    > "Both: we ran headless Swift + CoreML benchmarks against ground-truth trajectories/depths from **TUM RGB-D (`freiburg1_room` & `freiburg1_desk`)** achieving `3.7 cm` fused median error on Desk and `11.0 cm` on Room (`5.6 cm` MVS), AND deployed the live app to iPhone 17 (`PID 22467`)."

12. **Q: What are the honest limitations?**
    > "Pure mirrors/glass still confuse MVS and monocular depth, pure in-place panning without translation under-constrains depth, and global loop closure isn't implemented yet for multi-room buildings."
