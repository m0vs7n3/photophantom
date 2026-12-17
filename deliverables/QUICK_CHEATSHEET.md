# QUICK CHEATSHEET (read in 3 min)

**One line:** PhotoPhantom turns a phone video into a 3D model + floor plan, on a normal iPhone (no LiDAR), in seconds.

## Pipeline in 6 steps
| Step | What it is | Say this |
|---|---|---|
| **ARKit VIO** | Phone tracks its own position (camera + gyro/accel) | "Gives me where the camera was for each photo, in real meters." |
| **Monocular metric depth (MoGe-2)** | A neural net guesses distance per pixel from ONE photo | "Fast first guess, but drifts ~13 cm." |
| **Plane-sweep MVS (Metal GPU)** | Try many candidate depths, project into neighbor photos, keep the depth where the photos agree | "Uses real geometry from several views to fix the AI guess." |
| **ZNCC** | Patch similarity score, subtract mean, divide by std | "Ignores brightness changes between frames." |
| **TSDF fusion** | 3D voxel grid; each voxel stores signed distance to nearest surface (truncated), averaged over all views | "Averages noisy depth maps into one clean surface." |
| **Marching Cubes** | Extracts the surface where distance = 0 as triangles | "Turns the voxel grid into a mesh." |
| **Post-process + CAD** | Remove floaters, Taubin smoothing, snap walls flat, bake texture to USDZ; slice floor plan, fit wall lines (Hough) to DXF/SVG | "Mesh to usable model and CAD." |

## Terms
- **SOTA** = state of the art: the best published method right now.
- **Monocular depth** = depth from one image. Scale is ambiguous, so "metric" models are trained to output meters.
- **MVS** (multi-view stereo) = depth from many images with known poses.
- **Plane sweep** = test depth hypotheses d1..dN as planes; the best photo match wins. Sub-pixel: fit a parabola to the cost peak.
- **Homography** = the mapping of a pixel to another image if it lies on a plane at depth d.
- **SfM / COLMAP** = offline: find poses and a sparse cloud from photos. Slow (minutes). We use ARKit instead.
- **SLAM / ORB-SLAM3** = live pose + map. Great, but GPL license and heavy.
- **VGGT / DUSt3R** = transformers that output poses + 3D points straight from photos. Great quality, need a big GPU.
- **LingBot-Map** = streaming transformer with memory for 10k frames. Server only.
- **3DGS / 2DGS / Brush / SuGaR** = Gaussian splatting: photoreal rendering; 2DGS and SuGaR extract meshes. Slower, needs training. Future work.
- **Liquid AI LFM2.5-VL-450M** = tiny vision-language model (4-bit) running on the phone; reads a frame, outputs tuning settings.
- **CoreML / ANE** = Apple's ML runtime / Neural Engine chip.
- **Metal** = Apple's GPU language; our MVS kernels.
- **TUM RGB-D** = public dataset with ground-truth depth, our test set.

## Your numbers (all on Mac, TUM RGB-D)
- Raw depth error: **63.2 cm (Depth Anything V2) → 13.3 cm (MoGe-2)**, room.
- After MVS: **5.6 cm** room, **3.1 cm** desk. Fused mesh: 11.0 cm room, 3.7 cm desk.
- Time: 3.8 s to 12.2 s. (Mac numbers, say so.)

## 6 answers you will need
1. **Why no LiDAR?** Base iPhones and endoscopes have none; RGB works everywhere.
2. **Why MVS if AI depth exists?** AI drifts 10–13 cm; multi-view geometry locks it to 3–6 cm.
3. **Blank wall?** MVS cannot match it, so the tuner trusts the AI prior more and snaps walls flat.
4. **Why TSDF, not splatting?** One fast pass, averages noise, gives a clean mesh for CAD.
5. **Why did Room fail?** No camera movement means no triangulation; fixed with 0.24 m spacing, plus edge-smear fix.
6. **Limits?** Mirrors, glass, dark rooms, no loop closure, and I did not time it on the iPhone itself.
