# `.formline` capture bundle format

A `.formline` session is a self-contained directory written once during capture and read by the Mac engine (and, per the plan, by the future iPhone runtime). All positions are metres; all timestamps are seconds.

```text
<scan-title>.formline/
  manifest.json         # session metadata (atomic temp+rename writes)
  frames.jsonl          # append-only, fsync'd one JSON object per accepted keyframe
  frames/
    frame_000000.jpg    # RGB JPEG, quality 92, EXIF-rotated to upright
    ...
  reconstructions/      # optional outputs written by a later processing stage
    <tier>/...
```

## `manifest.json` (schemaVersion 1)

| Field | Type | Notes |
| :--- | :--- | :--- |
| `id` | string (UUID) | Bundle identifier |
| `title` | string | User-editable display name |
| `mode` | `"object"` \| `"room"` | Capture guidance mode |
| `capturePattern` | `"orbit"` \| `"walkthrough"` \| `"rotation"` | Capture pattern |
| `source` | `"iphone"` \| `"real_benchmark"` \| `"synthetic"` | Provenance label |
| `sourceDetail` | string | Device or dataset identifier |
| `createdAt`, `updatedAt` | ISO-8601 string | Timestamps |
| `frameCount` | int | Reconciled against `frames.jsonl` |
| `trajectoryLengthMeters` | number | Cumulative camera travel |
| `state` | string | Capture-stage state; Mac engine ignores it |
| `schemaVersion` | int | `1` |

## `frames.jsonl` record

One JSON object per line, appended after the JPEG is fsync'd to disk:

| Field | Type | Notes |
| :--- | :--- | :--- |
| `index` | int | Sequential keyframe index |
| `filename` | string | Relative path, e.g. `frames/frame_000000.jpg` |
| `timestamp` | number | Seconds since session start |
| `width`, `height` | int | Upright JPEG pixel dimensions |
| `intrinsics` | 3×3 array | Row-major `[[fx,0,cx],[0,fy,cy],[0,0,1]]` for the upright image |
| `cameraToWorld` | 4×4 array | Row-major rigid transform; Y-up world, camera looks down −Z, +X right, +Y up |
| `gravity` | [x,y,z] | Unit gravity vector in world frame (nominal `[0,-1,0]`) |
| `exposureDuration`, `iso`, `ev` | number, optional | Capture exposure metadata |
| `trackingState` | `"normal"` \| `"limited"` \| `"notAvailable"` | VIO tracking quality |
| `sharpness` | number | Normalised Laplacian variance |
| `motionDeltaMeters` | number | Translation from previous accepted keyframe |
| `rotationDeltaDegrees` | number | Rotation from previous accepted keyframe |
| `coverageBin` | int, optional | Guidance bin covered by this frame |

## Conventions

- **Camera-only.** No depth-sensor data is stored or read.
- **Portrait rotation is baked in.** The JPEG, `intrinsics`, and `cameraToWorld` are rotated together; downstream code never needs an EXIF orientation branch.
- **Crash-safe.** `frames.jsonl` may end in a truncated line after a crash; readers skip invalid JSON tails and any record whose JPEG is missing.
- **Tier folders.** `reconstructions/<tier>/` holds whatever a processing stage writes (`mesh.glb`, `mesh.usdz`, `mesh.obj`, `texture.jpg`, `quality.json`, etc.). Mac tier outputs live under tiers such as `mac_heavy`, `mac_lite`, and `mac_int4`.
