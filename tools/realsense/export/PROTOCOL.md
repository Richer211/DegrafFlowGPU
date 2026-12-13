# Degraf alarm cloud export (v1)

Unity reads this package. This repository does not contain Unity or C#.

## Package

`samples/seq_belt_keychain_alarm/`

| File | Role |
| --- | --- |
| `frames.csv` | One row per pair: time, IDLE/MOVING, MAIN blob, path to ply |
| `clouds/NNNN.ply` | Point cloud for that pair (binary little-endian XYZRGB) |
| `checkpoints.csv` | Three camera pixels with camera XYZ and Unity XYZ for self-check |
| `meta.txt` | Human summary (camera intrinsics, counts). Not required at runtime |

## Preferred regenerate (Degraf / InterpoNet flow — showcase quality)

Needs a KITTI-like RealSense tree **and** the precomputed flow PNGs from AutoDL
`degraf_flow_interponet` (same path as replay / `export_pointcloud_easy`). Export itself
does **not** run CUDA/TRT; it only reads those files.

```bash
python3 tools/realsense/export/export_alarm_clouds.py \
  --seq-kitti /path/to/realsense_kitti/seq_belt_keychain \
  --flow-dir  /path/to/realsense_flow/seq_belt_keychain \
  --out tools/realsense/export/samples/seq_belt_keychain_alarm \
  --max-pairs 14 --start 0 \
  --sf-thresh-m 0.02 --min-blob-px 2000 \
  --min-depth-m 0.15 --max-depth-m 1.5 \
  --max-points 200000 --pixel-stride 2 \
  --sf-max-m 0.04 --blend 0.9 --brighten-gamma 0.55 \
  --ignore-belt
```

Expected layout:

- `--seq-kitti/.../training/image_2/{stem}_10.png` + `_11.png`
- `.../training/disp_noc_0|1/{stem}_10.png`
- `.../calib/training/calib_cam_to_cam/{stem}.txt`
- `--flow-dir/{stem}_10.png` (KITTI flow PNG from Degraf/InterpoNet)

## Fallback regenerate (Farneback — lower fidelity)

Only if Degraf flow is unavailable. Current checked-in sample may be this fallback.

```bash
python3 tools/realsense/export/export_alarm_clouds.py \
  --src /path/to/realsense_seq/seq_belt_keychain \
  --out tools/realsense/export/samples/seq_belt_keychain_alarm \
  --pair-stride 3 --step 2 --max-pairs 14 --start 8 \
  --sf-thresh-m 0.008 --min-blob-px 700 \
  --min-depth-m 0.15 --max-depth-m 1.5 \
  --max-points 200000 --pixel-stride 2 \
  --sf-max-m 0.04 --blend 0.9 --brighten-gamma 0.55 \
  --ignore-belt
```

Needs OpenCV + NumPy. `ignore_belt` drops green-belt motion (conveyor demos).

Export quality knobs (same v1 file format either path):

- Depth keep `Z >= 0.15 m` so the belt plane is not clipped away
- Pixel **grid** stride 2 (not random); ~190k–200k points/frame
- Color: gamma `0.55` at export. Prefer raising exposure at capture next time
- Motion tint: `blend=0.9`, `sf_max_m=0.04`, plus MAIN-box fill

## frames.csv columns

Header row, then one data row per pair, comma-separated:

`id,stamp,src_frame0,src_frame1,status,n_blobs,raw_pct,clean_pct,blob_x,blob_y,blob_w,blob_h,blob_area,blob_sf_mm,n_points,ply`

| Field | Meaning |
| --- | --- |
| id | Pair index in this package, starting at 1 |
| stamp | Seconds on the recording clock from the first color frame of the source sequence (from `timestamps.csv`). Not Unix time |
| src_frame0 / src_frame1 | KITTI unique-frame index of `image_2 *_10` and `*_11` (chained: n's `_11` == (n+1)'s `_10`) |
| status | `IDLE` or `MOVING` |
| n_blobs | Number of MAIN motion boxes kept (0 or 1 in this sample) |
| raw_pct / clean_pct | Rough / cleaned moving fraction on the table ROI, percent |
| blob_x blob_y blob_w blob_h | MAIN box in image pixels of frame0 (origin top-left). All 0 if IDLE |
| blob_area | MAIN box area in pixels |
| blob_sf_mm | Mean scene-flow magnitude inside MAIN box, millimetres |
| n_points | Vertex count in the ply |
| ply | Relative path from the package root, e.g. `clouds/0001.ply` |

This checked-in sample has **46** rows (46 KITTI pairs with matching flow PNGs). Stamp runs 0…45 s (pair index clock). Mix: **IDLE=31, MOVING=15** after `sticky_frames=1` / `release_frames=2` (holds MOVING across 1–2 miss frames so the keychain pass does not flicker IDLE). Flow source: `realsense_flow/seq_belt_keychain` from AutoDL `degraf_flow_interponet`. Package size ≈ 116 MB.

## PLY (v2)

Packed binary, **27 bytes per vertex** (no padding):

- `float x y z` (12) + `uchar red green blue` (3) + `float sf_x sf_y sf_z` (12)
- Units: metres for XYZ and scene flow
- Frame: RealSense **aligned color camera**: x right, y down, z forward
- `sf_*` is \(P_1-P_0\) for this pair (forward `_10→_11`). InterpoNet PNG on this dump is backward vs the images, so ply vectors are written from the negated flow; object `sf_x` is negative (left in the camera). Non-object points (belt, background, depth edges, `|SF|>80mm`, z-dominant) are `(0,0,0)`. See `sf_mask` / `sf_sign` in `meta.txt` and `sf_stats.csv`.
- Unity: `usx=sf_x`, `usy=-sf_y`, `usz=sf_z`
- Colour: RGB + warm tint on the alarm region (used when the scene-flow overlay is off)

Header comment: `degraf_alarm_cloud_v2 xyzrgb + scene-flow meters camera frame`.

## Camera for this sample

From `seq_belt_keychain/calib.json` aligned block:

`fx=921.328 fy=921.404 cx=647.299 cy=359.416 baseline_m=0.05 width=1280 height=720`

Back-projection used when building the cloud:

`Z = depth_m`, `X = (u - cx) * Z / fx`, `Y = (v - cy) * Z / fy`

## What this status is

`status` comes from scene-flow magnitude + `motion_alarm` with belt-color filtering — the industrial IDLE/MOVING result used on the Mac live conveyor UI. Not a Unity invention.

## Not in v1

- Live `/tmp/degraf_live` stream (`color.jpg`, `depth_mm.u16`, `status.json`)
- Dense scene-flow vector field as a separate channel
- KITTI flow PNGs, disparity PNGs, or Degraf/TRT internal tensors
- Desk hand-push `seq_box_slide_*` packages (superseded for this showcase)
- PuzzleBot poses / trajectories
- Wheel odometry, IMU, occupancy grids
