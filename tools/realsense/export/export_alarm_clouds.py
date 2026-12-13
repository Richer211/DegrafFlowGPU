#!/usr/bin/env python3
"""Export IDLE/MOVING alarm point-cloud replay for the Unity showcase.

Preferred path (matches the cloud demo you already ran):
  KITTI-like RealSense seq + precomputed Degraf/InterpoNet flow PNGs
  (--seq-kitti + --flow-dir). No CUDA needed at export time; flow is read only.

Fallback path (Mac live-like, lower fidelity):
  raw RealSense v0 seq + Farneback (--src).

Writes the same v1 package:
  frames.csv, clouds/<id>.ply, checkpoints.csv, meta.txt
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

# Allow `python tools/realsense/export/export_alarm_clouds.py` from repo root.
_HERE = Path(__file__).resolve().parent
_RS = _HERE.parent
if str(_RS) not in sys.path:
    sys.path.insert(0, str(_RS))

from motion_alarm import AlarmConfig, StickyAlarm, run_alarm  # noqa: E402
from viz_scene_flow import (  # noqa: E402
    compute_scene_flow,
    load_calib,
    read_kitti_disp,
    read_kitti_flow,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--src",
        default="",
        help="RealSense v0 seq dir (color/depth/calib.json). Farneback fallback only.",
    )
    p.add_argument(
        "--seq-kitti",
        default="",
        help="KITTI-like RealSense root (training/image_2, disp_*, calib). Preferred with --flow-dir.",
    )
    p.add_argument(
        "--flow-dir",
        default="",
        help="Precomputed Degraf/InterpoNet flow PNGs ({stem}_10.png). Preferred with --seq-kitti.",
    )
    p.add_argument("--out", required=True, help="Output package directory")
    p.add_argument("--pair-stride", type=int, default=4, help="Frame gap inside one pair (v0/--src only)")
    p.add_argument("--step", type=int, default=4, help="Advance start index (v0/--src only)")
    p.add_argument("--max-pairs", type=int, default=12, help="Max pairs to export")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--of-scale", type=float, default=0.5)
    p.add_argument("--max-points", type=int, default=200000)
    p.add_argument("--min-depth-m", type=float, default=0.15)
    p.add_argument("--max-depth-m", type=float, default=1.5)
    p.add_argument(
        "--pixel-stride",
        type=int,
        default=2,
        help="keep every Nth pixel on a grid (1=full). Prefer this over random subsample.",
    )
    p.add_argument("--sf-thresh-m", type=float, default=0.008)
    p.add_argument("--min-blob-px", type=int, default=1200)
    p.add_argument("--sf-max-m", type=float, default=0.04, help="heat full-scale (m); lower = hotter tint")
    p.add_argument("--blend", type=float, default=0.9)
    p.add_argument(
        "--brighten-gamma",
        type=float,
        default=0.55,
        help="export-time gamma <1 brightens dark RealSense RGB; 1=off",
    )
    p.add_argument(
        "--ignore-belt",
        action="store_true",
        help="use green-belt object filter (conveyor demos). Off for desk/box slides.",
    )
    p.add_argument(
        "--sticky-frames",
        type=int,
        default=1,
        help="consecutive MOVING hits before latching (1 = latch on first hit)",
    )
    p.add_argument(
        "--release-frames",
        type=int,
        default=2,
        help="keep MOVING across this many miss frames (anti-flicker hold)",
    )
    return p.parse_args()


def farneback_flow(bgr0: np.ndarray, bgr1: np.ndarray, scale: float) -> np.ndarray:
    g0 = cv2.cvtColor(bgr0, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(bgr1, cv2.COLOR_BGR2GRAY)
    if scale < 0.999:
        g0s = cv2.resize(g0, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        g1s = cv2.resize(g1, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        g0s, g1s = g0, g1
    flow_s = cv2.calcOpticalFlowFarneback(
        g0s, g1s, None, 0.5, 3, 21, 3, 5, 1.1, 0
    )
    if scale < 0.999:
        flow = cv2.resize(flow_s, (g0.shape[1], g0.shape[0]), interpolation=cv2.INTER_LINEAR)
        flow *= 1.0 / scale
    else:
        flow = flow_s
    return flow.astype(np.float32)


def depth_mm_to_disp(depth_mm: np.ndarray, fx: float, baseline_m: float) -> np.ndarray:
    disp = np.zeros(depth_mm.shape, np.float32)
    m = depth_mm > 1
    z = depth_mm[m].astype(np.float32) * 0.001
    disp[m] = (fx * baseline_m) / np.maximum(z, 1e-4)
    return disp


def depth_from_disp(disp: np.ndarray, fx: float, baseline: float) -> np.ndarray:
    z = np.zeros_like(disp, np.float32)
    m = (disp > 1.0) & (disp < 300)
    z[m] = (fx * baseline) / disp[m]
    return z


def write_ply_binary(path: Path, xyz: np.ndarray, rgb: np.ndarray, sf: np.ndarray | None = None) -> None:
    """Packed binary: XYZRGB (15 B) or XYZRGB + sf_xyz (27 B, no padding)."""
    n = xyz.shape[0]
    if sf is None:
        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"element vertex {n}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        ).encode("ascii")
        dt = np.dtype({"names": ["x", "y", "z", "r", "g", "b"], "formats": ["<f4", "<f4", "<f4", "u1", "u1", "u1"], "offsets": [0, 4, 8, 12, 13, 14], "itemsize": 15})
        arr = np.empty(n, dtype=dt)
        arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        arr["r"], arr["g"], arr["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    else:
        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            "comment degraf_alarm_cloud_v2 xyzrgb + scene-flow meters camera frame\n"
            f"element vertex {n}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "property float sf_x\n"
            "property float sf_y\n"
            "property float sf_z\n"
            "end_header\n"
        ).encode("ascii")
        dt = np.dtype(
            {
                "names": ["x", "y", "z", "r", "g", "b", "sfx", "sfy", "sfz"],
                "formats": ["<f4", "<f4", "<f4", "u1", "u1", "u1", "<f4", "<f4", "<f4"],
                "offsets": [0, 4, 8, 12, 13, 14, 15, 19, 23],
                "itemsize": 27,
            }
        )
        arr = np.empty(n, dtype=dt)
        arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        arr["r"], arr["g"], arr["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        arr["sfx"], arr["sfy"], arr["sfz"] = sf[:, 0], sf[:, 1], sf[:, 2]
    with path.open("wb") as f:
        f.write(header)
        arr.tofile(f)


def sf_heat_rgb(mag: np.ndarray, max_sf: float) -> np.ndarray:
    n = np.clip(mag / max(max_sf, 1e-6), 0, 1)
    heat = cv2.applyColorMap((n * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO)
    return heat.reshape(-1, 3)[:, ::-1]


def brighten_rgb(rgb: np.ndarray, gamma: float) -> np.ndarray:
    """Lift dark RealSense colors for Unity (gamma < 1 brightens)."""
    if gamma >= 0.999:
        return rgb
    x = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    y = np.power(x, float(gamma))
    return np.clip(y * 255.0, 0, 255).astype(np.uint8)


def rgb_with_motion(rgb: np.ndarray, mag: np.ndarray, moving: np.ndarray, thresh: float, max_sf: float, blend: float):
    """Warm-tint motion. Points inside MAIN/alarm get a strong floor so Unity can see them."""
    out = rgb.astype(np.float32).copy()
    heat = sf_heat_rgb(np.maximum(mag, thresh), max_sf).astype(np.float32)
    if np.any(moving):
        # Floor the mix weight so sparse low-|SF| blobs still read as warm.
        w = np.clip((mag[moving] - thresh) / (max_sf - thresh + 1e-6), 0, 1)[:, None]
        w = np.maximum(w, 0.55) * float(blend)
        w = np.clip(w, 0, 1)
        out[moving] = (1.0 - w) * out[moving] + w * heat[moving]
    return np.clip(out, 0, 255).astype(np.uint8)


def belt_color_mask(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Same green-belt idea as motion_alarm.belt_object_blobs. Returns (belt, band)."""
    h, w = bgr.shape[:2]
    empty = np.zeros((h, w), dtype=bool)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0].astype(np.int16)
    sat, val = hsv[:, :, 1], hsv[:, :, 2]
    rough = (hue >= 35) & (hue <= 90) & (sat >= 40) & (val >= 40)
    row_frac = rough.mean(axis=1)
    rows = np.where(row_frac > 0.25)[0]
    if rows.size == 0:
        return empty, empty
    splits = np.where(np.diff(rows) > 4)[0]
    seg = max(np.split(rows, splits + 1), key=len)
    y0, y1 = int(seg.min()), int(seg.max())
    col_frac = rough[y0 : y1 + 1].mean(axis=0)
    cols = np.where(col_frac > 0.45)[0]
    if cols.size == 0:
        return empty, empty
    col_splits = np.where(np.diff(cols) > 8)[0]
    col_seg = max(np.split(cols, col_splits + 1), key=len)
    x0, x1 = int(col_seg.min()), int(min(col_seg.max(), int(0.82 * w)))
    if x1 <= x0 + 20:
        return empty, empty
    band = np.zeros((h, w), dtype=bool)
    band[y0 : y1 + 1, x0:x1] = True
    hues = hue[band & rough]
    med = int(np.median(hues)) if hues.size else 55
    belt = band & (np.abs(hue - med) <= 10) & (sat >= 30) & (val >= 30)
    return belt, band


def mask_object_scene_flow(
    sf: np.ndarray,
    alarm_mask: np.ndarray,
    blobs: list,
    bgr: np.ndarray,
    mag: np.ndarray,
    z: np.ndarray,
    thresh_m: float,
    max_sf_m: float = 0.08,
) -> np.ndarray:
    """Keep SF only on conveyor objects (alarm foreground). Zero belt/background/outliers."""
    keep = np.zeros(mag.shape, dtype=bool)
    if alarm_mask is not None:
        keep |= alarm_mask.astype(bool)
    belt, band = belt_color_mask(bgr)
    if blobs:
        bx, by, bw, bh, *_ = blobs[0]
        y0, y1 = max(0, by), min(mag.shape[0], by + bh)
        x0, x1 = max(0, bx), min(mag.shape[1], bx + bw)
        box = np.zeros(mag.shape, dtype=bool)
        box[y0:y1, x0:x1] = True
        keep |= box & band & ~belt & (mag >= thresh_m * 0.5)
    keep &= ~belt
    z_mm = (z * 1000.0).astype(np.float32)
    edge = np.hypot(cv2.Sobel(z_mm, cv2.CV_32F, 1, 0, 3), cv2.Sobel(z_mm, cv2.CV_32F, 0, 1, 3)) > 80.0
    keep &= ~edge
    mag3 = np.linalg.norm(sf, axis=2)
    xy = np.hypot(sf[:, :, 0], sf[:, :, 1])
    dz = np.abs(sf[:, :, 2])
    keep &= mag3 <= max_sf_m
    keep &= mag3 >= thresh_m * 0.5
    keep &= ~(dz > np.maximum(0.015, 0.6 * xy))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    keep = cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_OPEN, k).astype(bool)
    out = sf.copy()
    out[~keep] = 0
    return out


def grid_sample_mask(valid: np.ndarray, stride: int, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Uniform pixel-grid subsample (not random). Returns ys, xs."""
    h, w = valid.shape
    stride = max(1, int(stride))
    grid = np.zeros_like(valid, dtype=bool)
    grid[::stride, ::stride] = True
    ys, xs = np.where(valid & grid)
    if ys.size == 0:
        return ys, xs
    if ys.size > max_points:
        # densify less: increase stride until under cap (still grid, not random)
        s = stride
        while ys.size > max_points and s < 32:
            s += 1
            grid = np.zeros_like(valid, dtype=bool)
            grid[::s, ::s] = True
            ys, xs = np.where(valid & grid)
        if ys.size > max_points:
            ys, xs = ys[:max_points], xs[:max_points]
    return ys, xs


def load_timestamps(path: Path) -> dict[int, float]:
    """Map frame_id -> seconds from first row (recording clock, not Unix)."""
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    if not rows:
        return {}
    t0 = int(rows[0]["color_t_ns"])
    out = {}
    for r in rows:
        fid = int(r["frame_id"])
        out[fid] = (int(r["color_t_ns"]) - t0) * 1e-9
    return out


def list_ids(color_dir: Path) -> list[int]:
    ids = []
    for p in color_dir.glob("*.png"):
        if p.name.startswith("._"):
            continue
        try:
            ids.append(int(p.stem))
        except ValueError:
            continue
    return sorted(ids)


def iter_degraf_pairs(seq_kitti: Path, flow_dir: Path, start: int, max_pairs: int):
    """Yield (stem, stamp, bgr0, bgr1, flow, disp0, disp1, fx,fy,cx,cy,baseline) from KITTI+flow."""
    img_dir = seq_kitti / "training" / "image_2"
    stems = sorted(p.name.replace("_10.png", "") for p in img_dir.glob("*_10.png"))
    if start:
        stems = stems[start:]
    if max_pairs > 0:
        stems = stems[:max_pairs]
    for i, stem in enumerate(stems):
        paths = {
            "img0": img_dir / f"{stem}_10.png",
            "img1": img_dir / f"{stem}_11.png",
            "d0": seq_kitti / "training" / "disp_noc_0" / f"{stem}_10.png",
            "d1": seq_kitti / "training" / "disp_noc_1" / f"{stem}_10.png",
            "flow": flow_dir / f"{stem}_10.png",
            "cal": seq_kitti / "calib" / "training" / "calib_cam_to_cam" / f"{stem}.txt",
        }
        if not all(p.exists() for p in paths.values()):
            print(f"[WARN] skip incomplete pair {stem}")
            continue
        bgr0 = cv2.imread(str(paths["img0"]), cv2.IMREAD_COLOR)
        bgr1 = cv2.imread(str(paths["img1"]), cv2.IMREAD_COLOR)
        disp0 = read_kitti_disp(paths["d0"])
        disp1 = read_kitti_disp(paths["d1"])
        flow, _ = read_kitti_flow(paths["flow"])
        fx, fy, cx, cy, baseline = load_calib(paths["cal"])
        # *_11 of pair n is the same image as *_10 of pair n+1 (chained unique frames).
        src0 = int(stem)
        src1 = src0 + 1
        yield stem, float(i), bgr0, bgr1, flow, disp0, disp1, fx, fy, cx, cy, baseline, src0, src1


def iter_farneback_pairs(src: Path, args):
    """Yield pairs from raw RealSense v0 using Farneback (fallback)."""
    calib = json.loads((src / "calib.json").read_text())
    al = calib["aligned"]
    fx, fy, cx, cy = float(al["fx"]), float(al["fy"]), float(al["cx"]), float(al["cy"])
    baseline = float(al["baseline_m"])
    w, h = int(al["width"]), int(al["height"])
    stamps = load_timestamps(src / "timestamps.csv")
    ids = list_ids(src / "color")
    if not ids:
        raise SystemExit(f"no color frames in {src}")
    starts = list(range(args.start, len(ids), args.step))
    n = 0
    for sidx in starts:
        if n >= args.max_pairs:
            break
        i0 = ids[sidx]
        j = sidx + args.pair_stride
        if j >= len(ids):
            break
        i1 = ids[j]
        c0 = src / "color" / f"{i0:06d}.png"
        c1 = src / "color" / f"{i1:06d}.png"
        d0 = src / "depth" / f"{i0:06d}.png"
        d1 = src / "depth" / f"{i1:06d}.png"
        if not all(p.exists() for p in (c0, c1, d0, d1)):
            continue
        bgr0 = cv2.imread(str(c0), cv2.IMREAD_COLOR)
        bgr1 = cv2.imread(str(c1), cv2.IMREAD_COLOR)
        depth0 = cv2.imread(str(d0), cv2.IMREAD_UNCHANGED)
        depth1 = cv2.imread(str(d1), cv2.IMREAD_UNCHANGED)
        if bgr0 is None or depth0 is None or depth0.shape != (h, w):
            continue
        disp0 = depth_mm_to_disp(depth0, fx, baseline)
        disp1 = depth_mm_to_disp(depth1, fx, baseline)
        flow = farneback_flow(bgr0, bgr1, args.of_scale)
        stamp = float(stamps.get(i0, n))
        yield f"{i0:06d}", stamp, bgr0, bgr1, flow, disp0, disp1, fx, fy, cx, cy, baseline, i0, i1
        n += 1


def main() -> int:
    args = parse_args()
    out = Path(args.out)
    cloud_dir = out / "clouds"
    cloud_dir.mkdir(parents=True, exist_ok=True)

    use_degraf = bool(args.seq_kitti and args.flow_dir)
    use_src = bool(args.src)
    if use_degraf == use_src:
        raise SystemExit("Provide either (--seq-kitti AND --flow-dir) OR --src, not both/neither.")

    if use_degraf:
        seq_kitti = Path(args.seq_kitti)
        flow_dir = Path(args.flow_dir)
        source_name = f"{seq_kitti.name}+{flow_dir.name}"
        flow_label = "Degraf/InterpoNet flow PNG + scene-flow magnitude"
        pair_iter = iter_degraf_pairs(seq_kitti, flow_dir, args.start, args.max_pairs)
        # Replay-style alarm: ignore_belt default on for belt demos when Degraf.
        live_mode = False
    else:
        src = Path(args.src)
        source_name = src.name
        flow_label = "Farneback + scene-flow magnitude (fallback; not Degraf/TRT)"
        pair_iter = iter_farneback_pairs(src, args)
        live_mode = True

    cfg = AlarmConfig(
        sf_thresh_m=args.sf_thresh_m,
        min_blob_px=args.min_blob_px,
        sticky_frames=args.sticky_frames,
        release_frames=args.release_frames,
        live_mode=live_mode,
        ignore_belt=bool(args.ignore_belt),
    )
    sticky = StickyAlarm(n=args.sticky_frames, release=args.release_frames)

    rows = []
    checkpoints = []
    sf_stat_rows = []
    sf_object_checks = []
    exported = 0
    fx = fy = cx = cy = baseline = 0.0
    w = h = 0
    flow_flipped = False

    for stem, stamp, bgr0, bgr1, flow, disp0, disp1, fx, fy, cx, cy, baseline, src0, src1 in pair_iter:
        h, w = bgr0.shape[:2]
        # Alarm/IDLE/MOVING stay on the original |SF| field (status must not change).
        sf_raw, _ = compute_scene_flow(flow, disp0, disp1, fx, fy, cx, cy, baseline)
        mag_sf = np.linalg.norm(sf_raw, axis=2)
        if use_degraf:
            # InterpoNet KITTI PNG on this dump is backward vs image_2 _10→_11
            # (object u<0 in pixels, PNG u>0). Ply vectors use the forward field.
            sf, _ = compute_scene_flow((-flow).astype(np.float32), disp0, disp1, fx, fy, cx, cy, baseline)
            flow_flipped = True
        else:
            sf = sf_raw
        Z = depth_from_disp(disp0, fx, baseline)
        uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        X = (uu - cx) * Z / fx
        Y = (vv - cy) * Z / fy

        if use_degraf:
            mag = mag_sf
        else:
            flow_mag_px = np.linalg.norm(flow, axis=2)
            z_fill = np.where(Z > 0.15, Z, 0.45)
            mag_flow = flow_mag_px * z_fill / max(fx, 1.0)
            mag_flow = np.where(flow_mag_px >= 2.0, mag_flow, 0.0)
            mag = np.maximum(mag_sf, mag_flow)

        alarm = run_alarm(bgr0, bgr1, mag, Z, Y, disp0, cfg, sticky)

        valid = (Z >= args.min_depth_m) & (Z <= args.max_depth_m) & (disp0 > 1.0)
        ys, xs = grid_sample_mask(valid, args.pixel_stride, args.max_points)
        if ys.size < 500:
            print(f"[WARN] {stem}: few valid points {ys.size}")
            continue

        xyz = np.stack([X[ys, xs], Y[ys, xs], Z[ys, xs]], axis=1)
        rgb = brighten_rgb(bgr0[ys, xs, ::-1].copy(), args.brighten_gamma)
        mags = mag[ys, xs]
        moving = alarm.alarm_mask[ys, xs].copy()
        if alarm.blobs:
            bx, by, bw, bh, _, _ = alarm.blobs[0]
            moving = moving | ((xs >= bx) & (xs < bx + bw) & (ys >= by) & (ys < by + bh))
        demo_rgb = rgb_with_motion(rgb, mags, moving, args.sf_thresh_m, args.sf_max_m, args.blend)
        n_warm = int(moving.sum())
        sf_obj = mask_object_scene_flow(
            sf, alarm.alarm_mask, alarm.blobs, bgr0, mag, Z, args.sf_thresh_m, max_sf_m=0.08
        )
        sf_pts = sf_obj[ys, xs].astype(np.float32)
        mag_keep = np.linalg.norm(sf_pts, axis=1)
        strong = mag_keep >= 0.02
        n_strong = int(strong.sum())
        if n_strong:
            mean_sf = sf_pts[strong].mean(axis=0) * 1000.0
        else:
            mean_sf = np.zeros(3, np.float32)

        pair_id = exported + 1
        ply_name = f"{pair_id:04d}.ply"
        write_ply_binary(cloud_dir / ply_name, xyz, demo_rgb, sf_pts)

        blob = alarm.blobs[0] if alarm.blobs else (0, 0, 0, 0, 0, 0.0)
        bx, by, bw, bh, barea, bsf = blob
        rows.append(
            {
                "id": pair_id,
                "stamp": f"{stamp:.6f}",
                "src_frame0": src0,
                "src_frame1": src1,
                "status": alarm.status,
                "n_blobs": len(alarm.blobs),
                "raw_pct": f"{alarm.raw_pct:.2f}",
                "clean_pct": f"{alarm.clean_pct:.2f}",
                "blob_x": int(bx),
                "blob_y": int(by),
                "blob_w": int(bw),
                "blob_h": int(bh),
                "blob_area": int(barea),
                "blob_sf_mm": f"{float(bsf):.1f}",
                "n_points": int(xyz.shape[0]),
                "ply": f"clouds/{ply_name}",
            }
        )
        sf_stat_rows.append(
            {
                "id": pair_id,
                "status": alarm.status,
                "n_sf_ge_20mm": n_strong,
                "mean_sfx_mm": f"{float(mean_sf[0]):.1f}",
                "mean_sfy_mm": f"{float(mean_sf[1]):.1f}",
                "mean_sfz_mm": f"{float(mean_sf[2]):.1f}",
            }
        )
        if alarm.status == "MOVING" and n_strong >= 200 and not sf_object_checks:
            strong_idx = np.where(mag_keep >= 0.02)[0]
            mags = mag_keep[strong_idx]
            targets = (0.030, 0.038, 0.021)
            used = set()
            for tag, tgt in zip("ABC", targets):
                order = np.argsort(np.abs(mags - tgt))
                j = int(strong_idx[order[0]])
                for cand in order:
                    jj = int(strong_idx[cand])
                    if jj not in used:
                        j = jj
                        break
                used.add(j)
                s = sf_pts[j]
                sf_object_checks.append(
                    (
                        tag,
                        float(s[0]),
                        float(s[1]),
                        float(s[2]),
                        float(np.linalg.norm(s) * 1000.0),
                    )
                )

        if exported == 0:
            grid = [
                (u, v, float(Z[v, u]))
                for v in range(200, min(h, 650), 20)
                for u in range(200, min(w, 1100), 20)
                if valid[v, u]
            ]

            def pick(umin, umax, vmin, vmax):
                cands = [p for p in grid if umin <= p[0] <= umax and vmin <= p[1] <= vmax]
                if not cands:
                    return None
                cands.sort(key=lambda p: abs(p[2] - 0.45))
                return cands[0]

            for tag, sel in (
                ("A", pick(500, 700, 350, 560)),
                ("B", pick(750, 950, 350, 560)),
                ("C", pick(250, 450, 300, 520)),
            ):
                if sel is None:
                    continue
                u, v, z = sel
                x = (u - cx) * z / fx
                y = (v - cy) * z / fy
                depth_mm = int(round(z * 1000.0))
                checkpoints.append(
                    {
                        "tag": tag,
                        "u": int(u),
                        "v": int(v),
                        "cam_xyz": (float(x), float(y), float(z)),
                        "unity_xyz": (float(x), float(-y), float(z)),
                        "depth_mm": depth_mm,
                    }
                )

        print(
            f"[OK] id={pair_id} {stem} {alarm.status} "
            f"points={xyz.shape[0]} warm={n_warm} sf>=20mm={n_strong} blobs={len(alarm.blobs)} "
            f"z[{xyz[:, 2].min():.3f},{xyz[:, 2].max():.3f}]"
        )
        exported += 1

    if not rows:
        raise SystemExit("no pairs exported")

    fields = [
        "id", "stamp", "src_frame0", "src_frame1", "status", "n_blobs",
        "raw_pct", "clean_pct", "blob_x", "blob_y", "blob_w", "blob_h",
        "blob_area", "blob_sf_mm", "n_points", "ply",
    ]
    with (out / "frames.csv").open("w", encoding="utf-8", newline="") as f:
        wri = csv.DictWriter(f, fieldnames=fields)
        wri.writeheader()
        wri.writerows(rows)
    with (out / "sf_stats.csv").open("w", encoding="utf-8", newline="") as f:
        wri = csv.DictWriter(
            f, fieldnames=["id", "status", "n_sf_ge_20mm", "mean_sfx_mm", "mean_sfy_mm", "mean_sfz_mm"]
        )
        wri.writeheader()
        wri.writerows(sf_stat_rows)

    n_move = sum(1 for r in rows if r["status"] == "MOVING")
    n_idle = sum(1 for r in rows if r["status"] == "IDLE")
    dur = float(rows[-1]["stamp"]) - float(rows[0]["stamp"])
    meta_lines = [
        "degraf_alarm_cloud_v1",
        f"source: {source_name}",
        f"flow: {flow_label}",
        f"pairs: {len(rows)}  MOVING={n_move} IDLE={n_idle}",
        f"stamp span seconds: {dur:.3f}",
        f"camera: fx={fx:.3f} fy={fy:.3f} cx={cx:.3f} cy={cy:.3f} baseline_m={baseline:.3f} size={w}x{h}",
        "frame: RealSense aligned color camera; x right, y down, z forward; meters",
        "ply: binary_little_endian XYZRGB + sf_x sf_y sf_z float32 meters; 27 bytes/vertex packed; camera frame",
        "scene flow Unity: usx=sf_x  usy=-sf_y  usz=sf_z  (same flip as position)",
        f"status: IDLE|MOVING from motion_alarm ({flow_label})",
        f"depth range m: [{args.min_depth_m:.3f}, {args.max_depth_m:.3f}]",
        f"sample: pixel grid stride={args.pixel_stride} (not random), max_points={args.max_points}",
        f"color: export gamma={args.brighten_gamma} (gamma<1 brightens for Unity)",
        f"motion tint: blend={args.blend} sf_max_m={args.sf_max_m} + MAIN-box fill; ignore_belt={bool(args.ignore_belt)}",
        f"alarm hold: sticky_frames={args.sticky_frames} release_frames={args.release_frames} (keep MOVING across brief misses)",
        "sf_mask: motion_alarm foreground (belt removed), |SF|>80mm dropped, |dZ|>max(15mm,0.6*|XY|) dropped, depth-edge sobel>80mm dropped",
        (
            "sf_sign: ply SF from negated InterpoNet PNG (forward _10→_11); "
            f"flipped={str(flow_flipped).lower()}; alarm |SF| uses unflipped PNG so IDLE/MOVING unchanged"
        ),
        "src_frame0/src_frame1: KITTI unique-frame index of image_2 *_10 and *_11; *_11 of n == *_10 of n+1",
        "pair_dt: 1 unique source frame between _10 and _11 (v0_to_kitti chain; typically stride=4 grabs ≈0.13s at 30Hz). playback stamp += 1s per pair",
        "do not treat camera y as up; Unity converts uy = -y",
    ]
    for tag, sx, sy, sz, mag_mm in sf_object_checks:
        meta_lines.append(
            f"sf-check {tag}: cam=({sx:.6f},{sy:.6f},{sz:.6f}) unity=({sx:.6f},{-sy:.6f},{sz:.6f}) |SF|={mag_mm:.1f}mm"
        )
    for cp in checkpoints:
        cx_, cy_, cz_ = cp["cam_xyz"]
        ux, uy, uz = cp["unity_xyz"]
        meta_lines.append(
            f"check {cp['tag']}: u={cp['u']} v={cp['v']} depth_mm={cp['depth_mm']} "
            f"cam=({cx_:.6f},{cy_:.6f},{cz_:.6f}) unity=({ux:.6f},{uy:.6f},{uz:.6f})"
        )
    (out / "meta.txt").write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

    if checkpoints:
        with (out / "checkpoints.csv").open("w", encoding="utf-8", newline="") as f:
            wri = csv.writer(f)
            wri.writerow(["tag", "u", "v", "depth_mm", "cam_x", "cam_y", "cam_z", "unity_x", "unity_y", "unity_z"])
            for cp in checkpoints:
                wri.writerow(
                    [
                        cp["tag"], cp["u"], cp["v"], cp["depth_mm"],
                        f"{cp['cam_xyz'][0]:.6f}", f"{cp['cam_xyz'][1]:.6f}", f"{cp['cam_xyz'][2]:.6f}",
                        f"{cp['unity_xyz'][0]:.6f}", f"{cp['unity_xyz'][1]:.6f}", f"{cp['unity_xyz'][2]:.6f}",
                    ]
                )

    print(f"[OK] package -> {out}  frames.csv + {len(rows)} ply  MOVING={n_move} IDLE={n_idle}  ({flow_label})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
