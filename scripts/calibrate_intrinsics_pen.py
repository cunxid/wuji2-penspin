#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Calibrate RealSense color intrinsics using the tagged pen as the target.

The pen is a rigid body with 18 precisely-known patterns (pen_tags JSON), so
detections across many hand-held poses give 3D-2D correspondences for
cv2.calibrateCamera — no chessboard needed. Wave the pen through the camera
view at varying distance, tilt and position; frames are kept when the pen has
moved enough from the last kept frame.

Writes the result into the camera YAML (intrinsics + distortion). The observer
prefers YAML intrinsics over device-factory values when fx > 0.

Run from the repo root with the observer STOPPED (the camera must be free):
    uv run scripts/calibrate_intrinsics_pen.py
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.camera_config import load_camera_config  # noqa: E402
from lib.pen_pose import PenPoseEstimator, PenTagLayout  # noqa: E402
from pen_world_observer import _oak_source, _realsense_source  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=("realsense", "oak"), default="realsense")
    ap.add_argument("--camera-config", default=None,
                    help="default: config/camera_<source>.yaml")
    ap.add_argument("--tag-layout",
                    default=os.path.join("config", "pen_tags_top_only.json"),
                    help="reliable-geometry layout (top block); falls back if missing")
    ap.add_argument("--frames", type=int, default=45,
                    help="diverse frames to collect (default 45)")
    ap.add_argument("--min-tags", type=int, default=4,
                    help="min patterns per kept frame (default 4)")
    ap.add_argument("--timeout-s", type=float, default=150.0)
    ap.add_argument("--dry-run", action="store_true",
                    help="calibrate and report, do not write the YAML")
    args = ap.parse_args()

    cfg_default = os.path.join("config", f"camera_{args.source}.yaml")
    cfg = load_camera_config(args.camera_config or cfg_default)
    layout_path = (args.tag_layout if os.path.exists(args.tag_layout)
                   else os.path.join("config", "pen_tags_calibrated.json"))
    layout = PenTagLayout(layout_path if os.path.exists(layout_path) else None)
    if args.source == "oak":
        frames = _oak_source(cfg)       # fills cfg with the device factory values
    else:
        frames = _realsense_source(cfg)
    width = int(cfg["roi"]["width"])
    height = int(cfg["roi"]["height"])
    factory = cfg["intrinsics"].copy()
    # Detection only — pose solving not needed; the estimator's detector is
    # the same one deployment uses.
    est = PenPoseEstimator(
        np.array([[factory["fx"], 0, factory["cx"]],
                  [0, factory["fy"], factory["cy"]], [0, 0, 1]]),
        np.zeros(5), layout=layout, min_tags=2)

    obj_all, img_all = [], []
    last_centroid = None
    last_spread = None
    t0 = time.monotonic()
    print(f"[calib] wave the pen through the view: near/far, left/right, "
          f"tilted; need {args.frames} diverse frames "
          f"(>= {args.min_tags} patterns each)", flush=True)
    for gray, _ in frames:
        if time.monotonic() - t0 > args.timeout_s:
            break
        ids, quads = est.detect(gray)
        if ids is None or len(ids) < args.min_tags:
            continue
        pts = np.concatenate([np.asarray(q).reshape(4, 2) for q in quads])
        centroid = pts.mean(0)
        spread = float(pts.std())
        # Keep only frames where the pen moved or re-scaled meaningfully:
        # near-duplicate views add bias, not information.
        if last_centroid is not None:
            if (np.linalg.norm(centroid - last_centroid) < 60.0
                    and abs(spread - (last_spread or 0.0)) < 12.0):
                continue
        last_centroid, last_spread = centroid, spread
        obj = np.concatenate([layout.corners[int(t)] for t in ids]).astype(np.float32)
        img = pts.astype(np.float32)
        obj_all.append(obj)
        img_all.append(img)
        print(f"[calib] kept frame {len(obj_all)}/{args.frames} "
              f"({len(ids)} patterns)", flush=True)
        if len(obj_all) >= args.frames:
            break
    frames.close()

    if len(obj_all) < 12:
        print(f"[calib] only {len(obj_all)} usable frames — need at least 12. "
              "Wave the pen closer to the camera and vary the pose more.")
        return 2

    np.savez("/tmp/pen_calib_points.npz",
             **{f"obj{i}": o for i, o in enumerate(obj_all)},
             **{f"img{i}": o for i, o in enumerate(img_all)})
    K0 = np.array([[factory["fx"], 0, factory["cx"]],
                   [0, factory["fy"], factory["cy"]], [0, 0, 1]])
    # The pen's patterns are nearly collinear; a free solve lets the optimizer
    # trade principal point against tangential distortion (overfit with a good
    # RMS and a cy 100+ px off). Estimate only what a line-shaped target
    # constrains well: fx, fy, k1, k2.
    rms, K, dist, _, _ = cv2.calibrateCamera(
        obj_all, img_all, (width, height), K0.copy(), np.zeros(5),
        flags=(cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT
               | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3))
    dist = dist.reshape(-1)[:5]
    print(f"\n[calib] {len(obj_all)} views, RMS reprojection {rms:.3f} px")
    print(f"  factory: fx={factory['fx']:.1f} fy={factory['fy']:.1f} "
          f"cx={factory['cx']:.1f} cy={factory['cy']:.1f} dist=0")
    print(f"  solved : fx={K[0,0]:.1f} fy={K[1,1]:.1f} "
          f"cx={K[0,2]:.1f} cy={K[1,2]:.1f} "
          f"dist={[round(float(d), 5) for d in dist]}")
    scale = (K[0, 0] / factory["fx"] + K[1, 1] / factory["fy"]) / 2.0
    print(f"  focal scale vs factory: {scale:.4f} "
          f"({(scale - 1) * 100:+.2f}% -> PnP distances change by this factor)")
    if rms > 2.0:
        print("[calib] RMS above 2 px — collection was poor (motion blur or "
              "too little pose diversity); NOT writing. Re-run and wave slower.")
        return 3
    if args.dry_run:
        return 0

    with open(args.camera_config) as f:
        full = yaml.safe_load(f)
    full["intrinsics"] = {"fx": float(K[0, 0]), "fy": float(K[1, 1]),
                          "cx": float(K[0, 2]), "cy": float(K[1, 2])}
    full["distortion"] = {k: float(v) for k, v in
                          zip(("k1", "k2", "p1", "p2", "k3"), dist, strict=True)}
    tmp = args.camera_config + ".tmp"
    with open(tmp, "w") as f:
        yaml.safe_dump(full, f, sort_keys=False)
    os.replace(tmp, args.camera_config)
    print(f"[calib] written to {args.camera_config}; the observer now prefers "
          "these over device-factory values (set fx: 0.0 to revert)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
