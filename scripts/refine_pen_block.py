#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Measure the bottom end block's true mounting as a 6-DoF layout correction.

Two estimators run on the same frames: one sees only the top block's tags, one
only the bottom block's. Each returns a pen pose implied by its block; if the
layout were exact they would agree. Their per-frame relative transform
C = P_top^-1 o P_bottom IS the bottom block's residual mounting error in the
pen frame. A robust average of C over diverse views is applied to the bottom
block's corners and written back to the calibrated layout.

Hold the pen with BOTH ends visible and slowly rotate it while this runs.

Run from the repo root with the observer STOPPED:
    uv run scripts/refine_pen_block.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.camera_config import (  # noqa: E402
    get_camera_matrix,
    get_dist_coeffs,
    load_camera_config,
)
from lib.math_utils import (  # noqa: E402
    matrix_from_quat,
    normalize_quat,
    quat_from_matrix,
)
from lib.pen_pose import PenPoseEstimator, PenTagLayout  # noqa: E402
from pen_world_observer import _realsense_source  # noqa: E402

BOTTOM_IDS = {str(i) for i in range(9)}       # box A_bottom
TOP_IDS = {str(i) for i in range(9, 18)}      # box A_top


def _filtered_layout(src_path: str, keep: set, out_path: str) -> str:
    """Keep one block's tags, re-indexed 0..N-1 (PenTagLayout requires the
    codebook pattern ids to be contiguous and to match the tag geometry keys).
    Local ids differ from the full layout's, which is fine: the estimators
    built from these return PEN poses, not tag ids."""
    with open(src_path) as f:
        d = json.load(f)
    old_ids = sorted(int(k) for k in keep)
    patterns = {p["id"]: p for p in d["custom_dictionary"]["patterns"]}
    new_patterns, new_tags = [], {}
    for new_id, old_id in enumerate(old_ids):
        p = dict(patterns[old_id])
        p["id"] = new_id
        new_patterns.append(p)
        new_tags[str(new_id)] = d["tags"][str(old_id)]
    d["custom_dictionary"]["patterns"] = new_patterns
    d["tags"] = new_tags
    with open(out_path, "w") as f:
        json.dump(d, f)
    return out_path


def _se3(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = R
    m[:3, 3] = np.asarray(t).reshape(3)
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default=os.path.join("config", "pen_tags_calibrated.json"))
    ap.add_argument("--camera-config", default=os.path.join("config", "camera_realsense.yaml"))
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--timeout-s", type=float, default=300.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = load_camera_config(args.camera_config)
    frames = _realsense_source(cfg)
    K, dist = get_camera_matrix(cfg), get_dist_coeffs(cfg)
    top = PenPoseEstimator(K, dist, layout=PenTagLayout(
        _filtered_layout(args.layout, TOP_IDS, "/tmp/pen_top.json")), min_tags=2)
    bot = PenPoseEstimator(K, dist, layout=PenTagLayout(
        _filtered_layout(args.layout, BOTTOM_IDS, "/tmp/pen_bot.json")), min_tags=2)

    corrections = []
    kept_meta = []
    last_q = None
    t0 = time.monotonic()
    print(f"[refine] rotate the pen slowly with BOTH ends visible; "
          f"collecting {args.frames} paired solves", flush=True)
    for gray, _ in frames:
        if time.monotonic() - t0 > args.timeout_s:
            break
        p1 = top.estimate(gray)
        p2 = bot.estimate(gray)
        if p1 is None or p2 is None:
            continue
        # A coplanar (single-face) solve carries the IPPE mirror twin — one
        # flipped sample is a ~180 deg outlier. Only pair unambiguous solves.
        if getattr(p1, "coplanar", False) or getattr(p2, "coplanar", False):
            continue
        # Diversity gate: a static pen repeats one twin branch; rotation
        # between kept frames averages the branch bias away.
        q1 = np.asarray(p1.quat)
        if last_q is not None and abs(float(np.dot(q1, last_q))) > 0.9998:
            continue
        last_q = q1
        T1 = _se3(matrix_from_quat(p1.quat), p1.pos)
        T2 = _se3(matrix_from_quat(p2.quat), p2.pos)
        C = np.linalg.inv(T1) @ T2
        corrections.append(C)
        ang = np.degrees(np.arccos(np.clip((np.trace(C[:3, :3]) - 1) / 2, -1, 1)))
        kept_meta.append((float(np.linalg.norm(C[:3, 3])) * 1000.0, float(ang)))
        print(f"[refine] {len(corrections)}/{args.frames}: block offset "
              f"{kept_meta[-1][0]:.1f} mm / {kept_meta[-1][1]:.2f} deg", flush=True)
        if len(corrections) >= args.frames:
            break
    frames.close()

    if len(corrections) < 12:
        print(f"[refine] only {len(corrections)} paired solves — need 12+. "
              "Keep both pen ends toward the camera and rotate more slowly.")
        return 2

    # Robust average: median translation; quaternion mean after outlier cut.
    ts = np.array([c[:3, 3] for c in corrections])
    qs = np.array([quat_from_matrix(c[:3, :3]) for c in corrections])
    qs[np.einsum("ij,j->i", qs, qs[0]) < 0] *= -1.0
    t_med = np.median(ts, axis=0)
    q_med = normalize_quat(np.median(qs, axis=0))
    dists = np.linalg.norm(ts - t_med, axis=1)
    qdots = np.abs(np.einsum("ij,j->i", qs, q_med))
    keep = (dists < np.median(dists) + 0.004) & (qdots > np.cos(np.radians(2.0)))
    ts, qs = ts[keep], qs[keep]
    print(f"[refine] inliers {keep.sum()}/{len(keep)}")
    t_fit = ts.mean(axis=0)
    q_fit = normalize_quat(qs.mean(axis=0))
    R_fit = matrix_from_quat(q_fit)
    ang = np.degrees(np.arccos(np.clip((np.trace(R_fit) - 1) / 2, -1, 1)))
    print(f"[refine] bottom-block correction: {np.linalg.norm(t_fit)*1000:.2f} mm "
          f"translation {np.round(t_fit*1000, 2).tolist()} mm, {ang:.3f} deg rotation")

    if np.linalg.norm(t_fit) * 1000 > 15 or ang > 8:
        print("[refine] correction implausibly large — collection was bad; not writing.")
        return 3
    if args.dry_run:
        return 0

    with open(args.layout) as f:
        d = json.load(f)
    for tid in BOTTOM_IDS:
        t = d["tags"][tid]
        c = np.asarray(t["corners_m"])
        t["corners_m"] = (c @ R_fit.T + t_fit).tolist()
        t["center_m"] = (R_fit @ np.asarray(t["center_m"]) + t_fit).tolist()
    d["description"] += (f" | block A_bottom refined 6-DoF from paired solves: "
                         f"{np.linalg.norm(t_fit)*1000:.2f} mm / {ang:.3f} deg "
                         f"({int(keep.sum())} views).")
    backup = args.layout + ".bak"
    os.replace(args.layout, backup)
    tmp = args.layout + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, indent=1)
    os.replace(tmp, args.layout)
    print(f"[refine] written {args.layout} (previous at {backup})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
