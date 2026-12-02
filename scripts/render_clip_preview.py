#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Render a motion clip's reference trajectory to a small MP4 preview.

Plays the clip's reference finger joints and reference pen pose through the
deploy scene (no physics — pure kinematic playback of what the policy will be
asked to track) so the operator can see what a group/clip selection means
before running it.

    uv run scripts/render_clip_preview.py \
        --clip <clip.npz> --out previews/01_single_axis__clip_001.mp4
"""
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--stride", type=int, default=2,
                    help="render every Nth frame (clip is 50 Hz; 2 -> 25 fps)")
    args = ap.parse_args()

    import mujoco
    from runtime.scene import build

    from lib.math_utils import matrix_from_quat, normalize_quat, quat_mul
    from lib.motion_clip import load_motion_clip

    scene = build(jmode="neg90")
    model, data = scene.model, scene.data
    clip = load_motion_clip(args.clip)
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, args.width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, args.height)

    free = [j for j in range(model.njnt)
            if model.jnt_type[j] == int(mujoco.mjtJoint.mjJNT_FREE)][0]
    adr = int(model.jnt_qposadr[free])
    R_sp = matrix_from_quat(scene.palm_quat)

    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [-0.06, 0.0, -0.02]
    cam.distance = 0.42
    cam.azimuth = 150
    cam.elevation = -30

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp.mp4"
    fps = 50.0 / args.stride
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                         (args.width, args.height))
    n = clip.reference_qpos.shape[0]
    name = os.path.basename(args.clip)
    for i in range(0, n, args.stride):
        data.qpos[scene.finger_qposadr] = clip.reference_qpos[i]
        obj = np.asarray(clip.object_pose_local[i], dtype=np.float64)
        data.qpos[adr:adr + 3] = scene.palm_pos + R_sp @ obj[:3]
        data.qpos[adr + 3:adr + 7] = normalize_quat(
            quat_mul(scene.palm_quat, obj[3:7]))
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        img = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
        cv2.putText(img, f"{name}  frame {i}/{n}  ({n / 50.0:.1f} s @ 50 Hz)",
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(img, "reference trajectory (kinematic playback)",
                    (8, args.height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (0, 255, 255), 1)
        vw.write(img)
    vw.release()
    # cv2 can only write mp4v here, which browsers will not decode (black
    # <video>). Transcode to H.264 with imageio_ffmpeg's bundled ffmpeg; keep
    # mp4v only if that binary is missing.
    import subprocess
    try:
        import imageio_ffmpeg
        ff = [imageio_ffmpeg.get_ffmpeg_exe()]
    except Exception:
        ff = []
    if ff:
        h264 = tmp + ".h264.mp4"
        r = subprocess.run([ff[0], "-y", "-loglevel", "error", "-i", tmp,
                            "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", "-crf", "26", h264],
                           capture_output=True)
        if r.returncode == 0:
            os.replace(h264, tmp)
    os.replace(tmp, args.out)
    print(f"[preview] {args.out} ({n // args.stride} frames @ {fps:.0f} fps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
