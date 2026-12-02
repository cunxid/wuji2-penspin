#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Calibrate the wrist-tag-to-palm transform from the camera's depth stream.

Aligning the rendered hand to the camera image by eye leaves depth along the
viewing ray unresolved; three such calibrations on this rig were each tens of
millimetres off once the camera moved. This measures instead: capture aligned
depth + colour, segment the (dark-gloved) hand in the wrist-tag frame, pose the
hand model at the joint angles read from the real hand, and fit the model's
visible surface to the measured surface with ICP. The result is written to
config/tag_frame.yaml (TAG_IN_PALM), which the policy runtime and the overlay
load on their next start.

Needs a depth-capable RealSense (D405/D435), the wrist AprilTag and the whole
hand in view, the hand powered and still, and the camera free:

    uv run scripts/calibrate_tag_frame_depth.py

Rig assumptions, all overridable: the hand wears a dark glove on a lighter
background, and extends along the tag's +Y axis.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import warnings

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib.math_utils import matrix_from_quat, quat_from_matrix  # noqa: E402
from lib.tag_frame import (  # noqa: E402
    TAG_FRAME_CONFIG,
    palm_in_tag,
    save_tag_calibration,
)
from pen_world_observer import _detect_world_tag  # noqa: E402

PALM_BODY = "right_palm_link"


def read_finger_joints(serial: str | None) -> np.ndarray:
    """Joint angles of the real hand (read-only; motors are not enabled)."""
    from lib.hand2_adapter import Hand2Compat
    hand = Hand2Compat(serial_number=serial)
    try:
        return np.asarray(hand.read_joint_actual_position(), dtype=np.float64).reshape(-1)
    finally:
        hand.close()


def capture(frames: int):
    """Median aligned depth (m), min-channel gray, intrinsics and the tag pose."""
    import pyrealsense2 as rs
    width, height = 848, 480
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, 30)
    profile = pipe.start(cfg)
    try:
        device = profile.get_device()
        sensor = next(s for s in device.query_sensors()
                      if any(p.stream_name() == "Color" for p in s.get_stream_profiles()))
        # Stereo depth needs a well-exposed image; the observer's short fixed
        # exposure is for freezing motion, not for matching dark fabric.
        sensor.set_option(rs.option.enable_auto_exposure, 1)
        scale = device.first_depth_sensor().get_depth_scale()
        align = rs.align(rs.stream.color)
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        K = np.array([[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]])
        dist = np.array(list(intr.coeffs)[:5], dtype=np.float64)
        for _ in range(45):
            pipe.wait_for_frames(2000)
        depths, grays, tags = [], [], []
        for _ in range(frames):
            frameset = align.process(pipe.wait_for_frames(2000))
            color, depth = frameset.get_color_frame(), frameset.get_depth_frame()
            if not color or not depth:
                continue
            bgr = np.asanyarray(color.get_data())
            gray = np.ascontiguousarray(
                np.minimum(np.minimum(bgr[:, :, 0], bgr[:, :, 1]), bgr[:, :, 2]))
            depths.append(np.asanyarray(depth.get_data()).astype(np.float32) * scale)
            grays.append(gray)
            tag = _detect_world_tag(gray, K, dist)
            if tag is not None:
                tags.append(tag)
    finally:
        pipe.stop()
    if len(tags) < max(5, frames // 4):
        raise RuntimeError(f"wrist tag seen in only {len(tags)}/{frames} frames; "
                           "bring it fully into view")
    stack = np.stack(depths)
    seen = stack > 0
    # Per-pixel median of the valid samples (robust to flying pixels); pixels
    # valid in under a quarter of the frames are dropped as noise.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        median = np.nanmedian(np.where(seen, stack, np.nan), axis=0)
    depth = np.where(seen.sum(axis=0) >= max(3, frames // 4), np.nan_to_num(median), 0.0)
    rot = np.mean([t[0] for t in tags], axis=0)
    u, _, vt = np.linalg.svd(rot)
    return (depth.astype(np.float64), np.median(np.stack(grays), axis=0).astype(np.uint8),
            K, dist, u @ vt, np.median([t[1] for t in tags], axis=0))


def tag_frame_points(depth, K, dist, R_wc, t_wc):
    """Back-project every pixel into the wrist-tag frame, (H, W, 3)."""
    height, width = depth.shape
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    rays = cv2.undistortPoints(
        np.stack([u, v], -1).reshape(-1, 1, 2).astype(np.float64), K, dist).reshape(height, width, 2)
    cam = np.dstack([rays[..., 0] * depth, rays[..., 1] * depth, depth])
    return (cam - t_wc) @ R_wc


def segment_hand(points, depth, gray, args):
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    gate = ((gray < args.dark_threshold) & (depth > 0)
            & (y > args.y_range[0]) & (y < args.y_range[1])
            & (np.abs(x) < args.x_half) & (z > args.z_range[0]) & (z < args.z_range[1]))
    gate = cv2.morphologyEx(gate.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(gate, connectivity=8)
    if count < 2:
        raise RuntimeError("no dark region found in front of the tag; check the "
                           "glove/lighting or pass --dark-threshold / the range options")
    mask = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if mask.sum() < 3000:
        raise RuntimeError(f"hand segment is only {int(mask.sum())} px; is the hand in view?")
    return mask


class HandModel:
    """Renders the hand model's visible surface from the real camera."""

    def __init__(self, finger_qpos, K, shape, R_wc, t_wc):
        import mujoco
        from runtime.scene import build
        self.mujoco = mujoco
        self.height, self.width = shape
        self.focal = float(K[1, 1])
        scene = build(jmode="neg90")
        self.model, self.data = scene.model, scene.data
        self.data.qpos[scene.finger_qposadr] = finger_qpos
        for joint in range(self.model.njnt):          # park the pen out of view
            if self.model.jnt_type[joint] == int(mujoco.mjtJoint.mjJNT_FREE):
                adr = int(self.model.jnt_qposadr[joint])
                self.data.qpos[adr:adr + 3] = [0.0, 0.0, -50.0]
        mujoco.mj_forward(self.model, self.data)
        palm = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, PALM_BODY)
        self.R_sp = self.data.xmat[palm].reshape(3, 3).copy()
        self.p_sp = self.data.xpos[palm].copy()
        self.hand_geoms = np.array([
            g for g in range(self.model.ngeom)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                  self.model.geom_bodyid[g]) or "").startswith("right_")])
        self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, self.width)
        self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, self.height)
        self.renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        self.camera = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "side")
        self.R_cw, self.t_cw = R_wc.T, -R_wc.T @ t_wc           # tag <- camera
        self.u, self.v = np.meshgrid(np.arange(self.width), np.arange(self.height))

    def visible(self, R_tp, p_tp):
        """(points in the palm frame, image mask) for a palm pose in the tag frame."""
        mujoco = self.mujoco
        R_pt, p_pt = R_tp.T, -R_tp.T @ p_tp
        # camera in scene = scene<-palm o palm<-tag o tag<-camera
        rot = self.R_sp @ R_pt @ self.R_cw
        pos = self.R_sp @ (R_pt @ self.t_cw + p_pt) + self.p_sp
        self.model.cam_pos[self.camera] = pos
        # OpenCV camera looks along +Z with +Y down; MuJoCo's along -Z, +Y up.
        self.model.cam_quat[self.camera] = quat_from_matrix(rot @ np.diag([1.0, -1.0, -1.0]))
        self.model.cam_fovy[self.camera] = math.degrees(
            2.0 * math.atan2(self.height / 2.0, self.focal))
        mujoco.mj_forward(self.model, self.data)
        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(self.data, camera="side")
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera="side")
        seg = self.renderer.render().copy()
        self.renderer.disable_segmentation_rendering()
        mask = ((seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
                & np.isin(seg[..., 0], self.hand_geoms) & (depth > 0.05) & (depth < 2.0))
        z = depth[mask]
        cam = np.stack([(self.u[mask] - (self.width - 1) / 2) / self.focal * z,
                        (self.v[mask] - (self.height - 1) / 2) / self.focal * z, z], axis=1)
        return (cam @ rot.T + pos - self.p_sp) @ self.R_sp, mask


def _nearest(a, b):
    d2 = (a * a).sum(1)[:, None] - 2.0 * a @ b.T + (b * b).sum(1)[None]
    index = d2.argmin(1)
    return index, np.sqrt(np.maximum(d2[np.arange(len(a)), index], 0.0))


def _rigid_fit(src, dst):
    c_src, c_dst = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((src - c_src).T @ (dst - c_dst))
    rot = vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    return rot, c_dst - rot @ c_src


def fit(model: HandModel, data, R, p, rounds: int):
    """Symmetric trimmed ICP, re-rendering the visible surface each round."""
    rng = np.random.default_rng(0)
    data = data[rng.choice(len(data), min(6000, len(data)), replace=False)]
    forward = backward = np.array([np.inf])
    for round_index in range(rounds):
        surface, _ = model.visible(R, p)
        if len(surface) < 500:
            raise RuntimeError("the hand model is not visible from the camera at the "
                               "current calibration; align it roughly first")
        surface = surface[rng.choice(len(surface), min(3500, len(surface)), replace=False)]
        # Wide capture radius first (the prior can be centimetres off), tight last.
        limit = max(0.045 - 0.006 * round_index, 0.010)
        for _ in range(12):
            moved = surface @ R.T + p
            near_data, d_fwd = _nearest(moved, data)
            near_model, d_bwd = _nearest(data, moved)
            keep_f, keep_b = d_fwd < limit, d_bwd < limit
            src = np.concatenate([surface[keep_f], surface[near_model[keep_b]]])
            dst = np.concatenate([data[near_data[keep_f]], data[keep_b]])
            if len(src) < 200:
                raise RuntimeError("too few model/depth correspondences; the prior "
                                   "calibration is too far from the truth")
            R, p = _rigid_fit(src, dst)
        moved = surface @ R.T + p
        _, forward = _nearest(moved, data)
        _, backward = _nearest(data, moved)
    return R, p, float(np.median(forward)), float(np.median(backward))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hand-sn", help="hand serial; otherwise the only hand on the bus")
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--dark-threshold", type=int, default=60,
                    help="gray level below which a pixel counts as glove (default 60)")
    ap.add_argument("--y-range", type=float, nargs=2, default=(0.035, 0.30),
                    help="hand extent along the tag's +Y, metres")
    ap.add_argument("--x-half", type=float, default=0.15)
    ap.add_argument("--z-range", type=float, nargs=2, default=(-0.045, 0.08))
    ap.add_argument("--max-residual-mm", type=float, default=8.0,
                    help="refuse to write when the depth-to-model median exceeds this")
    ap.add_argument("--image", default=os.path.join(os.path.dirname(TAG_FRAME_CONFIG),
                                                    "tag_frame_fit.jpg"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    finger_qpos = read_finger_joints(args.hand_sn)
    print(f"[tagcal] finger joints read ({len(finger_qpos)} values)")
    depth, gray, K, dist, R_wc, t_wc = capture(args.frames)
    points = tag_frame_points(depth, K, dist, R_wc, t_wc)
    hand_mask = segment_hand(points, depth, gray, args)
    print(f"[tagcal] hand segment: {int(hand_mask.sum())} px with depth")

    model = HandModel(finger_qpos, K, gray.shape, R_wc, t_wc)
    p0, q0 = palm_in_tag()
    R, p, fwd, bwd = fit(model, points[hand_mask], matrix_from_quat(q0), p0.copy(), args.rounds)
    quat = quat_from_matrix(R)
    delta = matrix_from_quat(q0).T @ R
    turn = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(delta) - 1.0) / 2.0))))
    print(f"[tagcal] palm in tag: pos {np.round(p * 1000, 1).tolist()} mm, "
          f"quat {np.round(quat, 4).tolist()}")
    print(f"[tagcal] change vs previous: {np.round((p - p0) * 1000, 1).tolist()} mm, {turn:.1f} deg")
    print(f"[tagcal] surface residual: depth->model {bwd * 1000:.1f} mm, "
          f"model->depth {fwd * 1000:.1f} mm (median)")

    _, mask = model.visible(R, p)
    shift = np.float32([[1, 0, K[0, 2] - gray.shape[1] / 2], [0, 1, K[1, 2] - gray.shape[0] / 2]])
    mask = cv2.warpAffine(mask.astype(np.uint8), shift, gray.shape[::-1]) > 0
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    vis[mask] = (0.55 * vis[mask] + 0.45 * np.array([255, 120, 200])).astype(np.uint8)
    for outline, colour in ((mask, (0, 255, 255)), (hand_mask, (0, 0, 255))):
        contours, _ = cv2.findContours(outline.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, colour, 1)
    cv2.imwrite(args.image, vis)
    print(f"[tagcal] fit image: {args.image} (yellow = model, red = measured hand)")

    if bwd * 1000.0 > args.max_residual_mm:
        print(f"[tagcal] NOT written: residual {bwd * 1000:.1f} mm exceeds "
              f"{args.max_residual_mm:g} mm. Check the fit image.")
        return 3
    if args.dry_run:
        print("[tagcal] dry run: nothing written")
        return 0
    print(f"[tagcal] TAGCAL_OK written to {save_tag_calibration(p, quat)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
