# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Project the pen-spin MuJoCo deploy scene back into the real camera image.

Builds the exact scene the runtime mirrors (hand at its scene mount, the
reference clip's first-frame pen, the tag axis markers), places a MuJoCo
camera at the real camera's pose, and renders a segmentation-masked ghost to
blend over the live frame. The correspondence chain is explicit:

    T_scene<-cam = T_scene<-palm  (compiled scene mount, runtime/scene.py)
                 o T_palm<-tag    (physical calibration, lib/tag_frame.py)
                 o T_tag<-cam     (the observer's fixed world frame)

The scene world is NOT the physical tag frame — the scene mount and the
physical tag calibration differ by design — which is why the chain goes
through the palm. ``T_palm<-tag`` is the piece an improvised tag placement
gets wrong; ``nudge()`` adjusts the palm-in-tag pose live (ghost moves in the
image) and ``save()`` persists its inverse to config/tag_frame.yaml, which the
policy runtime (pen_in_palm) loads on next start.
"""
from __future__ import annotations

import math
import os
import threading

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

from lib.math_utils import matrix_from_quat, normalize_quat, quat_from_matrix, quat_mul
from lib.tag_frame import palm_in_tag, save_tag_calibration


def _rotvec_quat(axis: int, deg: float) -> np.ndarray:
    half = math.radians(deg) / 2.0
    q = np.array([math.cos(half), 0.0, 0.0, 0.0])
    q[1 + axis] = math.sin(half)
    return q


def _se3(pos, quat) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = matrix_from_quat(normalize_quat(np.asarray(quat, dtype=np.float64)))
    m[:3, 3] = np.asarray(pos, dtype=np.float64)
    return m


class MjCameraOverlay:
    """Cached ghost render of the deploy scene from the real camera's pose."""

    def __init__(self, clip_path: str, width: int, height: int, jmode: str = "neg90"):
        import mujoco
        from runtime.scene import build

        from lib.motion_clip import load_motion_clip

        self._mujoco = mujoco
        self.width, self.height = int(width), int(height)
        self.enabled = True
        self.lock = threading.Lock()
        self._dirty = True
        self._last_sig = None
        self._rgb = None
        self._mask = None

        self.scene = build(jmode=jmode)
        model = self.scene.model
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, self.width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, self.height)

        clip = load_motion_clip(clip_path)
        self._clip_qpos0 = np.asarray(clip.reference_qpos[0], dtype=np.float64)
        # Optional measured finger pose: the ghost then shows the hand as it
        # actually is (for checking the calibration) instead of the clip start.
        self._finger_qpos: np.ndarray | None = None
        self._clip_obj0 = np.asarray(clip.object_pose_local[0], dtype=np.float64)

        # Pen free joint: the only free joint in the deploy scene.
        free = [j for j in range(model.njnt)
                if model.jnt_type[j] == int(mujoco.mjtJoint.mjJNT_FREE)]
        if len(free) != 1:
            raise RuntimeError(f"expected one free joint (the pen), found {len(free)}")
        self._pen_qposadr = int(model.jnt_qposadr[free[0]])
        self._floor_geom = int(mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "floor"))
        self._cam_id = int(mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA, "side"))
        if self._cam_id < 0:
            raise RuntimeError("deploy scene has no 'side' camera to repurpose")

        # Live calibration state: palm pose in the PHYSICAL tag frame.
        p, q = palm_in_tag()
        self.palm_pos_tag = p.copy()
        self.palm_quat_tag = q.copy()

        self._apply_scene_pose()
        self.renderer = mujoco.Renderer(model, height=self.height, width=self.width)

    # ----- scene state -----------------------------------------------------

    def _apply_scene_pose(self) -> None:
        """Pose the ghost: clip-start fingers + clip-start pen lifted via the palm."""
        mujoco = self._mujoco
        model, data = self.scene.model, self.scene.data
        data.qpos[self.scene.finger_qposadr] = (
            self._finger_qpos if self._finger_qpos is not None else self._clip_qpos0)
        # Pen: wrist/palm-local -> scene world through the compiled palm pose.
        R_sp = matrix_from_quat(self.scene.palm_quat)
        pos = self.scene.palm_pos + R_sp @ self._clip_obj0[:3]
        quat = quat_mul(self.scene.palm_quat, self._clip_obj0[3:7])
        a = self._pen_qposadr
        data.qpos[a:a + 3] = pos
        data.qpos[a + 3:a + 7] = normalize_quat(quat)
        mujoco.mj_forward(model, data)

    # ----- calibration -----------------------------------------------------

    def nudge(self, dpos=None, drot=None) -> dict:
        """Move the ghost in the TAG frame: dpos metres; drot (axis, degrees)
        rotates the palm about its own origin along a tag-frame axis."""
        with self.lock:
            if dpos is not None:
                self.palm_pos_tag = self.palm_pos_tag + np.asarray(dpos, dtype=np.float64)
            if drot is not None:
                axis, deg = int(drot[0]), float(drot[1])
                self.palm_quat_tag = normalize_quat(
                    quat_mul(_rotvec_quat(axis, deg), self.palm_quat_tag))
            self._dirty = True
            return self.state()

    def set_calibration(self, pos, quat) -> dict:
        """Replace the palm-in-tag pose outright (e.g. from a depth fit)."""
        pos = np.asarray(pos, dtype=np.float64).reshape(3)
        quat = np.asarray(quat, dtype=np.float64).reshape(4)
        if not (np.isfinite(pos).all() and np.isfinite(quat).all()
                and np.linalg.norm(quat) > 1e-6):
            raise ValueError("calibration must be a finite position and non-zero quaternion")
        with self.lock:
            self.palm_pos_tag = pos.copy()
            self.palm_quat_tag = normalize_quat(quat)
            self._dirty = True
            return self.state()

    def set_finger_qpos(self, qpos) -> dict:
        """Pose the ghost's fingers at measured joint angles; None restores
        the clip's start pose."""
        with self.lock:
            if qpos is None:
                self._finger_qpos = None
            else:
                q = np.asarray(qpos, dtype=np.float64).reshape(-1)
                if q.shape != self._clip_qpos0.shape or not np.isfinite(q).all():
                    raise ValueError(f"finger qpos must be {self._clip_qpos0.size} finite values")
                self._finger_qpos = q.copy()
            self._dirty = True
            return self.state()

    def reset_calibration(self) -> dict:
        with self.lock:
            p, q = palm_in_tag()
            self.palm_pos_tag, self.palm_quat_tag = p.copy(), q.copy()
            self._dirty = True
            return self.state()

    def save(self) -> str:
        with self.lock:
            return save_tag_calibration(self.palm_pos_tag, self.palm_quat_tag)

    def state(self) -> dict:
        return {"palm_in_tag_pos": [round(float(v), 6) for v in self.palm_pos_tag],
                "palm_in_tag_quat": [round(float(v), 6) for v in self.palm_quat_tag],
                "enabled": self.enabled,
                "fingers": "measured" if self._finger_qpos is not None else "clip start"}

    # ----- rendering -------------------------------------------------------

    def _camera_in_scene(self, R_cw: np.ndarray, t_cw: np.ndarray) -> np.ndarray:
        """T_scene<-cam via palm: see module docstring."""
        T_sp = _se3(self.scene.palm_pos, self.scene.palm_quat)
        # T_palm<-tag is the inverse of the live palm-in-tag pose.
        R_pt = matrix_from_quat(self.palm_quat_tag).T
        T_pt = np.eye(4)
        T_pt[:3, :3] = R_pt
        T_pt[:3, 3] = -R_pt @ self.palm_pos_tag
        T_tc = np.eye(4)
        T_tc[:3, :3] = np.asarray(R_cw, dtype=np.float64)
        T_tc[:3, 3] = np.asarray(t_cw, dtype=np.float64).reshape(3)
        return T_sp @ T_pt @ T_tc

    def ensure(self, K: np.ndarray, R_cw: np.ndarray, t_cw: np.ndarray) -> None:
        """Re-render the cached ghost when the calibration or world fix changed."""
        import cv2
        mujoco = self._mujoco
        with self.lock:
            sig = (np.asarray(K).tobytes(), np.asarray(R_cw).tobytes(),
                   np.asarray(t_cw).tobytes(),
                   self.palm_pos_tag.tobytes(), self.palm_quat_tag.tobytes())
            if not self._dirty and sig == self._last_sig:
                return
            self._last_sig = sig
            self._dirty = False
            model, data = self.scene.model, self.scene.data
            self._apply_scene_pose()

            M = self._camera_in_scene(R_cw, t_cw)
            # OpenCV camera: +Z forward, +Y down. MuJoCo camera: -Z forward, +Y up.
            R_mj = M[:3, :3] @ np.diag([1.0, -1.0, -1.0])
            cid = self._cam_id
            model.cam_pos[cid] = M[:3, 3]
            model.cam_quat[cid] = quat_from_matrix(R_mj)
            fy, cx, cy = float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
            model.cam_fovy[cid] = math.degrees(2.0 * math.atan2(self.height / 2.0, fy))
            mujoco.mj_forward(model, data)

            self.renderer.update_scene(data, camera="side")
            rgb = self.renderer.render().copy()
            self.renderer.enable_segmentation_rendering()
            self.renderer.update_scene(data, camera="side")
            seg = self.renderer.render().copy()
            self.renderer.disable_segmentation_rendering()

            mask = (seg[..., 0] >= 0)
            if self._floor_geom >= 0:
                geom_hits = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
                mask &= ~(geom_hits & (seg[..., 0] == self._floor_geom))
            # Shift for the real principal point (MuJoCo renders it centred).
            dx, dy = cx - self.width / 2.0, cy - self.height / 2.0
            shift = np.float32([[1, 0, dx], [0, 1, dy]])
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            self._rgb = cv2.warpAffine(bgr, shift, (self.width, self.height))
            self._mask = cv2.warpAffine(
                mask.astype(np.uint8), shift, (self.width, self.height)) > 0

    def blend(self, vis_bgr: np.ndarray, alpha: float = 0.45) -> np.ndarray:
        """Alpha-blend the cached ghost (plus outline) onto the camera frame."""
        import cv2
        if self._rgb is None or self._mask is None:
            return vis_bgr
        if vis_bgr.shape[:2] != self._mask.shape[:2]:
            return vis_bgr  # resolution changed under us; next ensure() fixes it
        out = vis_bgr
        m = self._mask
        out[m] = (out[m].astype(np.float32) * (1.0 - alpha)
                  + self._rgb[m].astype(np.float32) * alpha).astype(np.uint8)
        contours, _ = cv2.findContours(
            m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (0, 255, 255), 1)
        cv2.putText(out, "MJ GHOST: clip start pose (align hand+pen; tune via tag-cal)",
                    (10, out.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 255), 1)
        return out
