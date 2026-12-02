#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Publish camera-based pen poses in the calibrated wrist-tag frame over ZMQ.

The pen uses its own 18-pattern codebook. Single-face poses are flagged as
coplanar; --min-faces 2 rejects them. Use --preview to inspect alignment.

Run from the repository root:
    uv run scripts/pen_world_observer.py --preview"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import deque
from functools import lru_cache

import numpy as np
import zmq
from lib.camera_config import (
  ROOT_DIR,
  get_camera_matrix,
  get_dist_coeffs,
  load_camera_config,
)
from lib.math_utils import matrix_from_quat, quat_from_matrix
from lib.tag_frame import (
  WORLD_TAG_ID,
  WORLD_TAG_SIZE_M,
  WRIST_AXES_IN_OPENCV_TAG,
)
from lib.zmq_bridge import PEN_PORT


class WorldFrame:
  """Camera -> wrist-tag transform, averaged over the first N good frames.

  Held FIXED after that: the tag is on the wrist mount, and re-estimating it
  every frame would inject the tag's own detection noise into every pen pose.
  Press 'w' in the preview window to resample.
  """

  def __init__(self, sample_frames: int = 100):
    if sample_frames < 1:
      raise ValueError("sample_frames must be positive")
    self.sample_frames = sample_frames
    self._R: list[np.ndarray] = []
    self._t: list[np.ndarray] = []
    self.R_cw: np.ndarray | None = None    # camera -> world(tag)
    self.t_cw: np.ndarray | None = None

  @property
  def fixed(self) -> bool:
    return self.R_cw is not None

  @property
  def samples(self) -> int:
    """Good wrist-tag detections collected so far (for the operator's readout)."""
    return len(self._t)

  def reset(self) -> None:
    self._R.clear()
    self._t.clear()
    self.R_cw = self.t_cw = None

  def add(self, R_wc: np.ndarray, t_wc: np.ndarray) -> None:
    if self.fixed:
      return
    self._R.append(R_wc)
    self._t.append(t_wc)
    if len(self._R) >= self.sample_frames:
      self._finalise()

  def _finalise(self) -> None:
    import cv2
    # Average rotations via their quaternions (sign-aligned), not matrices.
    qs = np.array([quat_from_matrix(R) for R in self._R])
    ref = qs[0]
    qs[np.einsum("ij,j->i", qs, ref) < 0] *= -1.0
    q = qs.mean(0)
    q /= np.linalg.norm(q)
    R_wc = matrix_from_quat(q)
    t_wc = np.median(np.array(self._t), axis=0)
    self.R_cw = R_wc.T
    self.t_cw = -R_wc.T @ t_wc
    del cv2

  def to_world(self, R_cam, t_cam):
    """Pose given in the camera frame -> the wrist-tag frame."""
    return self.R_cw @ R_cam, self.R_cw @ t_cam + self.t_cw

  def discrepancy(self, R_wc: np.ndarray, t_wc: np.ndarray) -> tuple[float, float]:
    """(mm, deg) between a fresh tag sample and the fixed frame."""
    R_wc_fixed = self.R_cw.T
    t_wc_fixed = -R_wc_fixed @ self.t_cw
    dpos_mm = float(np.linalg.norm(t_wc - t_wc_fixed)) * 1000.0
    cos = (np.trace(R_wc_fixed.T @ R_wc) - 1.0) / 2.0
    dang_deg = math.degrees(math.acos(min(1.0, max(-1.0, cos))))
    return dpos_mm, dang_deg

  def blend(self, R_wc: np.ndarray, t_wc: np.ndarray, alpha: float) -> None:
    """Low-pass the fixed frame toward a fresh sample (slow-drift absorption)."""
    R_wc_fixed = self.R_cw.T
    t_wc_fixed = -R_wc_fixed @ self.t_cw
    q_old = quat_from_matrix(R_wc_fixed)
    q_new = quat_from_matrix(R_wc)
    if float(np.dot(q_old, q_new)) < 0.0:
      q_new = -q_new
    q = (1.0 - alpha) * q_old + alpha * q_new
    q /= np.linalg.norm(q)
    R = matrix_from_quat(q)
    t = (1.0 - alpha) * t_wc_fixed + alpha * t_wc
    self.R_cw = R.T
    self.t_cw = -R.T @ t


def _quat_mul(a, b):
  """Hamilton product, wxyz."""
  aw, ax, ay, az = a
  bw, bx, by, bz = b
  return np.array([
    aw * bw - ax * bx - ay * by - az * bz,
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
  ])


def _quat_exp(rotvec):
  """Rotation vector (rad) -> unit quaternion, wxyz."""
  angle = float(np.linalg.norm(rotvec))
  if angle < 1e-12:
    return np.array([1.0, 0.0, 0.0, 0.0])
  axis = rotvec / angle
  half = 0.5 * angle
  return np.concatenate([[math.cos(half)], math.sin(half) * axis])


def _quat_rotvec(q):
  """Unit quaternion (wxyz) -> rotation vector, shortest arc."""
  q = q if q[0] >= 0.0 else -q
  w = min(1.0, max(-1.0, float(q[0])))
  s = math.sqrt(max(0.0, 1.0 - w * w))
  angle = 2.0 * math.acos(w)
  if s < 1e-9:
    return 2.0 * q[1:4]  # small-angle: q ~ [1, r/2]
  return (angle / s) * q[1:4]


class PenTracker:
  """Alpha-beta pose filter with constant-twist coasting through dropouts.

  The upstream observer publishes raw per-frame PnP and publishes nothing on a
  failed frame, so every consumer sees a pen frozen at its last pose — which
  reads as zero velocity mid-spin. This layer keeps a position/velocity and
  orientation/angular-velocity estimate; on a missing frame it extrapolates
  that twist forward (bounded by ``coast_s``) instead of holding, and flags
  the sample as predicted. A position jump beyond ``jump_m`` or a gap longer
  than ``reinit_gap_s`` reinitializes rather than filtering through a
  teleport (operator moved the pen, world frame resampled).
  """

  def __init__(self, alpha=0.5, beta=0.25, alpha_q=0.6, beta_q=0.3,
               coast_s=0.25, reinit_gap_s=0.5, jump_m=0.15,
               vmax=3.0, wmax=60.0, ori_coast_s=0.4, vel_tau_s=0.25,
               omega_tau_s=0.5):
    self.alpha, self.beta = alpha, beta
    self.alpha_q, self.beta_q = alpha_q, beta_q
    self.coast_s, self.reinit_gap_s, self.jump_m = coast_s, reinit_gap_s, jump_m
    self.vmax, self.wmax = vmax, wmax
    # Rigid-body coasting: a held pen barely translates, so position is held
    # indefinitely with its velocity decayed to rest over vel_tau_s (no drift,
    # no vanish). Orientation is only predictable briefly during a spin, so it
    # integrates omega for ori_coast_s (omega itself decaying over omega_tau_s)
    # then freezes. A pose is therefore ALWAYS available once initialized; the
    # true measurement age rides the wire so staleness stays detectable.
    self.ori_coast_s = ori_coast_s
    self.vel_tau_s, self.omega_tau_s = vel_tau_s, omega_tau_s
    self.p = self.v = self.q = self.w = None
    self.t_state = self.t_meas = None
    self.last_coast_ms = 0.0
    self.meas_age_s = 0.0  # time since the last real measurement
    self.reinits = -1  # first measurement is an init, not a re-init
    self.flip_streak = 0
    self.flips_held = 0
    self._gate_q = None  # last gated measurement, for agreement counting

  def _clamp(self, vec, limit):
    n = float(np.linalg.norm(vec))
    return vec if n <= limit else vec * (limit / n)

  def _reinit(self, t, z_p, z_q):
    self.p, self.q = z_p.copy(), z_q.copy()
    self.v, self.w = np.zeros(3), np.zeros(3)
    self.t_state = self.t_meas = t
    self.reinits += 1
    self.flip_streak = 0
    self._gate_q = None

  def step(self, t, meas, coplanar: bool = False):
    """Advance to time t. meas = (pos, quat_wxyz) or None.

    ``coplanar`` marks a single-face solve: its orientation carries the IPPE
    mirror ambiguity and grazing-angle noise, so orientation gains are scaled
    down hard (position stays fully trusted). A trembling-hand incident traced
    directly to coplanar orientation flapping reaching the policy.

    Returns ((pos, quat), predicted) — predicted True when the sample is a
    coasted extrapolation — or (None, False) when there is nothing credible
    to publish (never initialized, or coasted past the budget).
    """
    if meas is not None:
      z_p = np.asarray(meas[0], dtype=np.float64)
      z_q = np.asarray(meas[1], dtype=np.float64)
      z_q = z_q / np.linalg.norm(z_q)
      self.last_coast_ms = 0.0
      self.meas_age_s = 0.0
      if self.p is None or (t - self.t_meas) > self.reinit_gap_s:
        self._reinit(t, z_p, z_q)
        return (self.p, self.q), False
      if float(np.dot(self.q, z_q)) < 0.0:
        z_q = -z_q
      dt = min(max(t - self.t_state, 1e-3), 0.2)
      p_pred = self.p + self.v * dt
      if float(np.linalg.norm(z_p - p_pred)) > self.jump_m:
        self._reinit(t, z_p, z_q)
        return (self.p, self.q), False
      q_pred = _quat_mul(_quat_exp(self.w * dt), self.q)
      q_pred /= np.linalg.norm(q_pred)
      r = z_p - p_pred
      self.p = p_pred + self.alpha * r
      self.v = self._clamp(self.v + (self.beta / dt) * r, self.vmax)
      e = _quat_rotvec(_quat_mul(z_q, q_pred * np.array([1.0, -1, -1, -1])))
      # Planar-twin guard: a coplanar PnP solve (single visible pen face) has a
      # mirror twin; a flip shows as a large orientation jump with CONTINUOUS
      # position. Hold the predicted orientation through brief flips; accept
      # only when the new orientation persists (a genuinely re-oriented pen).
      # Gate is prediction-relative, so genuine spin (which the predictor
      # tracks after convergence) passes. Coplanar solves get a much tighter
      # gate: their orientation carries mirror/grazing ambiguity, and letting
      # it through made the policy tremble the fingers in HOLD.
      gate = 0.35 if coplanar else 0.8
      if float(np.linalg.norm(e)) > gate and float(np.linalg.norm(r)) < 0.03:
        # Count toward acceptance only when the gated measurements agree with
        # EACH OTHER: a genuinely re-oriented pen repeats one new orientation,
        # while flip/flap noise alternates and must never be accepted.
        agrees = (self._gate_q is not None
                  and abs(float(np.dot(z_q, self._gate_q))) > math.cos(0.085))
        self._gate_q = z_q.copy()
        self.flip_streak = self.flip_streak + 1 if agrees else 1
        if self.flip_streak < 5:
          self.flips_held += 1
          self.q = q_pred
          self.t_state = self.t_meas = t
          return (self.p, self.q), False
        # The same new orientation persisted across 5 frames: accept outright —
        # filtering through a large error whipsaws w.
        self.q = z_q.copy()
        self.w = np.zeros(3)
        self.flip_streak = 0
        self._gate_q = None
        self.t_state = self.t_meas = t
        return (self.p, self.q), False
      self.flip_streak = 0
      self._gate_q = None
      a_q = self.alpha_q * (0.3 if coplanar else 1.0)
      b_q = self.beta_q * (0.3 if coplanar else 1.0)
      self.q = _quat_mul(_quat_exp(a_q * e), q_pred)
      self.q /= np.linalg.norm(self.q)
      self.w = self._clamp(self.w + (b_q / dt) * e, self.wmax)
      self.t_state = self.t_meas = t
      return (self.p, self.q), False

    if self.p is None:
      return None, False
    # Rigid-body coast: position never vanishes once seen. Velocity decays to
    # rest so a held pen settles at its last position instead of drifting;
    # orientation integrates the (decaying) spin rate only during its short
    # validity window, then freezes. The pose stays physically plausible and
    # blends seamlessly when tags return (filter state is preserved); the
    # growing meas_age_s on the wire is what tells the consumer it is coasted.
    coast = t - self.t_meas
    dt = min(max(t - self.t_state, 0.0), 0.2)
    self.v = self.v * math.exp(-dt / self.vel_tau_s)
    self.p = self.p + self.v * dt
    if coast <= self.ori_coast_s:
      self.w = self.w * math.exp(-dt / self.omega_tau_s)
      self.q = _quat_mul(_quat_exp(self.w * dt), self.q)
      self.q /= np.linalg.norm(self.q)
    else:
      self.w = np.zeros(3)  # orientation frozen past the window
    self.t_state = t
    self.meas_age_s = coast
    self.last_coast_ms = coast * 1000.0
    return (self.p, self.q), True


@lru_cache(maxsize=1)
def _world_tag_detectors():
  import cv2
  dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
  coarse = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
  params = cv2.aruco.DetectorParameters()
  params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
  return coarse, cv2.aruco.ArucoDetector(dictionary, params)


def _detect_world_tag(gray, K, dist):
  """36h11 pose in the calibrated wrist convention, not raw OpenCV axes."""
  import cv2
  coarse, precise = _world_tag_detectors()
  corners, ids, _ = coarse.detectMarkers(gray)
  if ids is None or WORLD_TAG_ID not in ids.flatten():
    return None
  quad = corners[list(ids.flatten()).index(WORLD_TAG_ID)][0]
  # Integer coarse corners jumped by 1–3 px on a stationary real tag, causing
  # ~5-degree IPPE jumps. Fit AprilTag edges locally: full-image AprilTag
  # processing is expensive on the textured glove/table. The crop is located
  # anew every frame, not tracked or temporally smoothed.
  pad = max(16., .5 * np.max(np.ptp(quad, axis=0)))
  lo = np.maximum(np.floor(quad.min(axis=0) - pad).astype(int), 0)
  hi = np.minimum(np.ceil(quad.max(axis=0) + pad).astype(int), gray.shape[::-1])
  refined, refined_ids, _ = precise.detectMarkers(
      np.ascontiguousarray(gray[lo[1]:hi[1], lo[0]:hi[0]]))
  if refined_ids is not None and WORLD_TAG_ID in refined_ids.flatten():
    quad = refined[list(refined_ids.flatten()).index(WORLD_TAG_ID)][0].astype(np.float64) + lo
  else:
    # The AprilTag refiner fails outright on a small/oblique tag (the D405 at
    # 848x480 sees it at ~45 px/side), which used to zero the sample rate.
    # Sub-pixel refinement of the coarse corners keeps the integer-corner
    # jumps away without requiring the full re-detect to succeed.
    term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    pts = quad.astype(np.float32).reshape(-1, 1, 2)
    cv2.cornerSubPix(gray, pts, (4, 4), (-1, -1), term)
    quad = pts.reshape(4, 2).astype(np.float64)
  h = WORLD_TAG_SIZE_M / 2.0
  obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)
  ok, rvec, tvec = cv2.solvePnP(obj, quad.astype(np.float64), K, dist,
                                flags=cv2.SOLVEPNP_IPPE_SQUARE)
  if not ok:
    return None
  R, _ = cv2.Rodrigues(rvec)
  return R @ WRIST_AXES_IN_OPENCV_TAG, tvec.reshape(3)


_ARTWORK_CACHE: dict[tuple, np.ndarray] = {}


def _tag_artwork(tid: int, cell: int = 40, layout=None) -> np.ndarray:
  """One tag as it is physically printed: 8x8 cells, only the data inverted.

  Layout, outermost first: 1 black ring (the ArUco border), 1 white ring,
  then the 4x4 data with every bit flipped. Verified cell-by-cell against
  ``textures/outward_A_top_front.png``.
  """
  from lib.pen_pose import PenTagLayout
  layout = layout if layout is not None else PenTagLayout()
  key = (layout.dictionary.bytesList.tobytes(), tid, cell)
  if key in _ARTWORK_CACHE:
    return _ARTWORK_CACHE[key]
  import cv2
  d4 = layout.dictionary
  core = cv2.aruco.generateImageMarker(d4, tid, 6 * cell)   # 6x6: border+data
  img = np.zeros((8 * cell, 8 * cell), np.uint8)            # black quiet ring
  img[cell:7 * cell, cell:7 * cell] = 255                   # white ring
  data = core[cell:5 * cell, cell:5 * cell]                 # the 4x4 data
  img[2 * cell:6 * cell, 2 * cell:6 * cell] = 255 - data    # inverted
  _ARTWORK_CACHE[key] = img
  return img


def _pen_wireframe(layout):
  """Edges of the pen's two heads + the shaft axis, in the pen body frame.

  Drawn from the SAME numbers the solver uses (config/pen_tags.json), so a
  wireframe that does not sit on the real pen means the layout is wrong —
  not that the drawing is decorative.
  """
  pts, edges = [], []
  for box in ("A_top", "A_bottom"):
    half = layout.box_half_sizes[box]
    center = layout.box_centers[box]
    base = len(pts)
    for sx in (-1, 1):
      for sy in (-1, 1):
        for sz in (-1, 1):
          pts.append(center + np.array([sx, sy, sz]) * half)
    # 12 edges of a box over the 8 corners just appended
    for a, b in ((0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
                 (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)):
      edges.append((base + a, base + b))
  base = len(pts)
  pts += [[0, 0, -layout.shaft_half_length], [0, 0, layout.shaft_half_length]]
  edges.append((base, base + 1))
  return np.asarray(pts, dtype=np.float64), edges


def _draw_pose(vis, pose, K, dist, layout, cv2, bottom_roll=None):
  """Project the pen model and a body-frame axis triad through the solved pose.

  ``bottom_roll`` (rad) is the estimator's measured roll of the bottom head
  about the shaft; its box is drawn rotated so the wireframe sits on the head
  as it is actually seated, not as the CAD assumes.
  """
  rvec, tvec = pose.rvec.reshape(3, 1), pose.tvec.reshape(3, 1)
  colour = (0, 165, 255) if pose.coplanar else (0, 255, 0)

  pts, edges = _pen_wireframe(layout)
  if bottom_roll:
    c, s = math.cos(bottom_roll), math.sin(bottom_roll)
    lower = pts[:, 2] < 0
    pts[lower] = pts[lower] @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]).T
  uv, _ = cv2.projectPoints(pts, rvec, tvec, K, dist)
  uv = uv.reshape(-1, 2)
  if np.all(np.isfinite(uv)):
    for a, b in edges:
      cv2.line(vis, tuple(uv[a].astype(int)), tuple(uv[b].astype(int)), colour, 1)

  # Axis triad at the pen origin (shaft midpoint): X red, Y green, Z blue.
  # +Z points at A_top (local source-pattern 17 on the default 1x2 pen).
  L = 0.03
  axes = np.float64([[0, 0, 0], [L, 0, 0], [0, L, 0], [0, 0, L]])
  a, _ = cv2.projectPoints(axes, rvec, tvec, K, dist)
  a = a.reshape(-1, 2)
  if np.all(np.isfinite(a)):
    o = tuple(a[0].astype(int))
    for i, c in ((1, (0, 0, 255)), (2, (0, 255, 0)), (3, (255, 0, 0))):
      cv2.arrowedLine(vis, o, tuple(a[i].astype(int)), c, 2, tipLength=0.25)
    cv2.circle(vis, o, 4, (255, 255, 255), -1)


def _draw_world_tag(vis, transform, K, dist, cv2, *, fixed=False):
  """Draw the detected tag or the fixed calibration used by the publisher.

  The cached frame stays visible when the tag is occluded. A separate live
  outline makes camera/mount motion after calibration visible to the operator.
  """
  R, t = transform
  if not np.isfinite(R).all() or not np.isfinite(t).all() or t[2] <= 0:
    return
  rvec = cv2.Rodrigues(R)[0]
  h = WORLD_TAG_SIZE_M / 2
  corners = np.float64([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
  uv = cv2.projectPoints(corners, rvec, t, K, dist)[0].reshape(4, 2)
  if not np.isfinite(uv).all():
    return
  colour = (255, 255, 0) if fixed else (0, 255, 255)
  cv2.polylines(vis, [uv.astype(int)], True, colour, 2)
  label = "world FIXED" if fixed else f"base tag {WORLD_TAG_ID} LIVE"
  anchor = (int(uv[:, 0].min()),
            int(uv[:, 1].max() + 18 if fixed else uv[:, 1].min() - 8))
  cv2.putText(vis, label, anchor,
              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
  cv2.putText(vis, label, anchor,
              cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
  # drawFrameAxes warns every frame if any endpoint leaves the image.
  # Omit the triad in that case; the tag outline/label remain visible.
  axes = np.float64([[0, 0, 0], [.04, 0, 0], [0, .04, 0], [0, 0, .04]])
  pixels = cv2.projectPoints(axes, rvec, t, K, dist)[0].reshape(-1, 2)
  height, width = vis.shape[:2]
  if (np.all((R @ axes.T).T[:, 2] + np.asarray(t).reshape(3)[2] > 0)
      and np.isfinite(pixels).all()
      and np.all(pixels >= 0)
      and np.all(pixels < [width, height])):
    cv2.drawFrameAxes(vis, K, dist, rvec, t, 0.04, 2)


def _synthetic_frames(K, dist, hz, layout=None):
  """Render the layout through a moving pose — no camera, no MuJoCo."""
  import cv2
  from lib.pen_pose import PenTagLayout
  lay = layout if layout is not None else PenTagLayout()
  W, H = 1280, 1024
  t0 = time.monotonic()
  while True:
    t = time.monotonic() - t0
    ax = np.array([math.cos(t * 0.7), math.sin(t * 0.5), 0.4])
    ax /= np.linalg.norm(ax)
    R, _ = cv2.Rodrigues(ax * (0.9 + 0.5 * math.sin(t)))
    tv = np.array([0.02 * math.cos(t), 0.02 * math.sin(t), 0.32])
    canvas = np.full((H, W), 255, np.uint8)
    draw = []
    for tid, C in lay.corners.items():
      Pc = (R @ C.T).T + tv
      n = np.cross(Pc[1] - Pc[0], Pc[2] - Pc[1])
      n /= np.linalg.norm(n)
      c = Pc.mean(0)
      # Canonical clockwise corners have an inward cross-product normal.
      if float(-n @ (-c / np.linalg.norm(c))) < 0.25:
        continue
      px, _ = cv2.projectPoints(C, cv2.Rodrigues(R)[0], tv, K, dist)
      draw.append((c[2], tid, px.reshape(4, 2).astype(np.float32)))
    for _, tid, uv in sorted(draw, reverse=True):
      # The custom codebook inverts data cells, leaving both border rings unchanged.
      src_img = _tag_artwork(tid, layout=lay)
      s_px = src_img.shape[0]
      cell = s_px // 8
      # corners_m describes the WHITE-BORDER OUTER EDGE: cells 1..7 of 8.
      lo, hi = cell, s_px - cell
      src = np.float32([[lo, lo], [hi, lo], [hi, hi], [lo, hi]])
      Hm = cv2.getPerspectiveTransform(src, uv)
      warp = cv2.warpPerspective(src_img, Hm, (W, H), borderValue=255)
      mask = cv2.warpPerspective(np.full(src_img.shape, 255, np.uint8), Hm,
                                 (W, H), borderValue=0)
      canvas[mask > 128] = warp[mask > 128]
    yield canvas, (R, tv)
    time.sleep(max(0.0, 1.0 / hz))


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--source", choices=("camera", "realsense", "oak", "video", "synthetic"),
                  default="camera")
  ap.add_argument("--video", help="path/device for --source video")
  ap.add_argument("--camera-config",
                  help="camera YAML; default: config/camera.yaml (config/camera_realsense.yaml "
                       "for --source realsense, config/camera_oak.yaml for --source oak)")
  ap.add_argument("--rs-serial",
                  help="RealSense serial number; otherwise the only device on the bus")
  ap.add_argument("--oak-fps", type=float, default=90.0,
                  help="target OAK frame rate (default 90; clamped to the sensor's max)")
  ap.add_argument("--stream-port", type=int,
                  help="serve the annotated preview as MJPEG on 127.0.0.1:<port> "
                       "(/stream, /status.json, POST /resample) for headless debugging")
  ap.add_argument("--no-smooth", action="store_true",
                  help="publish raw per-frame PnP (upstream behavior) instead of the "
                       "alpha-beta filtered pose with constant-twist dropout coasting")
  ap.add_argument("--coast-ms", type=float, default=250.0,
                  help="max time to extrapolate the last twist through missing frames "
                       "before publishing no-pen again (default 250)")
  ap.add_argument("--mj-overlay", metavar="CLIP_NPZ",
                  help="project the MuJoCo deploy scene (hand + this clip's start "
                       "pen pose) back into the camera view; POST /overlay and "
                       "/tagcal on the stream port control it")
  ap.add_argument("--base-recheck-s", type=float, default=2.0,
                  help="after the world frame fixes, re-detect the wrist tag this "
                       "often: slow drift (<20 mm/5 deg) is low-passed into the "
                       "frame, larger jumps raise a DRIFTED warning instead of "
                       "silently re-basing mid-run; 0 disables (upstream behavior)")
  ap.add_argument("--port", type=int, default=PEN_PORT)
  ap.add_argument("--rate-hz", type=float, default=90.0)
  ap.add_argument("--preview", action="store_true")
  ap.add_argument("--exposure-us", type=float,
                  help="Camera exposure time in microseconds for this run only; defaults to camera.yaml")
  ap.add_argument("--tag-layout", help="pen tag JSON; default: config/pen_tags.json (1x2, 250 mm)")
  ap.add_argument("--min-tags", type=int, default=1,
                  help="solve the pen pose from this many patterns (default 1: the "
                       "layout is rigid, one pattern reconstructs the whole pen; the "
                       "publisher's filter absorbs the extra single-tag noise)")
  ap.add_argument("--min-faces", type=int, default=1,
                  help="refuse poses spanning fewer cube faces than this "
                       "(2 rejects the ill-conditioned single-face solve)")
  ap.add_argument("--world-frames", type=int, default=100,
                  help="frames averaged to fix the wrist-tag world frame")
  ap.add_argument("--no-world-tag", action="store_true",
                  help="publish in the CAMERA frame; the policy side expects "
                       "the wrist-tag frame, so this is for bench work only")
  args = ap.parse_args()
  if args.exposure_us is not None and (not np.isfinite(args.exposure_us) or args.exposure_us <= 0):
    ap.error("--exposure-us must be finite and positive")
  if args.world_frames < 1:
    ap.error("--world-frames must be positive")

  import cv2
  from lib.detection_roi import RoiSelector, frame_roi, save_selection
  from lib.pen_pose import PenPoseEstimator, PenTagLayout
  if args.preview:
    from lib.preview_ui import configure_qt_fonts
    configure_qt_fonts()

  config_path = args.camera_config
  if config_path is None and args.source == "realsense":
    config_path = os.path.join(ROOT_DIR, "config", "camera_realsense.yaml")
  if config_path is None and args.source == "oak":
    config_path = os.path.join(ROOT_DIR, "config", "camera_oak.yaml")
  cfg = load_camera_config(config_path)
  if args.exposure_us is not None:
    cfg['capture']['exposure_time'] = args.exposure_us
  # A hardware camera reports its own factory calibration; open it before
  # K/dist are read so those intrinsics replace the YAML placeholders.
  dev_frames = None
  rs_control: dict = {}  # live exposure/gain setters, filled by the source
  if args.source == "realsense":
    try:
      dev_frames = _realsense_source(cfg, serial=args.rs_serial, control=rs_control)
    except RuntimeError as exc:
      if "No device connected" not in str(exc):
        raise
      print("[pen observer] no RealSense on the USB bus. Reseat the camera plug "
            "(USB 3 port), wait ~3 s for it to enumerate (`lsusb -d 8086:`), "
            "then start the observer again.")
      return 2
  elif args.source == "oak":
    try:
      dev_frames = _oak_source(cfg, target_fps=args.oak_fps, control=rs_control)
    except RuntimeError as exc:
      print(f"[pen observer] OAK open failed: {exc}")
      if "permission" in str(exc).lower() or "udev" in str(exc).lower():
        print("[pen observer] install the Luxonis udev rule, then replug:\n"
              "  echo 'SUBSYSTEM==\"usb\", ATTRS{idVendor}==\"03e7\", MODE=\"0666\"' "
              "| sudo tee /etc/udev/rules.d/80-movidius.rules\n"
              "  sudo udevadm control --reload-rules && sudo udevadm trigger")
      return 2
  K, dist = get_camera_matrix(cfg), get_dist_coeffs(cfg)
  est = PenPoseEstimator(K, dist, layout=PenTagLayout(args.tag_layout),
                         min_tags=args.min_tags)
  world = WorldFrame(args.world_frames)
  selector = RoiSelector()
  preview_initialized = False

  streamer = None
  base_live = {"live": True}  # 1 Hz base identification until the policy starts
  cam_rec = {"f": None, "path": None}  # sysid camera-stream recording
  if args.stream_port:
    streamer = _StreamServer(args.stream_port)
    print(f"[pen observer] debug stream on http://127.0.0.1:{args.stream_port}/stream")

    def _h_basemode(body, _m=base_live):
      if "live" in body:
        _m["live"] = bool(body["live"])
        print(f"[pen observer] base identification mode: "
              f"{'live 1 Hz' if _m['live'] else 'locked (drift-watch only)'}",
              flush=True)
      return dict(_m)

    streamer.handlers["/basemode"] = _h_basemode

    def _h_exposure(body, _c=rs_control):
      if "exposure_us" in body and "set_exposure_us" in _c:
        got = _c["set_exposure_us"](body["exposure_us"])
        print(f"[pen observer] exposure set to {got:.0f} us", flush=True)
      if "gain" in body and "set_gain" in _c:
        got = _c["set_gain"](body["gain"])
        print(f"[pen observer] gain set to {got:g}", flush=True)
      return {"exposure_us": cfg['capture']['exposure_time'],
              "gain": cfg['capture'].get('gain'),
              "range_us": _c.get("exposure_range_us")}

    streamer.handlers["/exposure"] = _h_exposure

    def _h_record(body, _rec=cam_rec):
      if body.get("off"):
        if _rec["f"] is not None:
          _rec["f"].close()
          print(f"[pen observer] camera recording closed: {_rec['path']}", flush=True)
        _rec["f"] = None
        _rec["path"] = None
      elif body.get("path"):
        os.makedirs(body["path"], exist_ok=True)
        path = os.path.join(body["path"], "camera.jsonl")
        if _rec["f"] is not None:
          _rec["f"].close()
        _rec["f"] = open(path, "a")
        _rec["path"] = path
        print(f"[pen observer] recording camera stream to {path}", flush=True)
      return {"recording": _rec["path"]}

    streamer.handlers["/record"] = _h_record

  overlay = None
  if args.mj_overlay:
    try:
      from lib.mj_overlay import MjCameraOverlay
      overlay = MjCameraOverlay(args.mj_overlay,
                                width=int(cfg['roi']['width']),
                                height=int(cfg['roi']['height']))
      print(f"[pen observer] MuJoCo ghost overlay ON (clip {args.mj_overlay}); "
            "appears once the world frame is fixed")
      if streamer is not None:
        def _h_overlay(body, _ov=overlay):
          if "on" in body:
            _ov.enabled = bool(body["on"])
          return _ov.state()

        def _h_tagcal(body, _ov=overlay):
          op = body.get("op", "get")
          if op == "nudge":
            return _ov.nudge(dpos=body.get("dpos"), drot=body.get("drot"))
          if op == "set":
            return _ov.set_calibration(body["pos"], body["quat"])
          if op == "fingers":
            return _ov.set_finger_qpos(body.get("qpos"))
          if op == "reset":
            return _ov.reset_calibration()
          if op == "save":
            return {"saved": _ov.save(), **_ov.state()}
          return _ov.state()

        streamer.handlers["/overlay"] = _h_overlay
        streamer.handlers["/tagcal"] = _h_tagcal
    except Exception as exc:
      print(f"[pen observer] WARNING: MuJoCo overlay unavailable: {exc}")

  ctx = zmq.Context.instance()
  pub = ctx.socket(zmq.PUB)
  pub.bind(f"tcp://*:{args.port}")
  print(f"[pen observer] source={args.source} publishing on :{args.port}")
  print(f"[pen observer] {len(est.layout)} tags, {est.layout.dictionary_name}, "
        f"inverted={est.layout.inverted}, size={est.layout.tag_size * 1000:.2f} mm")
  print(f"[pen observer] pen length={est.layout.total_length * 1000:.1f} mm, "
        f"exposed shaft={est.layout.shaft_half_length * 2000:.1f} mm")
  tracker = None if args.no_smooth else PenTracker(coast_s=args.coast_ms / 1000.0)
  if tracker is None:
    print("[pen observer] raw PnP; every solved frame is published as measured, "
          "nothing is smoothed, gated or held")
  else:
    print("[pen observer] alpha-beta pose filter ON; missing frames coast on the "
          f"last twist for up to {args.coast_ms:.0f} ms (marked predicted); "
          "--no-smooth restores raw PnP")
  print("[pen observer] visibility checks enabled; planar candidates use continuity only for similar pixel errors")
  if args.no_world_tag:
    print("[pen observer] WARNING: publishing in the CAMERA frame "
          "(--no-world-tag); the policy expects the wrist-tag frame.")

  if args.source == "synthetic":
    frames = _synthetic_frames(K, dist, args.rate_hz, est.layout)
  elif args.source == "video":
    cap = cv2.VideoCapture(args.video if args.video else 0)
    if not cap.isOpened():
      print(f"[pen observer] cannot open video source {args.video!r}")
      return 2
    frames = _video_frames(cap)
  elif args.source in ("realsense", "oak"):
    frames = dev_frames
  else:
    frames = _camera_frames(cfg)

  n = ok_n = 0
  total_n = total_ok = 0
  base_recheck_t = time.monotonic()
  base_drift = None
  base_state = "sampling"
  drift_streak = 0
  t_report = time.monotonic()
  # Observation throughput over the last second, including capture wait,
  # detection, and the previous frame's preview time.
  frame_times = deque()
  observer_fps = None
  phase_ms = dict(grab=0., base=0., detect=0., solve=0., output=0., preview=0.)
  consensus_at_report = 0
  fast_at_report = full_at_report = 0
  try:
    previous_frame_end = time.perf_counter()
    for gray, _truth in frames:
      frame_start = time.perf_counter()
      # The first frame includes camera initialization; exclude it from steady-state timing.
      if total_n:
        phase_ms['grab'] += (frame_start - previous_frame_end) * 1000.
      detection_roi = frame_roi(cfg, gray.shape)
      n += 1
      total_n += 1
      # Keep the preview responsive while the operator positions the wrist tag.
      world_seen = False
      wt = None
      # Stop detecting the base after calibration, including in previews and
      # recordings; press w to sample it again.
      if not args.no_world_tag and not world.fixed:
        wt = _detect_world_tag(gray, K, dist)
        world_seen = wt is not None
        if world_seen:
          world.add(*wt)
        base_drift = None
        base_state = "sampling"
        drift_streak = 0
      elif (not args.no_world_tag and args.base_recheck_s > 0
            and time.monotonic() - base_recheck_t
                >= (1.0 if base_live["live"] else args.base_recheck_s)):
        # Low-frequency base re-identification: the mount CAN move mid-session.
        base_recheck_t = time.monotonic()
        wt = _detect_world_tag(gray, K, dist)
        if wt is not None and base_live["live"]:
          # Pre-policy: keep IDENTIFYING the base every second (heavy blend).
          # The dashboard locks this to drift-watch mode when the policy
          # starts, so the frame never silently moves under a running policy.
          dmm, ddeg = world.discrepancy(*wt)
          base_drift = (dmm, ddeg)
          world.blend(*wt, alpha=0.5)
          base_state = "live-1Hz"
        elif wt is not None:
          dmm, ddeg = world.discrepancy(*wt)
          base_drift = (dmm, ddeg)
          if dmm > 20.0 or ddeg > 5.0:
            # A jump this size mid-run is a bumped camera or mount: warn, do
            # not silently re-base under a running policy.
            if base_state != "DRIFTED":
              print(f"[pen observer] WORLD FRAME MOVED ~{dmm:.0f} mm / "
                    f"{ddeg:.1f} deg — resample (w / dashboard button)", flush=True)
            base_state = "DRIFTED"
            drift_streak = 0
          elif dmm > 3.0 or ddeg > 0.5:
            drift_streak += 1
            if drift_streak >= 3:
              world.blend(*wt, alpha=0.2)
              base_state = "adjusting"
            else:
              base_state = "ok"
          else:
            drift_streak = 0
            base_state = "ok"

      base_end = time.perf_counter()
      phase_ms['base'] += (base_end - frame_start) * 1000.
      frame_fixed = args.no_world_tag or world.fixed
      pose = est.estimate(gray, roi=detection_roi) if frame_fixed else None
      solve_end = time.perf_counter()
      pen_ms = (solve_end - base_end) * 1000.
      detect_ms = min(pen_ms, getattr(est, 'last_detect_ms', 0.)) if frame_fixed else 0.
      phase_ms['detect'] += detect_ms
      phase_ms['solve'] += pen_ms - detect_ms
      if pose is not None:
        faces = {est.layout.face_normal[t] for t in pose.tag_ids}
        if len(faces) < args.min_faces:
          pose = None
      if pose is not None:
        ok_n += 1
        total_ok += 1
      # Every frame is published; without the filter a failed frame carries no
      # pen (lib/zmq_bridge.PenReceiver keeps the last valid pose and ages it).
      # With the filter, a failed frame publishes the coasted prediction
      # instead: a held pose reads as zero velocity to the policy mid-spin.
      meas = None
      if pose is not None:
        # Cache camera-frame PnP directly. Preview and publisher use the same
        # sample, with only the existing wrist-frame transform on the wire.
        if args.no_world_tag:
          meas = (pose.pos, pose.quat)
        else:
          R, pos = world.to_world(matrix_from_quat(pose.quat), pose.pos)
          meas = (pos, quat_from_matrix(R))
      pub_predicted = False
      if tracker is not None and frame_fixed:
        pub_pose, pub_predicted = tracker.step(
          time.monotonic(), meas,
          coplanar=bool(getattr(pose, "coplanar", False)) if pose is not None else False)
      else:
        pub_pose = meas
      _publish(pub, pub_pose, frame_fixed, predicted=pub_predicted,
               meas_age_s=tracker.meas_age_s if tracker is not None else 0.0)
      if cam_rec["f"] is not None:
        rec = {
          "t_wall": time.time(), "t_mono": time.monotonic(),
          "world_fixed": bool(frame_fixed), "base_state": base_state,
          "published": None if pub_pose is None else
            {"pos": [float(v) for v in pub_pose[0]],
             "quat_wxyz": [float(v) for v in pub_pose[1]]},
          "predicted": bool(pub_predicted),
          "raw_solved": pose is not None,
          # Unfiltered world-frame PnP measurement, for separating estimation
          # error from filter behavior in sysid analysis.
          "raw_pose": None if meas is None else
            {"pos": [float(v) for v in meas[0]],
             "quat_wxyz": [float(v) for v in meas[1]]},
          "num_tags": int(pose.num_tags) if pose is not None else 0,
          "reproj_px": float(pose.reproj_px) if pose is not None else None,
          "tag_ids": [int(t) for t in pose.tag_ids] if pose is not None else [],
          "coplanar": bool(getattr(pose, "coplanar", False)) if pose is not None else None,
          "mode": getattr(est, "last_mode", "") if pose is not None else "",
          "bottom_roll_deg": getattr(est, "block_roll_deg", None),
          "rejection": getattr(est, "last_rejection", "") if pose is None else "",
          "twist": None if tracker is None or tracker.v is None else
            {"v_mps": [float(x) for x in tracker.v],
             "w_radps": [float(x) for x in tracker.w]},
        }
        cam_rec["f"].write(json.dumps(rec) + "\n")
        if total_n % 150 == 0:
          cam_rec["f"].flush()

      preview_start = time.perf_counter()
      phase_ms['output'] += (preview_start - solve_end) * 1000.
      frame_now = time.monotonic()
      frame_times.append(frame_now)
      while len(frame_times) > 2 and frame_times[1] < frame_now - 1.0:
        frame_times.popleft()
      span = frame_now - frame_times[0]
      observer_fps = (len(frame_times) - 1) / span if span > 0 else None

      # Build the annotated preview only when something will consume it: the
      # local window, or a connected stream client (throttled). The overlay
      # blend + annotation costs ~5 ms/frame; gating it lets the detect/solve/
      # publish pipeline run at the camera's full rate instead of ~55 Hz.
      build_preview = bool(args.preview) or (
          streamer is not None and streamer.should_draw(frame_now))
      vis = None
      if build_preview:
        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        if (overlay is not None and overlay.enabled and world.fixed
            and not args.no_world_tag):
          try:
            overlay.ensure(K, world.R_cw, world.t_cw)
            vis = overlay.blend(vis)
          except Exception as exc:
            print(f"[pen observer] overlay render failed, disabling: {exc}")
            overlay.enabled = False
        if not args.no_world_tag:
          if world.fixed:
            R_wc = world.R_cw.T
            _draw_world_tag(vis, (R_wc, -R_wc @ world.t_cw), K, dist, cv2,
                            fixed=True)
          elif wt is not None:
            _draw_world_tag(vis, wt, K, dist, cv2)
        detections = getattr(est, 'last_detection', None) if frame_fixed else None
        if detections is None:
          # During world-frame sampling the pen pose is not solved yet; detect once for preview only.
          detections = est.detect(gray, roi=detection_roi)
        inlier_indices = set(getattr(est, 'last_inlier_indices', ())) if pose is not None else set()
        for index, (tid, quad) in enumerate(zip(*detections, strict=True)):
          accepted = index in inlier_indices
          colour = (0, 255, 0) if accepted else (0, 165, 255)
          cv2.polylines(vis, [quad.astype(int)], True, colour, 1)
          cv2.putText(vis, str(tid), tuple(quad[0].astype(int)),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
        if pose is not None:
          _draw_pose(vis, pose, K, dist, est.layout, cv2,
                     bottom_roll=getattr(est, 'block_roll', None))
          faces = sorted({est.layout.face_normal[t] for t in pose.tag_ids})
          d_mm = float(np.linalg.norm(pose.pos)) * 1000.0
          cv2.putText(vis, f"{pose.num_tags} tags / {len(faces)} faces [{getattr(est, 'last_mode', '')}]  "
                           f"reproj {pose.reproj_px:.2f}px  {d_mm:.0f}mm"
                           f"{'  PLANAR AMBIGUOUS' if pose.ambiguous else '  COPLANAR' if pose.coplanar else ''}",
                      (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                      (0, 165, 255) if pose.coplanar else (0, 255, 0), 2)
        elif pub_predicted:
          cv2.putText(vis, f"COASTING {tracker.last_coast_ms:.0f}ms (predicted twist)",
                      (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        else:
          reason = getattr(est, "last_rejection", "")
          cv2.putText(vis, f"no pose: {reason}" if reason else "no pose", (10, 30),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        ignored = getattr(est, "last_ignored_ids", ())
        if pose is not None and ignored:
          cv2.putText(vis, f"ignored inconsistent tags: {list(ignored)}", (10, 86),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
        if not args.no_world_tag:
          if world.fixed and base_state == "DRIFTED":
            txt = (f"WORLD FRAME MOVED ~{base_drift[0]:.0f}mm/{base_drift[1]:.1f}deg "
                   "— resample (w)")
            col = (0, 0, 255)
          elif world.fixed:
            txt = (f"world frame FIXED | base recheck {base_state}"
                   + (f" ({base_drift[0]:.0f}mm)" if base_drift else "")
                   + " | w = resample")
            col = (0, 255, 0)
          else:
            got, need = world.samples, world.sample_frames
            txt = (f"sampling world frame {got}/{need} | "
                   f"{'base tag SEEN' if world_seen else 'show the wrist AprilTag id 0'}")
            col = (0, 255, 255) if world_seen else (0, 165, 255)
          cv2.putText(vis, txt, (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        selector.draw(vis, detection_roi)
        tracked_roi = getattr(est, "last_roi", None)
        if tracked_roi is not None:
          (rx, ry, rw, rh), rscale = tracked_roi
          cv2.rectangle(vis, (rx, ry), (rx + rw - 1, ry + rh - 1), (160, 160, 160), 1)
          cv2.putText(vis, f"search {rscale}x", (rx + 3, ry + 13),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1)
        cv2.putText(vis, 'RAW PnP', (10, vis.shape[0]-38), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, (255, 200, 0), 1)
        stats = f"Observer FPS: {observer_fps:.1f}" if observer_fps is not None else "Observer FPS: --"
        if args.source in ('camera', 'realsense', 'oak'):
          stats += f" | Exposure set: {cfg['capture']['exposure_time']/1000.:g} ms"
        cv2.putText(vis, stats, (10, vis.shape[0]-62), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, (0, 0, 0), 3)
        cv2.putText(vis, stats, (10, vis.shape[0]-62), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, (255, 255, 255), 1)
        if args.preview:
          cv2.imshow("pen observer", vis)
          if not preview_initialized:
            cv2.setMouseCallback("pen observer", selector.mouse)
            preview_initialized = True
          k = cv2.pollKey() & 0xFF
          if k == ord("q"):
            break
          if k == ord("w"):
            world.reset()
            print("[pen observer] resampling the world frame")
          if k == ord("s"):
            selector.begin()
          if k in (ord("c"), 27):
            selector.cancel()
          selection = None
          if selector.editing and not selector.dragging and k in (10, 13, 32):
            selection = selector.rect
          elif k == ord("f"):
            selection = (0, 0, gray.shape[1], gray.shape[0])
          if selection is not None:
            try:
              saved = save_selection(cfg, selection, gray.shape,
                                     config_file=config_path)
              if saved is not None:
                cfg["fast_roi"] = saved
                selector.cancel()
                est.reset()
                print(f"[pen observer] saved and applied fast_roi={saved}; world frame unchanged")
            except (OSError, ValueError) as exc:
              print(f"[pen observer] ROI not changed: {exc}")

      # Status + resample run EVERY frame (cheap JSON); the image rides along
      # only when one was drawn this frame (vis is None otherwise -> status
      # only), so the detect/solve/publish pipeline keeps the camera's rate.
      if streamer is not None:
        streamer.publish(vis, {
          "world_fixed": bool(world.fixed),
          "world_samples": world.samples,
          "world_samples_needed": world.sample_frames,
          "world_tag_seen": bool(world_seen),
          "pen_pose": pose is not None,
          "pen_tags": int(pose.num_tags) if pose is not None else 0,
          "reproj_px": float(pose.reproj_px) if pose is not None else None,
          "rejection": getattr(est, "last_rejection", "") if pose is None else "",
          "fps": observer_fps,
          "published": pub_pose is not None,
          "predicted": bool(pub_predicted),
          "coast_ms": tracker.last_coast_ms if tracker is not None else 0.0,
          "speed_mps": float(np.linalg.norm(tracker.v))
                       if tracker is not None and tracker.v is not None else None,
          "omega_radps": float(np.linalg.norm(tracker.w))
                         if tracker is not None and tracker.w is not None else None,
          "overlay": overlay.state() if overlay is not None else None,
          "base_state": base_state,
          "base_drift_mm": round(base_drift[0], 1) if base_drift else None,
          "base_drift_deg": round(base_drift[1], 2) if base_drift else None,
          "base_live": base_live["live"],
          "twin_flips_held": tracker.flips_held if tracker is not None else 0,
          # joint = both end blocks refined together; fused = block-centre
          # fusion only; top/bottom = a single block in view.
          "solve_mode": getattr(est, "last_mode", "") if pose is not None else "",
          "bottom_roll_deg": getattr(est, "block_roll_deg", None),
          "frame_wh": [int(gray.shape[1]), int(gray.shape[0])],
          "detect_roi": [int(v) for v in detection_roi],
          "detect_roi_is_full": (list(detection_roi)
                                 == [0, 0, int(gray.shape[1]), int(gray.shape[0])]),
        })
        if streamer.take_resample():
          world.reset()
          print("[pen observer] resampling the world frame (dashboard request)")

      phase_ms['preview'] += (time.perf_counter() - preview_start) * 1000.
      now = time.monotonic()
      if now - t_report >= 2.0:
        print(f"[pen observer] {n} frames, {ok_n} poses "
              f"({n / (now - t_report):.1f} FPS), "
              f"({100.0 * ok_n / max(1, n):.0f}%), "
              f"reproj-rejects={est.rejected_reproj}, "
              f"visibility-rejects={getattr(est, 'rejected_visibility', 0)}, "
              f"appearance-rejects={getattr(est, 'rejected_appearance', 0)}, "
              f"contour-fallbacks={getattr(est, 'contour_fallbacks', 0)}, "
              f"coplanar={est.coplanar_solves}")
        consensus_total = getattr(est, 'consensus_calls', 0)
        fast_total = getattr(est, 'consensus_fast', 0)
        full_total = getattr(est, 'consensus_full', 0)
        phases = ' '.join(f'{name}={elapsed/max(n, 1):.1f}' for name, elapsed in phase_ms.items())
        print(f"[pen timing] mean ms/frame: {phases} | "
              f"consensus={consensus_total-consensus_at_report}/{n} frames "
              f"fast={fast_total-fast_at_report} full={full_total-full_at_report} "
              f"ignored-last={list(getattr(est, 'last_ignored_ids', ()))}", flush=True)
        consensus_at_report = consensus_total
        fast_at_report, full_at_report = fast_total, full_total
        phase_ms = dict.fromkeys(phase_ms, 0.)
        n = ok_n = 0
        t_report = now
      previous_frame_end = time.perf_counter()
  except KeyboardInterrupt:
    print("\n[pen observer] stopped")
  finally:
    # Always say what happened. A finite source (--source video) can end
    # before the 2 s report tick, and exiting in silence tells the operator
    # nothing about whether anything was ever detected.
    print(f"[pen observer] final: {total_n} frames, {total_ok} poses, "
          f"contour-fallbacks={getattr(est, 'contour_fallbacks', 0)}, "
          f"reproj-rejects={est.rejected_reproj}, "
          f"visibility-rejects={getattr(est, 'rejected_visibility', 0)}, "
          f"coplanar={est.coplanar_solves}")
    pub.close(linger=0)
    if cam_rec["f"] is not None:
      cam_rec["f"].close()
    if streamer is not None:
      streamer.stop()
    if args.preview:
      cv2.destroyAllWindows()
  return 0


class _StreamServer:
  """Localhost MJPEG + status endpoint for headless debugging dashboards.

  Endpoints: GET /stream (multipart MJPEG), GET /status.json, POST /resample.
  JPEG encoding runs only while at least one /stream client is connected, so
  the observer loop pays nothing when nobody watches.
  """

  def __init__(self, port: int):
    import http.server
    import threading

    self._lock = threading.Lock()
    self._frame_ready = threading.Condition(self._lock)
    self._jpeg: bytes | None = None
    self._status: dict = {}
    self._clients = 0
    self._resample = False
    self._seq = 0
    self._last_encode = 0.0
    self._last_draw = 0.0
    self.handlers: dict = {}  # POST route -> callable(body: dict) -> dict
    server = self

    class Handler(http.server.BaseHTTPRequestHandler):
      # MJPEG frames are one large write per frame; Nagle would add latency.
      disable_nagle_algorithm = True

      def log_message(self, *_):
        pass

      def do_GET(self):
        if self.path.startswith("/status.json"):
          with server._lock:
            body = json.dumps(server._status).encode()
          self.send_response(200)
          self.send_header("Content-Type", "application/json")
          self.send_header("Access-Control-Allow-Origin", "*")
          self.send_header("Content-Length", str(len(body)))
          self.end_headers()
          self.wfile.write(body)
          return
        if not self.path.startswith("/stream"):
          self.send_response(404)
          self.end_headers()
          return
        self.send_response(200)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Content-Type",
                         "multipart/x-mixed-replace; boundary=FRAME")
        self.end_headers()
        with server._lock:
          server._clients += 1
          # Never serve the cached frame: encoding pauses while nobody
          # watches, so the cache can be arbitrarily old. Registering as a
          # client first guarantees the next observer loop publishes a fresh
          # frame within one frame period.
          last_seq = server._seq
        try:
          while True:
            with server._frame_ready:
              server._frame_ready.wait_for(
                lambda seen=last_seq: server._seq != seen, timeout=2.0)
              jpeg, last_seq = server._jpeg, server._seq
            if jpeg is None:
              continue
            self.wfile.write(b"--FRAME\r\nContent-Type: image/jpeg\r\n"
                             + f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
            self.wfile.write(jpeg)
            self.wfile.write(b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
          pass
        finally:
          with server._lock:
            server._clients -= 1

      def do_POST(self):
        if self.path.startswith("/resample"):
          with server._lock:
            server._resample = True
          self.send_response(200)
          self.send_header("Access-Control-Allow-Origin", "*")
          self.send_header("Content-Length", "2")
          self.end_headers()
          self.wfile.write(b"ok")
          return
        route = self.path.split("?", 1)[0]
        handler = server.handlers.get(route)
        if handler is None:
          self.send_response(404)
          self.end_headers()
          return
        n = int(self.headers.get("Content-Length") or 0)
        try:
          body = json.loads(self.rfile.read(n)) if n else {}
        except json.JSONDecodeError:
          body = {}
        try:
          reply = json.dumps(handler(body) or {"ok": True}).encode()
          code = 200
        except Exception as exc:  # surfaced to the dashboard, not fatal here
          reply = json.dumps({"error": str(exc)}).encode()
          code = 500
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    self._httpd.daemon_threads = True
    threading.Thread(target=self._httpd.serve_forever, daemon=True).start()

  def should_draw(self, now_mono: float) -> bool:
    """True when a client is watching and the ~15 Hz preview slot is due, so
    the loop skips the ~5 ms overlay/annotation build on all other frames."""
    with self._lock:
      if self._clients <= 0:
        return False
    return (now_mono - self._last_draw) >= 0.066

  def publish(self, vis, status: dict) -> None:
    import cv2
    with self._lock:
      self._status = status            # status is cheap; refresh every frame
      want_jpeg = self._clients > 0 and vis is not None
    if not want_jpeg:
      return
    now = time.monotonic()
    if now - self._last_encode < 0.066:
      return
    self._last_encode = now
    self._last_draw = now
    ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
      return
    with self._frame_ready:
      self._jpeg = buf.tobytes()
      self._seq += 1
      self._frame_ready.notify_all()

  def take_resample(self) -> bool:
    with self._lock:
      flag, self._resample = self._resample, False
    return flag

  def stop(self) -> None:
    self._httpd.shutdown()


def _publish(pub, pose, world_fixed: bool, predicted: bool = False,
             meas_age_s: float = 0.0) -> None:
  """Wire schema — identical to what lib/zmq_bridge.PenReceiver parses."""
  if pose is None:
    msg = {"world_fixed": bool(world_fixed)}
  else:
    pos, q = pose
    msg = {"world_fixed": bool(world_fixed),
           "pen": {"position": {"x": float(pos[0]), "y": float(pos[1]),
                                "z": float(pos[2])},
                   # scipy xyzw on the wire; zmq_bridge converts to wxyz
                   "orientation": {"x": float(q[1]), "y": float(q[2]),
                                   "z": float(q[3]), "w": float(q[0])}}}
    if predicted:
      # Coasted (rigid-body prediction) sample. meas_age_ms is the time since
      # the last real PnP measurement, so a consumer can report true staleness
      # even though a pose is always published. PenReceiver reads both; older
      # receivers ignore unknown keys and simply treat it as a live pose.
      msg["pen"]["predicted"] = True
      msg["pen"]["meas_age_ms"] = float(meas_age_s * 1000.0)
  try:
    pub.send_string(json.dumps(msg), flags=zmq.NOBLOCK)
  except zmq.Again:
    pass


def _video_frames(cap):
  import cv2
  while True:
    ok, frame = cap.read()
    if not ok:
      break
    yield (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
           if frame.ndim == 3 else frame), None


def _realsense_source(cfg, serial=None, control=None):
  """Intel RealSense color stream behind the same (gray, truth) generator surface.

  ``control`` (optional dict) receives a live ``set_exposure_us(us)`` /
  ``set_gain(g)`` so the stream's exposure can be swept while the pen spins —
  the single biggest lever against motion blur, which the recorded data shows
  is what loses fast-spinning tags.

  Opens the device eagerly and writes its factory calibration into ``cfg``
  (intrinsics, distortion, sensor/roi dimensions) so the caller's K and dist
  match the stream without a separate per-camera calibration file. Exposure
  and gain come from ``cfg['capture']``; auto exposure is disabled like the
  MVS path, because an exposure that floats with scene content changes tag
  contrast mid-run. The RealSense color exposure option counts in 100 µs
  steps, so the YAML's microsecond value is divided by 100.
  """
  import pyrealsense2 as rs

  width = int(cfg['sensor']['full_width'])
  height = int(cfg['sensor']['full_height'])
  fps = int(cfg['capture'].get('frame_rate') or 30)

  def _make_cfg(use_fps):
    c = rs.config()
    if serial:
      c.enable_device(str(serial))
    c.enable_stream(rs.stream.color, width, height, rs.format.bgr8, use_fps)
    return c

  pipeline = rs.pipeline()
  print(f"[pen observer] starting RealSense color {width}x{height}@{fps}...")
  try:
    profile = pipeline.start(_make_cfg(fps))
  except RuntimeError as exc:
    # Typically a USB 2 link: the color mode list shrinks (e.g. 1280x720 drops
    # from 30 to 15 FPS). Fall back to the best fps this link offers at the
    # configured resolution rather than refusing to start.
    # Search ALL sensors for Color profiles: on the D405 the Color stream
    # comes from the Stereo Module, and is_color_sensor() is False there.
    available = sorted({
      p.fps() for dev in rs.context().query_devices()
      if not serial or dev.get_info(rs.camera_info.serial_number) == str(serial)
      for s in dev.query_sensors()
      for p in s.get_stream_profiles()
      if (p.stream_name() == "Color" and p.format() == rs.format.bgr8
          and p.as_video_stream_profile().width() == width
          and p.as_video_stream_profile().height() == height)
    }, reverse=True)
    if not available:
      raise
    fps = available[0]
    usb = "?"
    for dev in rs.context().query_devices():
      if dev.supports(rs.camera_info.usb_type_descriptor):
        usb = dev.get_info(rs.camera_info.usb_type_descriptor)
    print(f"[pen observer] requested mode unavailable ({exc}); USB {usb} link "
          f"offers {width}x{height} at {available} FPS -> using @{fps}. "
          "Plug the camera into a USB 3 port for the full rate.")
    profile = pipeline.start(_make_cfg(fps))
  dev = profile.get_device()
  name = dev.get_info(rs.camera_info.name)
  sn = dev.get_info(rs.camera_info.serial_number)

  # The sensor that provides the Color stream: a dedicated RGB imager on the
  # D435 family, the Stereo Module (global shutter!) on the D405.
  color = None
  for s in dev.query_sensors():
    if any(p.stream_name() == "Color" for p in s.get_stream_profiles()):
      color = s
      break
  if color is None:
    color = dev.first_color_sensor()
  try:
    color.set_option(rs.option.enable_auto_exposure, 0)
    exposure_range = color.get_option_range(rs.option.exposure)
    # Exposure units differ per sensor: the D435 RGB imager counts in 100 µs
    # steps (range max 10000 = 1 s), the D405 stereo module in plain µs
    # (range max 165000). Detect from the range instead of assuming.
    unit_us = 1.0 if exposure_range.max > 20000 else 100.0
    wanted = float(cfg['capture']['exposure_time']) / unit_us
    exposure = min(max(wanted, exposure_range.min), exposure_range.max)
    color.set_option(rs.option.exposure, exposure)
    cfg['capture']['exposure_time'] = exposure * unit_us
    gain_range = color.get_option_range(rs.option.gain)
    gain = min(max(float(cfg['capture'].get('gain', gain_range.default)),
                   gain_range.min), gain_range.max)
    color.set_option(rs.option.gain, gain)
    print(f"[pen observer] exposure={exposure * unit_us:.0f}us gain={gain:g} "
          f"(auto exposure off; sensor '{color.get_info(rs.camera_info.name)}')")
    if control is not None:
      def set_exposure_us(us, _s=color, _r=exposure_range, _c=cfg, _u=unit_us):
        v = min(max(float(us) / _u, _r.min), _r.max)
        _s.set_option(rs.option.exposure, v)
        _c['capture']['exposure_time'] = v * _u
        return v * _u

      def set_gain(g, _s=color, _r=gain_range, _c=cfg):
        v = min(max(float(g), _r.min), _r.max)
        _s.set_option(rs.option.gain, v)
        _c['capture']['gain'] = v
        return v

      control["set_exposure_us"] = set_exposure_us
      control["set_gain"] = set_gain
      control["exposure_range_us"] = (exposure_range.min * unit_us,
                                      exposure_range.max * unit_us)
  except RuntimeError as exc:
    print(f"[pen observer] WARNING: could not set exposure/gain: {exc}")

  intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
  yaml_calibrated = float(cfg['intrinsics'].get('fx') or 0.0) > 0.0
  cfg['sensor'] = {'full_width': intr.width, 'full_height': intr.height}
  cfg['roi'] = {'offset_x': 0, 'offset_y': 0,
                'width': intr.width, 'height': intr.height}
  fast = cfg.get('fast_roi')
  if fast:
    # An ROI is a crop of the pixel grid it was drawn on; after a resolution
    # switch even an in-bounds ROI crops the wrong physical region. ROIs
    # saved before the resolution stamp existed are kept only when in bounds.
    saved_at = (fast.get('frame_width'), fast.get('frame_height'))
    stale = (saved_at != (None, None) and saved_at != (intr.width, intr.height))
    out_of_bounds = (fast['offset_x'] + fast['width'] > intr.width
                     or fast['offset_y'] + fast['height'] > intr.height)
    if stale or out_of_bounds:
      print(f"[pen observer] dropping fast_roi (saved for "
            f"{saved_at[0]}x{saved_at[1]}, stream is {intr.width}x{intr.height}); "
            "press 's' in the preview to reselect")
      cfg['fast_roi'] = None
  if yaml_calibrated:
    # A non-zero fx in the YAML is a deliberate calibration (e.g. from
    # scripts/calibrate_intrinsics_pen.py) — prefer it over factory values.
    i = cfg['intrinsics']
    print(f"[pen observer] {name} SN={sn}: using CALIBRATED yaml intrinsics "
          f"fx={i['fx']:.2f} fy={i['fy']:.2f} cx={i['cx']:.2f} cy={i['cy']:.2f} "
          f"(device factory fx={intr.fx:.2f} fy={intr.fy:.2f})")
  else:
    cfg['intrinsics'] = {'fx': intr.fx, 'fy': intr.fy, 'cx': intr.ppx, 'cy': intr.ppy}
    k1, k2, p1, p2, k3 = (list(intr.coeffs) + [0.0] * 5)[:5]
    cfg['distortion'] = {'k1': k1, 'k2': k2, 'p1': p1, 'p2': p2, 'k3': k3}
    print(f"[pen observer] {name} SN={sn}: fx={intr.fx:.2f} fy={intr.fy:.2f} "
          f"cx={intr.ppx:.2f} cy={intr.ppy:.2f} coeffs={[round(c, 5) for c in intr.coeffs]} "
          f"model={intr.model}")
  if "inverse" in str(intr.model) and any(abs(c) > 1e-9 for c in intr.coeffs):
    # inverse_brown_conrady coefficients undistort rather than distort; treating
    # them as plumb-bob adds a small reprojection bias. Chessboard-calibrate and
    # pin the result in the YAML via --camera-config if PnP residuals matter.
    print("[pen observer] NOTE: device reports inverse Brown-Conrady distortion; "
          "using coeffs as plumb-bob is approximate")

  def frames():
    nonlocal pipeline
    misses = 0
    resets = 0
    try:
      while True:
        try:
          frameset = pipeline.wait_for_frames(1000)
        except RuntimeError:
          misses += 1
          if misses in (5, 10) or misses % 50 == 0:
            print(f"[pen observer] no frame yet ({misses} timeouts)", flush=True)
          # A marginal link (bad cable/half-seated plug) can stall the data
          # path while the control path stays alive; a hardware reset reliably
          # revives it. Without this the observer wedges and the stream and
          # policy observations freeze mid-run.
          if misses >= 40:
            resets += 1
            if resets > 5:
              raise RuntimeError(
                "camera stopped delivering frames and did not recover after "
                "5 hardware resets — reseat or replace the USB cable") from None
            print(f"[pen observer] link stalled ~4 s; hardware reset "
                  f"{resets}/5 and reopening...", flush=True)
            try:
              pipeline.stop()
            except RuntimeError:
              pass
            try:
              for dev in rs.context().query_devices():
                dev.hardware_reset()
            except RuntimeError as exc:
              print(f"[pen observer] reset failed ({exc}); retrying grab", flush=True)
            time.sleep(5.0)
            pipeline = rs.pipeline()
            pipeline.start(_make_cfg(fps))
            misses = 0
          continue
        if misses:
          print(f"[pen observer] frames flowing after {misses} timeouts", flush=True)
          misses = 0
        resets = 0
        color_frame = frameset.get_color_frame()
        if not color_frame:
          continue
        bgr = np.asanyarray(color_frame.get_data())
        # Min-channel gray, same as the MVS path: white stays 255 while any
        # saturated colour collapses to ~0, separating dark tags cleanly.
        gray = np.minimum(np.minimum(bgr[:, :, 0], bgr[:, :, 1]), bgr[:, :, 2])
        yield np.ascontiguousarray(gray), None
    finally:
      try:
        pipeline.stop()
      except RuntimeError:
        pass

  return frames()


def _oak_source(cfg, target_fps=90.0, serial=None, control=None):
  """Luxonis OAK (DepthAI) color stream behind the same (gray, truth) surface.

  Picks the highest sensor FPS at or below ``target_fps``, ISP-downscales to the
  YAML resolution for bandwidth/rate, loads the on-EEPROM factory intrinsics +
  distortion into ``cfg`` (no manual calibration), and exposes live
  ``set_exposure_us`` / ``set_gain`` through ``control``. Manual exposure is
  fixed (not auto) so tag contrast does not float mid-run.
  """
  import depthai as dai

  want_fps = float(target_fps)

  # Pick the sensor resolution from the YAML height, and read the device's own
  # max fps for it so the request is honestly clamped (the OV9782 global-shutter
  # color sensor does 720p@143, 800p@130). Global shutter + short exposure is
  # exactly what stops fast-spinning tags from blurring or shearing, so run at
  # native resolution (no ISP downscale) to keep the most pixels on each tag.
  res_map = {800: (dai.ColorCameraProperties.SensorResolution.THE_800_P, 1280, 800),
             720: (dai.ColorCameraProperties.SensorResolution.THE_720_P, 1280, 720)}
  res_enum, width, height = res_map.get(int(cfg['sensor']['full_height']),
                                        res_map[720])

  try:
    avail = dai.Device.getAllAvailableDevices()
  except Exception as exc:
    raise RuntimeError(f"depthai enumeration failed: {exc}") from exc
  if not avail:
    raise RuntimeError("no OAK device found (permission/udev? or replug USB3)")
  # Clamp the requested fps to the sensor's advertised max at this resolution.
  sensor_max = want_fps
  try:
    with dai.Device() as probe:
      for c in probe.getConnectedCameraFeatures():
        for cc in c.configs:
          if cc.width == width and cc.height == height:
            sensor_max = max(cc.maxFps, 1.0)
  except Exception:
    pass
  fps = min(want_fps, sensor_max)

  pipeline = dai.Pipeline()
  cam = pipeline.create(dai.node.ColorCamera)
  cam.setBoardSocket(dai.CameraBoardSocket.CAM_A)
  cam.setResolution(res_enum)
  cam.setInterleaved(False)
  cam.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
  cam.setFps(fps)
  cam.initialControl.setManualExposure(
      int(cfg['capture']['exposure_time']),
      int(cfg['capture'].get('gain', 400)) or 400)  # iso ~ gain

  xout = pipeline.create(dai.node.XLinkOut)
  xout.setStreamName("video")
  xout.input.setBlocking(False)
  xout.input.setQueueSize(2)  # drop stale frames; we always want the newest
  cam.video.link(xout.input)

  xin = pipeline.create(dai.node.XLinkIn)
  xin.setStreamName("control")
  xin.out.link(cam.inputControl)

  print(f"[pen observer] starting OAK {width}x{height} @ {fps:.0f} fps "
        f"(sensor max {sensor_max:.0f})...")
  device = dai.Device(pipeline)
  usb = str(device.getUsbSpeed())
  print(f"[pen observer] OAK {device.getMxId()} on {usb}, {width}x{height} @ {fps:.0f} fps "
        "(OV9782 global shutter)")
  if "SUPER" not in usb:
    print("[pen observer] NOTE: OAK not on USB3 SUPER — bandwidth caps fps; use a USB3 port")

  # Factory intrinsics for the ISP output size, straight off the device EEPROM.
  try:
    calib = device.readCalibration()
    K = np.array(calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A,
                                           resizeWidth=width, resizeHeight=height))
    d = [float(x) for x in calib.getDistortionCoefficients(dai.CameraBoardSocket.CAM_A)]
    cfg['intrinsics'] = {'fx': float(K[0, 0]), 'fy': float(K[1, 1]),
                         'cx': float(K[0, 2]), 'cy': float(K[1, 2])}
    k = d + [0.0] * 5
    cfg['distortion'] = {'k1': k[0], 'k2': k[1], 'p1': k[2], 'p2': k[3], 'k3': k[4]}
    # The OAK's 127-deg lens uses the 8-term rational model; carry ALL terms so
    # OpenCV undistorts correctly. The 5-term plumb-bob above is only for
    # display/compat — get_dist_coeffs prefers this full vector.
    n = len(d)
    if n in (8, 12, 14):
        cfg['distortion_coeffs'] = d
    print(f"[pen observer] OAK distortion ({n}-term "
          f"{'rational' if n >= 8 else 'plumb-bob'}): "
          f"{[round(x, 3) for x in d[:8]]}")
    cfg['sensor'] = {'full_width': width, 'full_height': height}
    cfg['roi'] = {'offset_x': 0, 'offset_y': 0, 'width': width, 'height': height}
    cfg['fast_roi'] = None
    print(f"[pen observer] OAK factory intrinsics fx={K[0,0]:.1f} fy={K[1,1]:.1f} "
          f"cx={K[0,2]:.1f} cy={K[1,2]:.1f}")
  except Exception as exc:
    print(f"[pen observer] WARNING: OAK calibration read failed ({exc}); "
          "using YAML intrinsics")

  q = device.getOutputQueue("video", maxSize=2, blocking=False)
  ctrl_q = device.getInputQueue("control")

  if control is not None:
    def set_exposure_us(us, _q=ctrl_q, _c=cfg):
      us = int(max(20, min(float(us), 33000)))
      c = dai.CameraControl()
      c.setManualExposure(us, int(_c['capture'].get('gain', 200)) or 200)
      _q.send(c)
      _c['capture']['exposure_time'] = us
      return us

    def set_gain(g, _q=ctrl_q, _c=cfg):
      iso = int(max(100, min(float(g), 1600)))
      c = dai.CameraControl()
      c.setManualExposure(int(_c['capture']['exposure_time']), iso)
      _q.send(c)
      _c['capture']['gain'] = iso
      return iso

    control["set_exposure_us"] = set_exposure_us
    control["set_gain"] = set_gain
    control["exposure_range_us"] = (20, 33000)

  def frames():
    # Block for the next frame instead of busy-polling: get() waits on the
    # device queue, so there is no inter-frame "miss" to log. A real stall is
    # a get() that times out, which raises and is surfaced.
    stalls = 0
    try:
      while True:
        try:
          pkt = q.get()
        except RuntimeError:
          stalls += 1
          if stalls in (1, 5) or stalls % 50 == 0:
            print(f"[pen observer] OAK frame wait timed out ({stalls})", flush=True)
          continue
        if stalls:
          print(f"[pen observer] OAK frames flowing again after {stalls} stalls",
                flush=True)
          stalls = 0
        bgr = pkt.getCvFrame()
        gray = np.minimum(np.minimum(bgr[:, :, 0], bgr[:, :, 1]), bgr[:, :, 2])
        yield np.ascontiguousarray(gray), None
    finally:
      device.close()

  return frames()


def _camera_frames(cfg):
  """Hikvision MVS grab loop — copied from the cube observer that ran on this rig.

  Kept line-for-line rather than rewritten, because every step here was paid
  for on real hardware:

  * ``MvCamera.MV_CC_Initialize()`` before enumerating, ``MV_CC_Finalize()``
    on the way out. Skipping the first one is how you get a process that
    opens the device, prints its settings, and then hangs with no image.
  * ``TriggerMode = OFF`` — a camera left in trigger mode waits forever for a
    trigger nobody sends.
  * ``PixelFormat = BayerGB8`` read with ``string_at`` and demosaiced. The
    buffer is a raw Bayer plane, not gray.
  * min-channel gray rather than ``COLOR_BGR2GRAY``: white stays 255 while
    any colour collapses to ~0, which is what separates dark tags cleanly.
  """
  mvs = os.environ.get("MVS_PYTHON_PATH", "/opt/MVS/Samples/64/Python")
  if not os.path.isdir(os.path.join(mvs, "MvImport")):
    raise RuntimeError(
        f"MvImport not found at {mvs}/MvImport. Install the Hikvision MVS SDK "
        "(https://www.hikrobotics.com) or set MVS_PYTHON_PATH. For bench work "
        "without a camera use --source video <file>.")
  sys.path.insert(0, mvs)
  from ctypes import POINTER, cast, string_at

  import cv2
  from lib.camera_config import setup_camera_capture, setup_camera_roi
  from MvImport.MvCameraControl_class import (  # type: ignore
    MV_CC_DEVICE_INFO,
    MV_CC_DEVICE_INFO_LIST,
    MV_FRAME_OUT,
    MV_GIGE_DEVICE,
    MV_TRIGGER_MODE_OFF,
    MV_USB_DEVICE,
    MV_ACCESS_Exclusive,
    MvCamera,
    PixelType_Gvsp_BayerGB8,
  )

  print("[pen observer] initializing camera...")
  MvCamera.MV_CC_Initialize()
  devs = MV_CC_DEVICE_INFO_LIST()
  MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, devs)
  if devs.nDeviceNum == 0:
    MvCamera.MV_CC_Finalize()
    raise RuntimeError("No camera found!")

  cam = MvCamera()
  dev = cast(devs.pDeviceInfo[0], POINTER(MV_CC_DEVICE_INFO)).contents
  cam.MV_CC_CreateHandle(dev)
  cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)
  cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)
  cam.MV_CC_SetEnumValue("PixelFormat", PixelType_Gvsp_BayerGB8)
  setup_camera_capture(cam, cfg)
  setup_camera_roi(cam, cfg)
  cam.MV_CC_StartGrabbing()
  print("[pen observer] camera ready!")

  out = MV_FRAME_OUT()
  misses = 0
  try:
    while True:
      ret = cam.MV_CC_GetImageBuffer(out, 100)
      if ret != 0:
        # The cube observer just `continue`d here. Say something instead: a
        # silent retry loop makes a dead camera look exactly like a camera
        # that is simply not pointed at the pen.
        misses += 1
        if misses in (10, 50) or misses % 200 == 0:
          print(f"[pen observer] no frame yet ({misses} timeouts, "
                f"last ret=0x{ret & 0xffffffff:x})", flush=True)
        continue
      if misses:
        print(f"[pen observer] frames flowing after {misses} timeouts", flush=True)
        misses = 0
      nH = out.stFrameInfo.nHeight
      nW = out.stFrameInfo.nWidth
      data = string_at(out.pBufAddr, out.stFrameInfo.nFrameLen)
      bayer = np.frombuffer(data, dtype=np.uint8).reshape(nH, nW)
      bgr = cv2.cvtColor(bayer, cv2.COLOR_BayerGB2BGR)
      gray = np.minimum(np.minimum(bgr[:, :, 0], bgr[:, :, 1]), bgr[:, :, 2])
      cam.MV_CC_FreeImageBuffer(out)
      yield gray.copy(), None
  finally:
    cam.MV_CC_StopGrabbing()
    cam.MV_CC_CloseDevice()
    cam.MV_CC_DestroyHandle()
    MvCamera.MV_CC_Finalize()


if __name__ == "__main__":
  raise SystemExit(main())
