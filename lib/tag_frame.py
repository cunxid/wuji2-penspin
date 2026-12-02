# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Transform wrist-tag poses into the physical Wuji Hand 2 wrist frame.

Positions use metres and quaternions use (w, x, y, z)."""

from __future__ import annotations

import os

import numpy as np

from lib.math_utils import normalize_quat, quat_apply, quat_mul

# Calibrated wrist-tag pose in the physical wrist frame, metres and wxyz.
# These defaults describe the OFFICIAL wrist-mount tag placement. A rig that
# mounts the tag elsewhere (e.g. on the base station) must recalibrate: put
# the measured values in config/tag_frame.yaml (written by the dashboard's
# tag-calibration Save button) and every consumer — runtime, scene mount, and
# camera overlay — picks them up on next start.
TAG_IN_PALM_POS = np.array([-0.00300004, 0.037157842, 0.0632369])
TAG_IN_PALM_QUAT = np.array([0.5, -0.5, -0.5, -0.5])

TAG_FRAME_CONFIG = os.path.join(
  os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
  "config", "tag_frame.yaml")


def _load_override() -> None:
  """Apply config/tag_frame.yaml on import when present."""
  global TAG_IN_PALM_POS, TAG_IN_PALM_QUAT
  if not os.path.exists(TAG_FRAME_CONFIG):
    return
  import yaml
  with open(TAG_FRAME_CONFIG) as f:
    cfg = yaml.safe_load(f) or {}
  tip = cfg.get("tag_in_palm") or {}
  pos, quat = tip.get("pos"), tip.get("quat")
  if pos is None or quat is None:
    raise ValueError(f"{TAG_FRAME_CONFIG} must define tag_in_palm.pos and .quat")
  TAG_IN_PALM_POS = np.asarray(pos, dtype=np.float64)
  TAG_IN_PALM_QUAT = normalize_quat(np.asarray(quat, dtype=np.float64))
  print(f"[tag_frame] calibration override loaded from {TAG_FRAME_CONFIG}: "
        f"pos={TAG_IN_PALM_POS.tolist()} quat={TAG_IN_PALM_QUAT.tolist()}")


_load_override()


def quat_conj(q: np.ndarray) -> np.ndarray:
  return np.asarray(q, dtype=np.float64) * np.array([1.0, -1.0, -1.0, -1.0])


def palm_in_tag() -> tuple[np.ndarray, np.ndarray]:
  """Inverse of TAG_IN_PALM: the palm pose expressed in the wrist-tag frame.

  This is the mount the deploy scene applies to the palm body (the scene world
  IS the wrist-tag frame), kept derived so the scene, the policy's pen_in_palm
  lift, and the camera overlay cannot disagree after a recalibration.
  """
  q_inv = normalize_quat(quat_conj(TAG_IN_PALM_QUAT))
  pos = -quat_apply(q_inv, TAG_IN_PALM_POS)
  return pos, q_inv


def save_tag_calibration(palm_pos_tag: np.ndarray, palm_quat_tag: np.ndarray) -> str:
  """Persist a palm-in-tag pose (the overlay's adjusted mount) as TAG_IN_PALM.

  Written atomically (tmp file + os.replace, like detection_roi.save_selection):
  _load_override raises at import on a malformed file, so a truncated write —
  e.g. the observer killed mid-save — would otherwise brick every subsequent
  observer/runtime start until the file is hand-deleted.
  """
  import tempfile

  import yaml
  global TAG_IN_PALM_POS, TAG_IN_PALM_QUAT
  q_inv = normalize_quat(quat_conj(np.asarray(palm_quat_tag, dtype=np.float64)))
  tag_pos = -quat_apply(q_inv, np.asarray(palm_pos_tag, dtype=np.float64))
  payload = {"tag_in_palm": {
    "pos": [float(v) for v in tag_pos],
    "quat": [float(v) for v in q_inv],
  }}
  fd, temporary = tempfile.mkstemp(prefix=".tag_frame-", suffix=".yaml",
                                   dir=os.path.dirname(TAG_FRAME_CONFIG))
  try:
    with os.fdopen(fd, "w") as stream:
      yaml.safe_dump(payload, stream, sort_keys=False)
      stream.flush()
      os.fsync(stream.fileno())
    os.replace(temporary, TAG_FRAME_CONFIG)
  finally:
    if os.path.exists(temporary):
      os.unlink(temporary)
  # Keep this process's view current: palm_in_tag() (the overlay's Reset
  # baseline) must reflect what was just persisted, not the import-time value.
  TAG_IN_PALM_POS = tag_pos
  TAG_IN_PALM_QUAT = q_inv
  return TAG_FRAME_CONFIG

# Physical wrist marker; shared by the camera preview and deployment scene.
WORLD_TAG_ID = 0
WORLD_TAG_SIZE_M = 0.0504  # black-square edge

# OpenCV marker axes need a half-turn about Z to match the calibrated wrist-tag frame.
WRIST_AXES_IN_OPENCV_TAG = np.diag([-1.0, -1.0, 1.0])

# Hand root in the viewer world (palm-up mount). Viewer-only: policy
# observations remain local to the physical hand2 wrist.
ROOT_POS = np.array([0.0, 0.0, 0.5])
ROOT_QUAT = np.array([0.70710678, 0.0, -0.70710678, 0.0])


def pen_in_palm(
  pen_pos_tag: np.ndarray, pen_quat_tag: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
  """Lift a tag-frame pen pose into the hand2 wrist used by the policy.

  Args:
    pen_pos_tag: (3,) pen position in the wrist-tag frame, metres.
    pen_quat_tag: (4,) pen orientation in the wrist-tag frame, (w,x,y,z).

  Returns:
    (pos(3,), quat(4,)) in the hand2 wrist frame — exactly what runtime/obs.py
    consumes as object_local_pos / object_local_quat_wxyz.
  """
  pos = TAG_IN_PALM_POS + quat_apply(
    TAG_IN_PALM_QUAT, np.asarray(pen_pos_tag, dtype=np.float64)
  )
  quat = quat_mul(TAG_IN_PALM_QUAT, np.asarray(pen_quat_tag, dtype=np.float64))
  n = np.linalg.norm(quat)
  if n < 1e-9:
    raise ValueError(f"degenerate pen quaternion: {pen_quat_tag}")
  return pos, quat / n


# ───────── scene-frame helpers ───────────────────────────────────────────
# The functions below are pure SE(3) geometry used by runtime/viz.py to lift a
# palm-local pose into the rendered scene.


def compose(
  a_pos: np.ndarray,
  a_quat: np.ndarray,
  b_pos: np.ndarray,
  b_quat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
  """SE(3) compose A∘B (poses as local→world transforms, wxyz quat).

  world = A applied to B:  pos = a_pos + R(a_quat)·b_pos,
                           quat = a_quat ⊗ b_quat.
  """
  a_pos = np.asarray(a_pos, dtype=np.float64)
  b_pos = np.asarray(b_pos, dtype=np.float64)
  a_quat = normalize_quat(a_quat)
  b_quat = normalize_quat(b_quat)
  out_pos = a_pos + quat_apply(a_quat, b_pos)
  out_quat = normalize_quat(quat_mul(a_quat, b_quat))
  return out_pos, out_quat


def lift_wrist_local_to_scene(
  local_pos: np.ndarray,
  local_quat: np.ndarray,
  scene_palm_pos: np.ndarray,
  scene_palm_quat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
  """Lift a wrist-local pose using the palm pose queried from the viewer model."""
  return compose(scene_palm_pos, scene_palm_quat, local_pos, local_quat)
