# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""The pen pose must survive an end block seated at any roll about the shaft.

The heads are pressed onto the shaft and get re-seated between sessions, so a
rigid two-block layout is wrong by an arbitrary roll. Rendered here: the shipped
tags through a known moving pose, with the bottom head rolled. The estimator —
given only the shipped layout — has to recover the shaft axis and the roll.
"""
from __future__ import annotations

import copy
import math

import cv2
import numpy as np
import pytest
from lib.pen_pose import PenPoseEstimator, PenTagLayout

# 848x480 colour stream of the bench camera: tags land at ~18 px, the regime
# where the old single-block choice wobbled.
K = np.array([[435.3, 0.0, 427.6], [0.0, 434.7, 248.1], [0.0, 0.0, 1.0]])
DIST = np.array([-0.0528, 0.0582, -0.0002, 0.0013, -0.0196])
WIDTH, HEIGHT = 848, 480


def _artwork(layout: PenTagLayout, tid: int, cell: int = 40) -> np.ndarray:
    """A printed tag: black ring, white ring, 4x4 data with every bit flipped."""
    core = cv2.aruco.generateImageMarker(layout.dictionary, tid, 6 * cell)
    img = np.zeros((8 * cell, 8 * cell), np.uint8)
    img[cell:7 * cell, cell:7 * cell] = 255
    img[2 * cell:6 * cell, 2 * cell:6 * cell] = 255 - core[cell:5 * cell, cell:5 * cell]
    return img


def _pen_with_rolled_head(shipped: PenTagLayout, roll_deg: float) -> PenTagLayout:
    c, s = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    roll = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    built = copy.copy(shipped)
    built.corners = {t: (corners @ roll.T if shipped.block_of(t) == "bottom" else corners)
                     for t, corners in shipped.corners.items()}
    return built


def _render(built: PenTagLayout, shipped: PenTagLayout, rotation, tvec, rng) -> np.ndarray:
    canvas = np.full((HEIGHT, WIDTH), 235, np.uint8)
    visible = []
    for tid, corners in built.corners.items():
        cam = corners @ rotation.T + tvec
        normal = np.cross(cam[1] - cam[0], cam[2] - cam[1])
        normal /= np.linalg.norm(normal)
        centre = cam.mean(axis=0)
        if float(normal @ centre / np.linalg.norm(centre)) < 0.25:
            continue  # facing away from the camera
        uv = cv2.projectPoints(corners, cv2.Rodrigues(rotation)[0], tvec, K, DIST)[0]
        visible.append((centre[2], tid, uv.reshape(4, 2).astype(np.float32)))
    for _, tid, uv in sorted(visible, reverse=True):
        art = _artwork(shipped, tid)
        cell = art.shape[0] // 8
        src = np.float32([[cell, cell], [7 * cell, cell], [7 * cell, 7 * cell], [cell, 7 * cell]])
        warp_to = cv2.getPerspectiveTransform(src, uv)
        warped = cv2.warpPerspective(art, warp_to, (WIDTH, HEIGHT), borderValue=235,
                                     flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.full(art.shape, 255, np.uint8), warp_to,
                                   (WIDTH, HEIGHT), borderValue=0)
        canvas[mask > 128] = warped[mask > 128]
    noisy = cv2.GaussianBlur(canvas, (0, 0), 0.7).astype(np.float32)
    noisy += rng.normal(0.0, 4.0, canvas.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("roll_deg", [0.0, 137.0, 180.0])
def test_shaft_axis_survives_a_rolled_head(roll_deg: float) -> None:
    shipped = PenTagLayout()
    built = _pen_with_rolled_head(shipped, roll_deg)
    estimator = PenPoseEstimator(K, DIST, layout=PenTagLayout(), min_tags=1)
    rng = np.random.default_rng(1)

    axis_err, origin_err, modes = [], [], set()
    for step in range(60):
        t = step * 0.04
        axis = np.array([math.cos(t * 0.7), math.sin(t * 0.5), 0.4])
        axis /= np.linalg.norm(axis)
        rotation = cv2.Rodrigues(axis * (0.9 + 0.5 * math.sin(t)))[0]
        tvec = np.array([0.02 * math.cos(t), 0.02 * math.sin(t), 0.34])
        pose = estimator.estimate(_render(built, shipped, rotation, tvec, rng))
        assert pose is not None, f"no pose at step {step}: {estimator.last_rejection}"
        solved = cv2.Rodrigues(pose.rvec)[0]
        axis_err.append(math.degrees(math.acos(
            float(np.clip(solved[:, 2] @ rotation[:, 2], -1.0, 1.0)))))
        origin_err.append(float(np.linalg.norm(pose.pos - tvec)))
        modes.add(estimator.last_mode)

    # Both blocks were in view for part of the motion and were solved together.
    assert "joint" in modes
    assert max(axis_err) < 4.0
    assert float(np.percentile(axis_err, 95)) < 1.5
    assert float(np.percentile(origin_err, 95)) < 0.004
    # The roll of the head is measured, not assumed.
    measured = estimator.block_roll_deg
    assert measured is not None
    assert abs((measured - roll_deg + 180.0) % 360.0 - 180.0) < 3.0
