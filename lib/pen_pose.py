# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Pen pose from ArUco tags: detection -> multi-tag PnP -> pen body pose.

The default 1x2 pen uses all 18 source patterns in a dedicated codebook. IDs
are local source-patch indices, not predefined ArUco IDs. Their 3D corners come
from ``config/pen_tags.json``, measured from the delivered MuJoCo model by
``tools/gen_pen_tags_1x2.py``.

Source artwork has a black outer ring, white inner border and 4x4 data. The
codebook stores black data as logical 1, so detectInvertedMarker must be set.
No predefined dictionary lookup or bit correction is used for the source pen.
Consistent tags constrain one rigid-body PnP solve; unrelated background tags
are excluded by whole-marker consensus if the all-tag fit fails. A single small pattern
does not provide a reliable out-of-plane rotation on its own.

Frame: the pen body frame of ``pen_tracking.xml`` — origin at the shaft
midpoint, +Z toward A_top. The delivered asset is 250 mm long.
"""
from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from lib.config_loader import CONFIG_DIR
from lib.math_utils import quat_from_matrix
from lib.source_patterns import DICTIONARY_NAME, make_dictionary

_DEFAULT_TAGS = os.path.join(CONFIG_DIR, "pen_tags.json")


@dataclass(frozen=True)
class PenPose:
    """One solved pose. ``quat`` is (w,x,y,z), matching the inference side."""

    pos: np.ndarray          # (3,) pen origin in camera frame, metres
    quat: np.ndarray         # (4,) pen orientation in camera frame, (w,x,y,z)
    rvec: np.ndarray         # (3,) Rodrigues, as solvePnP returned it
    tvec: np.ndarray         # (3,)
    tag_ids: tuple[int, ...]  # tags that contributed
    reproj_px: float         # RMS reprojection error over the used corners
    coplanar: bool           # every contributing tag lay on one cube face
    ambiguous: bool = False  # multiple visible planar solutions fit similarly

    @property
    def num_tags(self) -> int:
        return len(self.tag_ids)


class PenTagLayout:
    """Tag corners and preview geometry in the pen body frame."""

    def __init__(self, path: str | None = None):
        self.path = path or _DEFAULT_TAGS
        with open(self.path) as f:
            raw = json.load(f)
        self.dictionary_name = raw["dictionary"]
        self.custom_dictionary = raw["custom_dictionary"]
        if self.dictionary_name != DICTIONARY_NAME or self.custom_dictionary["marker_size"] != 4:
            raise ValueError("unsupported source dictionary format")
        patterns = self.custom_dictionary["patterns"]
        if [p["id"] for p in patterns] != list(range(len(patterns))):
            raise ValueError("source pattern IDs must be contiguous local indices")
        if {str(p["id"]) for p in patterns} != set(raw["tags"]):
            raise ValueError("source codebook and tag geometry IDs differ")
        self.dictionary, _ = make_dictionary([p["bits"] for p in patterns])
        self.inverted = bool(raw["inverted_markers"])
        self.tag_size = float(raw["tag_size_m"])
        self.total_length = float(raw["pen_total_length_m"])
        self.error_correction_rate = float(raw["error_correction_rate"])
        self.shaft_half_length = float(raw["shaft_half_length_m"])
        self.shaft_radius = float(raw["shaft_radius_m"])
        self.box_centers = {k: np.asarray(v, dtype=np.float64)
                            for k, v in raw["box_centers_m"].items()}
        self.box_half_sizes = {k: np.asarray(v, dtype=np.float64)
                               for k, v in raw["box_half_sizes_m"].items()}
        # id -> (4,3) corners, in cv2.aruco's corner order
        self.corners: dict[int, np.ndarray] = {
            int(k): np.asarray(v["corners_m"], dtype=np.float64)
            for k, v in raw["tags"].items()
        }
        self.face_normal: dict[int, str] = {
            int(k): v["face_normal"] for k, v in raw["tags"].items()}
        for tid, c in self.corners.items():
            if c.shape != (4, 3):
                raise ValueError(f"tag {tid}: corners must be (4,3), got {c.shape}")

    def __len__(self) -> int:
        return len(self.corners)

    def block_of(self, tid: int) -> str:
        """End block a tag sits on: 'top' (+Z end, A_top) or 'bottom' (-Z end)."""
        return "top" if float(self.corners[tid][:, 2].mean()) >= 0.0 else "bottom"

    def block_center(self, block: str) -> np.ndarray:
        """Centre of an end block on the shaft axis, pen body frame."""
        name = "A_top" if block == "top" else "A_bottom"
        if name in self.box_centers:
            return self.box_centers[name]
        z = [c[:, 2].mean() for t, c in self.corners.items() if self.block_of(t) == block]
        return np.array([0.0, 0.0, float(np.mean(z)) if z else 0.0])

    def outward_normals_for(self, ids):
        # True plane normals from the corner geometry, oriented by the face
        # label's sign. The labels alone are axis-aligned and go stale when a
        # measured layout correction tilts a block (e.g. a threaded end block
        # seated a few degrees off): the facing test then rejects patterns the
        # camera plainly sees.
        cache = self.__dict__.get("_outward")
        if cache is None or cache[0] is not self.corners:
            table = {}
            for tid, c in self.corners.items():
                n = np.cross(c[1] - c[0], c[2] - c[0])
                n /= np.linalg.norm(n)
                face = self.face_normal[tid]
                axis = np.zeros(3)
                axis["XYZ".index(face[1])] = 1 if face[0] == "+" else -1
                table[tid] = n if float(np.dot(n, axis)) >= 0 else -n
            # Keyed on the corners dict so a layout whose corners are swapped
            # out (tests, corrections) never reads stale normals.
            cache = self.__dict__["_outward"] = (self.corners, table)
        return np.stack([cache[1][tid] for tid in ids])


class PenPoseEstimator:
    """Detect the pen's tags in an image and solve one rigid-body pose.

    ``camera_matrix`` (3,3) and ``dist_coeffs`` are the usual OpenCV intrinsics.
    """

    def __init__(self, camera_matrix, dist_coeffs, *, layout: PenTagLayout | None = None,
                 min_tags: int = 2, max_reproj_px: float = 4.0):
        self.layout = layout or PenTagLayout()
        self.K = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
        self.dist = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
        self.min_tags = int(min_tags)
        self.max_reproj_px = float(max_reproj_px)

        params = cv2.aruco.DetectorParameters()
        # The physical tags can be small, oblique, and close to the image edge.
        # Relax geometry/threshold search without accepting more corrupt bits.
        params.minMarkerPerimeterRate = 0.015
        params.minDistanceToBorder = 1
        params.adaptiveThreshWinSizeMax = 53
        params.adaptiveThreshWinSizeStep = 10
        params.adaptiveThreshConstant = 5
        # THE line that makes these tags detectable at all — see module docstring.
        params.detectInvertedMarker = self.layout.inverted
        params.errorCorrectionRate = self.layout.error_correction_rate
        # Small camera tags have blurred cell boundaries. Decode a larger
        # canonical patch and vote only on each cell's centre, rather than
        # mixing neighbouring black/white cells. Keep the codebook's strict
        # bit matching: improving sampling must not increase ID correction.
        params.perspectiveRemovePixelPerCell = 8
        params.perspectiveRemoveIgnoredMarginPerCell = 0.30
        # The white border of a small inverted marker is close to its inner bits,
        # so the SUBPIX window can be pulled by bit patterns and lighting changes.
        # Fit corners from the border contour to reduce frame-to-frame drift;
        # do not apply temporal smoothing.
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_CONTOUR
        self._detector = cv2.aruco.ArucoDetector(
            self.layout.dictionary, params)
        fallback_params = self._detector.getDetectorParameters()
        fallback_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self._contour_fallback = cv2.aruco.ArucoDetector(
            self.layout.dictionary, fallback_params)
        self.contour_fallbacks = 0
        self._last_rvec: np.ndarray | None = None
        self._last_tvec: np.ndarray | None = None
        self._last_inlier_ids: tuple[int, ...] = ()
        self.rejected_reproj = 0
        self.coplanar_solves = 0
        self.rejected_visibility = 0
        self.last_rejection = ""
        self.last_ignored_ids: tuple[int, ...] = ()
        self.last_detection = None
        self.last_detect_ms = 0.0
        self.consensus_calls = 0
        self.consensus_fast = 0
        self.consensus_full = 0
        self.rejected_appearance = 0
        self.last_inlier_indices: tuple[int, ...] = ()
        self._missed = 0
        # Two-block model. The end blocks are each rigid, but the head pressed
        # onto the shaft is re-seated at an arbitrary roll (measured ~180 deg
        # one day, ~0 the next), so the blocks are solved separately and fused
        # on what the policy consumes: the shaft axis through both block
        # centres. _last_block keeps a warm start per block; block_roll is the
        # running estimate of the bottom head's roll relative to the top.
        self._last_block: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._roll_samples: deque[float] = deque(maxlen=90)
        self.block_roll: float | None = None
        self.last_mode = ""
        self.last_roi = None
        self._roi_uv: np.ndarray | None = None  # pen ends + centre, last solve
        self._roi_motion = 40.0                 # px those points moved, last frame
        self.fused_solves = 0
        self.single_solves = 0

    def detect(self, gray: np.ndarray, roi=None, scale: int = 1):
        """Return tags in ROI, with corner coordinates in the original frame.

        ``scale`` > 1 cubic-upsamples the crop first. At 848x480 the pen tags
        are 13-19 px wide (about 2 px per cell), below what the ArUco decoder
        reads reliably; a 2x cubic crop raised recall on the far block from
        17% to 85% and costs less than a full-frame pass. Bilinear does not
        help — the gain comes from the cubic kernel's sharper cell edges.
        """
        x, y, width, height = roi if roi is not None else (0, 0, gray.shape[1], gray.shape[0])
        image = np.ascontiguousarray(gray[y:y + height, x:x + width])
        if scale > 1:
            image = cv2.resize(image, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_CUBIC)
        try:
            corners, ids, _ = self._detector.detectMarkers(image)
        except cv2.error as exc:
            # OpenCV 5 contour refinement can assert on a degenerate edge.
            # Retry only that failure and only this frame; all border, ID,
            # visibility and reprojection checks below still apply.
            if ("_interpolate2Dline" not in str(exc)
                    or "nContours.size() >= 2" not in str(exc)):
                raise
            self.contour_fallbacks += 1
            corners, ids, _ = self._contour_fallback.detectMarkers(image)
        if ids is None:
            return [], []
        keep_ids, keep_px = [], []
        for quad, tid in zip(corners, ids.flatten(), strict=True):
            t = int(tid)
            if t in self.layout.corners:
                local = quad[0].astype(np.float64)
                if (self.layout.inverted
                        and not self._source_border_matches(image, local, t)):
                    self.rejected_appearance += 1
                    continue
                # Back to original-frame pixels. cv2.resize maps pixel centres
                # as src = (dst + 0.5) / scale - 0.5.
                keep_ids.append(t)
                keep_px.append((local + 0.5) / scale - 0.5 + np.array([x, y]))
        return keep_ids, keep_px

    def _source_border_matches(self, gray, quad, tid):
        """Source tags require a WHITE inner border and dark logical-one cells.

        OpenCV's detectInvertedMarker accepts both polarities. A conventional
        black-border pattern on a keyboard must not pass as our inverted print.
        Sample cell interiors to tolerate blurred edges and perspective.
        """
        target = np.float32([[0, 0], [48, 0], [48, 48], [0, 48]])
        homography = cv2.getPerspectiveTransform(np.float32(quad), target)
        patch = cv2.warpPerspective(gray, homography, (48, 48))
        cells = patch.reshape(6, 8, 6, 8).transpose(0, 2, 1, 3)
        values = np.median(cells[:, :, 2:6, 2:6], axis=(2, 3))
        border = np.concatenate((values[0], values[-1], values[1:-1, 0], values[1:-1, -1]))
        bits = np.asarray(self.layout.custom_dictionary['patterns'][tid]['bits'], dtype=bool)
        white, black = np.median(border), np.median(values[1:5, 1:5][bits])
        return bool(white - black >= 15. and np.mean(border > (white + black)/2.) >= .8)

    def _candidates(self, obj, img, coplanar, warm=None):
        """Cold hypotheses every frame, plus a warm solve; no pose averaging.

        ``warm`` is an (rvec, tvec) start for the iterative solve; the last
        published pose when omitted. Block solves pass that block's own last
        solution, because the bottom block's frame is rolled about the shaft.
        """
        if warm is None and self._last_rvec is not None:
            warm = (self._last_rvec, self._last_tvec)
        seeds = []
        if coplanar:
            # IPPE expects an exact XY plane. Map the observed face into one,
            # then convert BOTH solutions back into the pen body frame.
            origin = obj.mean(axis=0)
            _, _, vt = np.linalg.svd(obj-origin, full_matrices=False)
            basis = np.column_stack((vt[0], vt[1], np.cross(vt[0], vt[1])))
            plane = np.ascontiguousarray((obj-origin) @ basis)
            plane[:, 2] = 0.0
            result = cv2.solvePnPGeneric(plane, img, self.K, self.dist,
                                        flags=cv2.SOLVEPNP_IPPE)
            if result[0]:
                for rv, tv in zip(result[1], result[2], strict=True):
                    rotation = cv2.Rodrigues(rv)[0] @ basis.T
                    seeds.append((cv2.Rodrigues(rotation)[0],
                                  (tv.reshape(3)-rotation @ origin).reshape(3, 1)))
        # SQPNP remains a cold-start/fallback candidate, including multi-face views.
        result = cv2.solvePnPGeneric(obj, img, self.K, self.dist,
                                    flags=cv2.SOLVEPNP_SQPNP)
        if result[0]:
            seeds.extend(zip(result[1], result[2], strict=True))
        candidates = []
        for rv, tv in seeds:
            candidates.append((rv.copy(), tv.copy()))
            try:
                ok, refined_r, refined_t = cv2.solvePnP(
                    obj, img, self.K, self.dist, rvec=rv.copy(), tvec=tv.copy(),
                    useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
            except cv2.error:
                continue
            if ok:
                candidates.append((refined_r, refined_t))
        if warm is not None:
            # Only the current image's refined solve is a candidate. Returning
            # the previous pose itself would stick until its pixel error grew.
            try:
                ok, rv, tv = cv2.solvePnP(
                    obj, img, self.K, self.dist,
                    rvec=np.asarray(warm[0], dtype=np.float64).reshape(3, 1).copy(),
                    tvec=np.asarray(warm[1], dtype=np.float64).reshape(3, 1).copy(),
                    useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
                if ok:
                    candidates.append((rv, tv))
            except cv2.error:
                pass
        return candidates

    def _fit(self, ids, quads, warm=None):
        """Fit a selected marker set, retaining both visible planar branches."""
        from lib.pose_visibility import visibility_failure
        obj = np.concatenate([self.layout.corners[t] for t in ids], axis=0)
        img = np.concatenate(quads, axis=0)
        singular = np.linalg.svd(obj-obj.mean(axis=0), compute_uv=False)
        coplanar = singular[-1] < 1e-6
        try:
            candidates = self._candidates(obj, img, coplanar, warm)
        except cv2.error:
            candidates = []
        scored = []
        for rvec, tvec in candidates:
            proj, _ = cv2.projectPoints(obj, rvec, tvec, self.K, self.dist)
            err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2)-img)**2, axis=1))))
            if np.isfinite(err):
                scored.append((err, rvec, tvec, cv2.Rodrigues(rvec)[0]))
        scored.sort(key=lambda candidate: candidate[0])
        visible, failures, checked = [], [], []
        for err, rvec, tvec, rotation in scored:
            # A seed and its refinement (or the warm solve) land on the same
            # pose; the visibility model is the expensive part, so run it once
            # per distinct pose, keeping the copy with the lowest image error.
            position = np.asarray(tvec).reshape(3)
            if any(np.trace(rotation @ other.T) > 3.0 - 2e-4
                   and float(np.linalg.norm(position - where)) < 5e-4
                   for other, where in checked):
                continue
            checked.append((rotation, position))
            failure = visibility_failure(self.layout, ids, rotation, tvec)
            if failure:
                self.rejected_visibility += 1
                failures.append(failure)
                continue
            visible.append((err, rvec, tvec, rotation))
        return visible, failures, coplanar

    def _consensus_support(self, ids, img, obj, rv, tv, rotation):
        """Score every current marker; duplicated IDs count only once."""
        from lib.pose_visibility import visibility_failure
        projected = cv2.projectPoints(obj, rv, tv, self.K, self.dist)[0]
        errors = np.sqrt(np.mean(np.sum(
            (projected.reshape(-1, 4, 2) - img) ** 2, axis=2), axis=1))
        chosen = {}
        for i in np.argsort(errors):
            if (not np.isfinite(errors[i]) or errors[i] > self.max_reproj_px
                    or ids[i] in chosen):
                continue
            if not visibility_failure(self.layout, [ids[i]], rotation, tv):
                chosen[ids[i]] = int(i)
        indices = tuple(sorted(chosen.values()))
        error = float(np.mean(errors[list(indices)])) if indices else float('inf')
        return indices, error

    def _refit_consensus(self, ids, quads, supports):
        for indices in sorted(supports, key=lambda s: (-len(s), supports[s])):
            kept_ids = [ids[i] for i in indices]
            kept_quads = [quads[i] for i in indices]
            visible, _, coplanar = self._fit(kept_ids, kept_quads)
            if visible and visible[0][0] <= self.max_reproj_px:
                return indices, visible, coplanar
        return None

    def _solve_block(self, name, ids, quads):
        """Rigid fit of ONE end block's tags.

        Returns ``(solution, failures)``; solution is None when the block has
        no physically visible fit within the reprojection bound, else a dict
        with the kept member indices, every visible candidate (best first, both
        planar twins when the view is single-face) and the coplanar flag.
        """
        visible, failures, coplanar = self._fit(ids, quads, self._last_block.get(name))
        kept = tuple(range(len(ids)))
        if (not visible or visible[0][0] > self.max_reproj_px) and len(set(ids)) >= 3:
            # A corrupted or foreign marker inside the block: majority vote.
            consensus = self._consensus(ids, quads)
            if consensus is not None:
                kept, visible, coplanar = consensus
        if not visible or visible[0][0] > self.max_reproj_px:
            return None, (failures or ([f"reprojection {visible[0][0]:.1f}px"]
                                       if visible else ["PnP failed"]))
        return {"kept": kept, "visible": visible, "coplanar": bool(coplanar),
                "faces": len({self.layout.face_normal[ids[i]] for i in kept})}, failures

    def _fuse_blocks(self, top, bottom):
        """One pen pose from two separately solved blocks, or None if they
        cannot belong to one pen.

        The shaft axis is taken through the two block CENTRES (a 214 mm
        baseline), not from either block's own orientation: a block seen on a
        single face has a mirror-twin solution and tens of degrees of tilt
        noise, but its centre is known to a few millimetres. The same test
        picks the right twin per block — the one whose shaft direction points
        at the other block.
        """
        c_top = self.layout.block_center("top")
        c_bot = self.layout.block_center("bottom")
        span = float(np.linalg.norm(c_top - c_bot))
        if span < 1e-6:
            return None
        best = None
        for cand_t in top["visible"]:
            if cand_t[0] > min(top["visible"][0][0] + 0.6, self.max_reproj_px):
                break
            b_top = cand_t[3] @ c_top + cand_t[2].reshape(3)
            for cand_b in bottom["visible"]:
                if cand_b[0] > min(bottom["visible"][0][0] + 0.6, self.max_reproj_px):
                    break
                b_bot = cand_b[3] @ c_bot + cand_b[2].reshape(3)
                delta = b_top - b_bot
                length = float(np.linalg.norm(delta))
                if length < 1e-6:
                    continue
                axis = delta / length
                tilt_t = math.acos(float(np.clip(cand_t[3][:, 2] @ axis, -1.0, 1.0)))
                tilt_b = math.acos(float(np.clip(cand_b[3][:, 2] @ axis, -1.0, 1.0)))
                cost = (tilt_t + tilt_b + 4.0 * abs(length - span) / span
                        + 0.05 * (cand_t[0] + cand_b[0]))
                if best is None or cost < best[0]:
                    best = (cost, cand_t, cand_b, b_top, b_bot, axis, length, tilt_t, tilt_b)
        if best is None:
            return None
        _, cand_t, cand_b, b_top, b_bot, axis, length, tilt_t, tilt_b = best
        if abs(length - span) > 0.25 * span or max(tilt_t, tilt_b) > math.radians(55.0):
            return None  # two pens, or a misread tag: not one rigid shaft

        def perpendicular(vec):
            out = vec - (vec @ axis) * axis
            norm = float(np.linalg.norm(out))
            return out / norm if norm > 1e-6 else None

        x_top = perpendicular(cand_t[3][:, 0])
        x_bot = perpendicular(cand_b[3][:, 0])
        if x_top is not None and x_bot is not None:
            # Roll of the bottom head relative to the top, about the shaft.
            self._update_block_roll(math.atan2(float(np.cross(x_top, x_bot) @ axis),
                                               float(x_top @ x_bot)))
        # Roll reference: the top block defines the pen frame. Borrow the
        # bottom block's (de-rolled) roll only when it is the better-seen one.
        x_axis = x_top
        if (x_bot is not None and self.block_roll is not None
                and (x_top is None or (top["coplanar"] and not bottom["coplanar"]))):
            c, s = math.cos(-self.block_roll), math.sin(-self.block_roll)
            x_axis = c * x_bot + s * np.cross(axis, x_bot)
        if x_axis is None:
            return None
        rotation = np.column_stack((x_axis, np.cross(axis, x_axis), axis))
        origin = 0.5 * (b_top + b_bot) - rotation @ (0.5 * (c_top + c_bot))
        return rotation, origin, cand_t, cand_b

    def _refine_joint(self, rotation, origin, ids, quads, top_members, bottom_members):
        """Polish the fused pose on every corner of both blocks at once.

        With the bottom head's roll known, its tags can be placed in the pen
        frame and all corners constrain one pose across the full 214 mm
        baseline. Returns (rotation, origin, rms_px), or None when the joint
        fit does not explain the image (stale roll, bent shaft) — the caller
        then keeps the block-centre fusion, which needs no roll at all.
        """
        if self.block_roll is None:
            return None
        c, s = math.cos(self.block_roll), math.sin(self.block_roll)
        roll = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        obj = np.concatenate(
            [self.layout.corners[ids[i]] for i in top_members]
            + [self.layout.corners[ids[i]] @ roll.T for i in bottom_members])
        img = np.concatenate([quads[i] for i in top_members + bottom_members])
        try:
            rvec, tvec = cv2.solvePnPRefineLM(
                obj, img, self.K, self.dist, cv2.Rodrigues(rotation)[0],
                np.asarray(origin, dtype=np.float64).reshape(3, 1))
        except cv2.error:
            return None
        proj = cv2.projectPoints(obj, rvec, tvec, self.K, self.dist)[0].reshape(-1, 2)
        rms = float(np.sqrt(np.mean(np.sum((proj - img) ** 2, axis=1))))
        if not np.isfinite(rms) or rms > 1.5:
            return None
        refined = cv2.Rodrigues(rvec)[0]
        # The refinement may only polish: a pose that swings away from the
        # block-centre solution has slid into a different local fit.
        if (math.degrees(math.acos(float(np.clip(refined[:, 2] @ rotation[:, 2], -1, 1)))) > 8.0
                or float(np.linalg.norm(tvec.reshape(3) - np.asarray(origin).reshape(3))) > 0.02):
            return None
        return refined, tvec.reshape(3), rms

    def _update_block_roll(self, sample: float) -> None:
        """Running circular mean of the bottom head's roll, outliers dropped."""
        self._roll_samples.append(sample)
        unit = np.exp(1j * np.asarray(self._roll_samples))
        mean = np.angle(unit.mean())
        near = np.abs(np.angle(unit * np.exp(-1j * mean))) < math.radians(25.0)
        self.block_roll = float(np.angle(unit[near].mean())) if near.any() else float(mean)

    def _tracking_roi(self, shape, roi):
        """Crop around the last solved pen plus an upsampling factor, or None.

        Searching (and upsampling) only where the pen was keeps the detector
        inside the 90 Hz frame budget while roughly doubling the pixels on
        each tag. The margin covers a frame of fast spin and widens as frames
        are missed; after three misses the full frame is searched again.
        """
        if self._last_rvec is None or self._missed > 2:
            return None
        depth = float(np.asarray(self._last_tvec).reshape(3)[2])
        uv = self._roi_uv
        if depth <= 0.05 or uv is None:
            return None
        focal = float(self.K[0, 0])
        # Block half-diagonal, plus room for one frame of motion: 2.5x what the
        # pen ends just moved (a resting pen gets a tight, cheap window; a
        # spinning one a wide one), doubled for every frame missed since.
        travel = min(max(12.0 + 2.5 * self._roi_motion, 12.0), 130.0)
        margin = focal * 0.03 / depth + travel * (1 + self._missed)
        height, width = shape[:2]
        fx0, fy0, fw, fh = roi if roi is not None else (0, 0, width, height)
        x0 = int(max(fx0, math.floor(uv[:, 0].min() - margin)))
        y0 = int(max(fy0, math.floor(uv[:, 1].min() - margin)))
        x1 = int(min(fx0 + fw, math.ceil(uv[:, 0].max() + margin)))
        y1 = int(min(fy0 + fh, math.ceil(uv[:, 1].max() + margin)))
        if x1 - x0 < 32 or y1 - y0 < 32:
            return None
        tag_px = focal * self.layout.tag_size / depth
        scale = 1 if tag_px >= 30.0 else 2 if tag_px >= 12.0 else 3
        while scale > 1 and (x1 - x0) * (y1 - y0) * scale * scale > 700_000:
            scale -= 1
        return (x0, y0, x1 - x0, y1 - y0), scale

    def _consensus(self, ids, quads):
        """Recover a majority rigid object when another pen contributes tags.

        Deterministic two-marker hypotheses, scored on all four corners of
        every marker. Require at least three distinct IDs and a strict majority
        for this fallback: two competing pens must not become an arbitrary
        partial fit. Positive depth, facing, and occlusion checks still apply.
        """
        self.consensus_calls += 1

        required = max(3, self.min_tags, len(ids) // 2 + 1)
        if len(set(ids)) < required:
            return None
        obj = np.concatenate([self.layout.corners[t] for t in ids])
        img = np.asarray(quads)
        # Use trusted marker IDs from the previous frame to select current-frame
        # corners and solve again. Do not reuse the old pose or permanently block
        # background IDs; candidates still score every detection in this frame
        # and require a strict majority.
        if self._last_rvec is not None and self._last_inlier_ids:
            projected = cv2.projectPoints(obj, self._last_rvec, self._last_tvec,
                                          self.K, self.dist)[0].reshape(-1, 4, 2)
            distances = np.sum((projected - img) ** 2, axis=(1, 2))
            chosen = {}
            for i in np.argsort(distances):
                if ids[i] in self._last_inlier_ids and ids[i] not in chosen:
                    chosen[ids[i]] = int(i)
            if len(chosen) >= required:
                indices = sorted(chosen.values())
                seeds, _, _ = self._fit([ids[i] for i in indices], [quads[i] for i in indices])
                supports = {}
                for _, rv, tv, rotation in seeds:
                    support, error = self._consensus_support(ids, img, obj, rv, tv, rotation)
                    if len(support) >= required:
                        supports[support] = min(supports.get(support, float('inf')), error)
                result = self._refit_consensus(ids, quads, supports)
                if result is not None:
                    self.consensus_fast += 1
                    return result
        # Keep the full search for first detection, marker-set changes, or a failed fast-path check.
        self.consensus_full += 1
        supports = {}
        for a, b in combinations(range(len(ids)), 2):
            if ids[a] == ids[b]:
                continue
            seeds, _, _ = self._fit([ids[a], ids[b]], [quads[a], quads[b]])
            for _, rv, tv, rotation in seeds:
                indices, error = self._consensus_support(ids, img, obj, rv, tv, rotation)
                if len(indices) >= required:
                    supports[indices] = min(supports.get(indices, float("inf")), error)
        return self._refit_consensus(ids, quads, supports)

    def estimate(self, gray: np.ndarray, roi=None) -> PenPose | None:
        """Solve each end block rigidly, then fuse them on the shaft axis."""
        self.last_rejection = ""
        self.last_ignored_ids = ()
        self.last_inlier_indices = ()
        self.last_mode = ""
        detect_start = time.perf_counter()
        tracked = self._tracking_roi(gray.shape, roi)
        ids, quads = [], []
        if tracked is not None:
            ids, quads = self.detect(gray, tracked[0], tracked[1])
        self.last_roi = tracked if ids else None
        if not ids:
            # Lost or never acquired: search the whole frame, and on every
            # fifth miss also at 2x, which is what finds a far, small pen.
            ids, quads = self.detect(gray, roi)
            if not ids and self._missed % 5 == 0:
                ids, quads = self.detect(gray, roi, 2)
        self.last_detect_ms = (time.perf_counter() - detect_start) * 1000.0
        # Keep every detection in this frame, including markers later rejected by
        # PnP, so the preview can reuse them directly.
        self.last_detection = (ids, quads)
        if len(ids) < self.min_tags:
            self.last_rejection = "not enough tags"
            self._missed += 1
            if self._missed > 12:
                self.reset()
            return None
        self._missed = 0

        groups: dict[str, list[int]] = {}
        for index, tid in enumerate(ids):
            groups.setdefault(self.layout.block_of(tid), []).append(index)
        blocks: dict[str, dict] = {}
        failures: list[str] = []
        for name, members in groups.items():
            solution, fails = self._solve_block(
                name, [ids[i] for i in members], [quads[i] for i in members])
            failures.extend(fails)
            if solution is not None:
                solution["members"] = tuple(members[k] for k in solution["kept"])
                blocks[name] = solution
        if not blocks:
            reason = failures[0] if failures else "PnP failed"
            if reason.startswith("reprojection"):
                self.rejected_reproj += 1
            self.last_rejection = reason
            self.reset()
            return None

        fused = None
        if "top" in blocks and "bottom" in blocks:
            fused = self._fuse_blocks(blocks["top"], blocks["bottom"])
        if fused is not None:
            rotation, origin, cand_t, cand_b = fused
            used = blocks["top"]["members"] + blocks["bottom"]["members"]
            n_top, n_bot = len(blocks["top"]["members"]), len(blocks["bottom"]["members"])
            err = (n_top * cand_t[0] + n_bot * cand_b[0]) / (n_top + n_bot)
            self._last_block["top"] = (cand_t[1].copy(), cand_t[2].copy())
            self._last_block["bottom"] = (cand_b[1].copy(), cand_b[2].copy())
            # Two blocks 214 mm apart pin the shaft: no planar twin survives.
            coplanar = ambiguous = False
            self.last_mode = "fused"
            joint = self._refine_joint(rotation, origin, ids, quads,
                                       blocks["top"]["members"],
                                       blocks["bottom"]["members"])
            if joint is not None:
                rotation, origin, err = joint
                self.last_mode = "joint"
            self.fused_solves += 1
        else:
            # One block in view (or two that cannot be one pen): use the
            # better-CONDITIONED block — two faces before one, more tags before
            # fewer. Picking by lowest reprojection error would do the reverse:
            # a single small tag always fits itself best.
            name = max(blocks, key=lambda n: (
                not blocks[n]["coplanar"], blocks[n]["faces"],
                len(blocks[n]["members"]), -blocks[n]["visible"][0][0]))
            block = blocks[name]
            best = block["visible"][0]
            near = [c for c in block["visible"]
                    if c[0] <= min(best[0] + 0.15, self.max_reproj_px)]
            coplanar = block["coplanar"]
            # A subpixel residual difference can be corner noise. Among
            # similarly good visible hypotheses use this block's last rotation
            # as a tie-break, never to override a clearly better image fit.
            ambiguous = coplanar and any(
                np.trace(candidate[3] @ best[3].T) < 1 + 2 * np.cos(np.radians(5))
                for candidate in near)
            previous = self._last_block.get(name)
            if previous is not None:
                prev_rot = cv2.Rodrigues(previous[0])[0]
                prev_t = np.asarray(previous[1]).reshape(3)

                def continuity(candidate, prev_rot=prev_rot, prev_t=prev_t):
                    angle = np.arccos(np.clip(
                        (np.trace(candidate[3] @ prev_rot.T) - 1) / 2, -1, 1))
                    shift = np.linalg.norm(candidate[2].reshape(3) - prev_t)
                    return angle + shift / max(np.linalg.norm(prev_t), .1)
                best = min(near, key=continuity)
            err, rvec_b, tvec_b, rotation = best
            self._last_block[name] = (rvec_b.copy(), tvec_b.copy())
            origin = np.asarray(tvec_b, dtype=np.float64).reshape(3).copy()
            if name == "bottom" and self.block_roll is not None:
                # The bottom block's own frame is rolled about the shaft by the
                # head's seating angle; report in the top-referenced pen frame
                # so the pose does not jump when the visible block changes.
                c, s = math.cos(-self.block_roll), math.sin(-self.block_roll)
                rotation = rotation @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            used = block["members"]
            if coplanar:
                self.coplanar_solves += 1
            self.last_mode = name
            self.single_solves += 1

        rvec = cv2.Rodrigues(rotation)[0]
        tvec = np.asarray(origin, dtype=np.float64).reshape(3, 1)
        self._last_rvec, self._last_tvec = rvec.copy(), tvec.copy()
        half = 0.5 * self.layout.total_length
        uv = cv2.projectPoints(
            np.float64([[0.0, 0.0, -half], [0.0, 0.0, half], [0.0, 0.0, 0.0]]),
            rvec, tvec, self.K, self.dist)[0].reshape(-1, 2)
        if np.isfinite(uv).all():
            # Unknown motion (first solve after a gap) assumes a fast pen.
            self._roi_motion = (float(np.max(np.linalg.norm(uv - self._roi_uv, axis=1)))
                                if self._roi_uv is not None else 40.0)
            self._roi_uv = uv
        else:
            self._roi_uv = None
        self._last_inlier_ids = tuple(ids[i] for i in used)
        self.last_inlier_indices = tuple(used)
        self.last_ignored_ids = tuple(t for i, t in enumerate(ids) if i not in used)
        return PenPose(pos=tvec.reshape(3).copy(),
                       quat=quat_from_matrix(rotation),
                       rvec=rvec.reshape(3).copy(), tvec=tvec.reshape(3).copy(),
                       tag_ids=tuple(ids[i] for i in used), reproj_px=float(err),
                       coplanar=bool(coplanar), ambiguous=bool(ambiguous))

    @property
    def block_roll_deg(self) -> float | None:
        """Bottom head's roll about the shaft relative to the top, degrees."""
        return None if self.block_roll is None else math.degrees(self.block_roll)

    def reset(self) -> None:
        """Drop the pose seeds (call after a long gap in detections).

        The head-roll estimate survives: it is a property of how the pen is
        assembled, not of where the pen currently is.
        """
        self._last_rvec = self._last_tvec = None
        self._last_inlier_ids = ()
        self._last_block.clear()
        self._roi_uv = None
        self._missed = 0
