#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Estimation-quality report for a sysid run directory.

Answers "was it an estimation problem?" from the recorded data: camera solve
availability and quality, coasting fraction, raw-vs-filtered discrepancy,
inter-sample jumps, and the pen-age the policy actually consumed.

    uv run scripts/sysid_report.py [run_dir]
    (default: newest directory under runs_sysid/)
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np


def _quat_angle_deg(q1, q2) -> float:
    d = abs(float(np.dot(q1, q2)))
    return float(np.degrees(2.0 * np.arccos(min(1.0, d))))


def main() -> int:
    run = sys.argv[1] if len(sys.argv) > 1 else (
        sorted(glob.glob(os.path.join("runs_sysid", "*", "")))[-1])
    print(f"run: {run}")

    cam_path = os.path.join(run, "camera.jsonl")
    rows = [json.loads(ln) for ln in open(cam_path)] if os.path.exists(cam_path) else []
    if rows:
        n = len(rows)
        t = np.array([r["t_mono"] for r in rows])
        solved = np.array([r["raw_solved"] for r in rows])
        published = np.array([r["published"] is not None for r in rows])
        predicted = np.array([r["predicted"] for r in rows])
        coplanar = np.array([bool(r.get("coplanar")) for r in rows])
        reproj = np.array([r["reproj_px"] if r["reproj_px"] is not None else np.nan
                           for r in rows])
        tags = np.array([r["num_tags"] for r in rows])
        rej = {}
        for r in rows:
            if not r["raw_solved"] and r.get("rejection"):
                rej[r["rejection"]] = rej.get(r["rejection"], 0) + 1
        dur = t[-1] - t[0] if n > 1 else 0.0
        print(f"\n== camera estimation ({n} samples, {dur:.1f} s, "
              f"{(n - 1) / dur if dur else 0:.1f} Hz) ==")
        print(f"  raw solve rate : {100 * solved.mean():.1f}%  "
              f"(coplanar {100 * coplanar[solved].mean() if solved.any() else 0:.0f}% of solves)")
        print(f"  published rate : {100 * published.mean():.1f}%  "
              f"(of which coasted/predicted {100 * predicted[published].mean() if published.any() else 0:.1f}%)")
        print(f"  tags per solve : median {np.nanmedian(np.where(solved, tags, np.nan)):.0f}")
        print(f"  reproj px      : median {np.nanmedian(reproj):.2f}  p95 {np.nanpercentile(reproj, 95):.2f}")
        if rej:
            print(f"  rejection reasons: {rej}")
        # longest no-publish gap
        worst, t_last = 0.0, None
        for r in rows:
            if r["published"] is not None:
                t_last = r["t_mono"]
            elif t_last is not None:
                worst = max(worst, r["t_mono"] - t_last)
        print(f"  longest publish gap: {worst * 1000:.0f} ms")
        # raw vs filtered discrepancy + inter-measurement jumps
        dpos, dang, jpos, jang = [], [], [], []
        prev = None
        for r in rows:
            if r.get("raw_pose") and r.get("published"):
                p1, q1 = np.array(r["raw_pose"]["pos"]), np.array(r["raw_pose"]["quat_wxyz"])
                p2, q2 = np.array(r["published"]["pos"]), np.array(r["published"]["quat_wxyz"])
                dpos.append(np.linalg.norm(p1 - p2) * 1000)
                dang.append(_quat_angle_deg(q1, q2))
            if r.get("raw_pose"):
                p1, q1 = np.array(r["raw_pose"]["pos"]), np.array(r["raw_pose"]["quat_wxyz"])
                if prev is not None:
                    jpos.append(np.linalg.norm(p1 - prev[0]) * 1000)
                    jang.append(_quat_angle_deg(q1, prev[1]))
                prev = (p1, q1)
        if dpos:
            print(f"  filter vs raw  : median {np.median(dpos):.1f} mm / {np.median(dang):.2f} deg "
                  f"(p95 {np.percentile(dpos, 95):.1f} mm / {np.percentile(dang, 95):.2f} deg)")
        if jang:
            print(f"  raw frame-to-frame jump: median {np.median(jang):.2f} deg, "
                  f"p95 {np.percentile(jang, 95):.1f} deg, max {max(jang):.1f} deg "
                  f"({sum(1 for a in jang if a > 90)} jumps >90 deg — twin flips)")

    tick_path = os.path.join(run, "ticks.npz")
    if os.path.exists(tick_path):
        d = np.load(tick_path)
        state = d["state"]
        print(f"\n== runtime ({len(state)} ticks) ==")
        for s, name in ((0.0, "idle/frozen"), (1.0, "hold"), (2.0, "policy")):
            print(f"  {name:12s}: {(state == s).sum()} ticks")
        if "pen_age_s" in d.files:
            age = d["pen_age_s"][state == 2.0]
            age = age[np.isfinite(age)]
            if len(age):
                print(f"  pen age consumed during POLICY: median {np.median(age)*1000:.0f} ms, "
                      f"p95 {np.percentile(age, 95)*1000:.0f} ms, max {age.max()*1000:.0f} ms")
        if "qpos" in d.files and "target_sent" in d.files:
            m = state == 2.0
            if m.any():
                tgt = d["target_sent"][m].reshape(m.sum(), -1)  # stored 5x4 by the SDK convention
                err = np.abs(tgt - d["qpos"][m].reshape(m.sum(), -1))
                err = err[np.isfinite(err).all(axis=1)]
                if len(err):
                    print(f"  |target - actual| during POLICY: mean {np.degrees(err.mean()):.2f} deg, "
                          f"p95 {np.degrees(np.percentile(err, 95)):.2f} deg (tracking lag/actuator gap)")

    hw_path = os.path.join(run, "hand_hw.npz")
    if os.path.exists(hw_path):
        h = np.load(hw_path)
        if "state_t_mono" in h.files and "state_position" in h.files:
            t = h["state_t_mono"]
            pos = h["state_position"]
            dur = t[-1] - t[0]
            rate = (len(t) - 1) / dur if dur > 0 else 0
            print(f"\n== hardware log ({len(t)} frames, {rate:.0f} Hz) ==")
            # dominant oscillation per joint from detrended FFT
            dt = np.median(np.diff(t))
            worst = []
            for j in range(pos.shape[1]):
                x = pos[:, j]
                ok = np.isfinite(x)
                if ok.sum() < 256:
                    continue
                x = x[ok] - np.convolve(x[ok], np.ones(51) / 51, mode="same")
                spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
                freqs = np.fft.rfftfreq(len(x), dt)
                band = freqs > 5.0  # ignore the commanded-motion band
                fpk = float(freqs[band][np.argmax(spec[band])])
                # amplitude estimate at the peak (deg)
                amp = float(np.degrees(2 * spec[band].max() / ok.sum()))
                worst.append((amp, fpk, j))
            worst.sort(reverse=True)
            print("  strongest >5 Hz oscillation per joint (amp deg @ Hz):")
            for amp, fpk, j in worst[:5]:
                print(f"    joint {j:2d}: {amp:6.3f} deg @ {fpk:5.1f} Hz")
        if "diag_current_a" in h.files:
            cur = h["diag_current_a"]
            print(f"  motor current: mean {np.abs(cur).mean():.3f} A, "
                  f"p99 {np.percentile(np.abs(cur), 99):.3f} A, "
                  f"max {np.abs(cur).max():.3f} A")
        if "diag_temp_c" in h.files:
            print(f"  MCU temps: max {h['diag_temp_c'].max():.1f} C")

    print("\nverdict hints: estimation is the problem when raw solve rate is low, "
          "publish gaps exceed ~250 ms, >90 deg raw jumps appear, or POLICY pen age "
          "runs high; actuator/sim gap shows as large |target - actual| instead.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
