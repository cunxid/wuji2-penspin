# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Per-tick system-identification recording for sim2real transfer.

Records, at the control rate, everything a sysid fit needs on the runtime
side: wall/mono timestamps, state machine state, clip index, measured joint
positions, finite-differenced joint velocities, raw policy actions, residuals,
the joint targets actually sent, the live wrist-local pen pose and its age,
and the exact observation vector fed to the policy. FROZEN/HOLD idle ticks are
recorded too (static segments anchor gravity/stiction terms).

Appending is O(1) list appends of small arrays; everything is stacked and
written as one compressed NPZ on close, next to a meta.json. The camera-side
raw stream (every published observer sample, with predicted flags and solve
metadata) is recorded separately by the observer's /record endpoint.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np


class SysidRecorder:
    def __init__(self, outdir: str):
        self.outdir = outdir
        os.makedirs(outdir, exist_ok=True)
        self._cols: dict[str, list] = {}
        self._n = 0
        self._t0_wall = time.time()
        self._t0_mono = time.monotonic()
        self.meta: dict = {"t0_wall": self._t0_wall, "t0_mono": self._t0_mono}

    def add(self, **kw) -> None:
        kw.setdefault("t_wall", time.time())
        kw.setdefault("t_mono", time.monotonic())
        for key in kw:
            if key not in self._cols:
                # new column mid-run: backfill earlier rows so indices align
                self._cols[key] = [None] * self._n
        for key, col in self._cols.items():
            val = kw.get(key)
            col.append(None if val is None
                       else (float(val) if np.isscalar(val)
                             else np.asarray(val, dtype=np.float64)))
        self._n += 1

    def close(self) -> str | None:
        if self._n == 0:
            return None
        arrays = {}
        for key, col in self._cols.items():
            # Rectangularize: None -> nan (scalar col) or nan-vector matching
            # the column's first real shape.
            shape = next((v.shape for v in col if isinstance(v, np.ndarray)), None)
            if shape is None:
                arrays[key] = np.asarray(
                    [np.nan if v is None else v for v in col], dtype=np.float64)
                continue
            filled = [np.full(shape, np.nan) if v is None or np.isscalar(v)
                      or np.asarray(v).shape != shape else np.asarray(v, np.float64)
                      for v in col]
            arrays[key] = np.stack(filled)
        path = os.path.join(self.outdir, "ticks.npz")
        np.savez_compressed(path, **arrays)
        self.meta["n_ticks"] = self._n
        self.meta["columns"] = sorted(self._cols)
        with open(os.path.join(self.outdir, "runtime_meta.json"), "w") as f:
            json.dump(self.meta, f, indent=1, default=str)
        print(f"  [sysid] {self._n} ticks -> {path}", flush=True)
        return path
