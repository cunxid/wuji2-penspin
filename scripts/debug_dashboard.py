#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Localhost deployment-practice dashboard for the PenSpin stack.

Serves one page on 127.0.0.1 that embeds the pen observer's MJPEG debug
stream and starts/stops the two deployment processes:

  * observer — `pen_world_observer.py --source realsense --stream-port ...`
  * wuji2 policy — `python -m runtime` under a PTY, so the runtime sees an
    interactive terminal and keeps its FROZEN -> HOLD -> POLICY Enter gating
    (piped stdin would skip FROZEN and start the hand immediately). The
    page's Enter/Reset buttons write keystrokes to the PTY.

Debug tool for the local operator only: binds 127.0.0.1, no auth.

Run from the repo root:
    uv run scripts/debug_dashboard.py
"""
from __future__ import annotations

import argparse
import errno
import fcntl
import json
import os
import pty
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEPLOY_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = DEPLOY_DIR
DATA_DIR = os.path.join(REPO_ROOT, "data")
GROUPS = (
    "01_single_axis",
    "02_continuous_single_axis",
    "03_continuous_multi_axis",
    "04_stable_grasp_rotation",
    "05_multi_axis_two_rotations",
)


class Proc:
    """One managed child process with a rolling output tail.

    use_pty=True allocates a pseudo-terminal so the child believes an
    operator is attached; `send()` then delivers keystrokes.
    """

    def __init__(self, name: str, use_pty: bool = False):
        self.name = name
        self.use_pty = use_pty
        self.proc: subprocess.Popen | None = None
        self.master_fd: int | None = None
        self.tail: deque[str] = deque(maxlen=400)
        self.lock = threading.Lock()
        self.started_at: float | None = None

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, cmd: list[str]) -> str:
        with self.lock:
            if self.running:
                return f"{self.name} already running (pid {self.proc.pid})"
            self.tail.clear()
            self.tail.append("$ " + " ".join(cmd))
            if self.use_pty:
                self.master_fd, slave_fd = pty.openpty()
                self.proc = subprocess.Popen(
                    cmd, cwd=DEPLOY_DIR, stdin=slave_fd, stdout=slave_fd,
                    stderr=slave_fd, close_fds=True, start_new_session=True)
                os.close(slave_fd)
                read_fd = self.master_fd
            else:
                self.proc = subprocess.Popen(
                    cmd, cwd=DEPLOY_DIR, stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    close_fds=True, start_new_session=True)
                read_fd = self.proc.stdout.fileno()
            self.started_at = time.time()
            # The pump is bound to THIS process and fd. It must never touch
            # self.proc/self.master_fd: a restart reassigns those under the
            # lock, and a still-draining old pump polling or closing the new
            # session's state would kill the new PTY (dead Enter/Reset, a
            # runtime blocked on a full undrained PTY) or close a reused fd.
            threading.Thread(target=self._pump, args=(self.proc, read_fd),
                             daemon=True).start()
            return f"{self.name} started (pid {self.proc.pid})"

    def _pump(self, proc: subprocess.Popen, fd: int) -> None:
        fcntl.fcntl(fd, fcntl.F_SETFL,
                    fcntl.fcntl(fd, fcntl.F_GETFL) | os.O_NONBLOCK)
        buf = b""
        exit_seen = None
        while True:
            try:
                chunk = os.read(fd, 4096)
            except OSError as exc:
                if exc.errno == errno.EAGAIN:
                    # Keep draining for a grace period after exit: a child that
                    # crashes immediately still has its traceback in flight, and
                    # breaking on the first empty poll loses the one thing the
                    # operator needs to see.
                    if proc.poll() is not None:
                        if exit_seen is None:
                            exit_seen = time.time()
                        elif time.time() - exit_seen > 0.5:
                            break
                    time.sleep(0.05)
                    continue
                break  # EIO: pty closed on child exit
            if not chunk:
                break
            exit_seen = None
            buf += chunk
            *lines, buf = buf.split(b"\n")
            for raw in lines:
                text = raw.decode(errors="replace").replace("\r", "")
                if text.strip():
                    self.tail.append(text)
        if buf.strip():
            self.tail.append(buf.decode(errors="replace").replace("\r", ""))
        self.tail.append(f"[{self.name} exited, code {proc.poll()}]")
        if self.use_pty:
            # Close under the lock so send() can never write a just-closed fd.
            with self.lock:
                try:
                    os.close(fd)
                except OSError:
                    pass
                if self.master_fd == fd:
                    self.master_fd = None

    def send(self, data: bytes) -> str:
        with self.lock:
            if not self.running or self.master_fd is None:
                return f"{self.name} not running"
            os.write(self.master_fd, data)
            return "sent"

    def stop(self, grace_s: float = 10.0) -> str:
        with self.lock:
            if not self.running:
                return f"{self.name} not running"
            proc = self.proc  # bind: a concurrent start() must not swap it
            # SIGINT first: the runtime's handler eases the hand to zero.
            os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(timeout=grace_s)
            return f"{self.name} stopped"
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
            return f"{self.name} killed after timeout"


SYSID_ROOT = os.path.join(DEPLOY_DIR, "runs_sysid")
PREVIEW_DIR = os.path.join(DEPLOY_DIR, "previews")
_preview_lock = threading.Lock()
_preview_jobs: set = set()


def preview_path(group: str, clip: str) -> str:
    return os.path.join(PREVIEW_DIR, f"{group}__{clip.replace('.npz', '')}.mp4")


def ensure_preview(group: str, clip: str) -> str:
    """'ready' | 'rendering' | 'failed'. Kicks off a background render once."""
    out = preview_path(group, clip)
    if os.path.exists(out):
        return "ready"
    key = (group, clip)
    with _preview_lock:
        if key in _preview_jobs:
            return "rendering"
        _preview_jobs.add(key)

    def render():
        try:
            npz = os.path.join(DATA_DIR, "rawdata", "clips", group, clip)
            subprocess.run(
                [sys.executable, os.path.join(DEPLOY_DIR, "scripts",
                                              "render_clip_preview.py"),
                 "--clip", npz, "--out", out],
                cwd=DEPLOY_DIR, capture_output=True, timeout=300)
        finally:
            with _preview_lock:
                _preview_jobs.discard(key)

    threading.Thread(target=render, daemon=True).start()
    return "rendering"


RELEASED_POLICY = "policy.onnx"


def policies_for(group: str) -> list[dict]:
    """Deployable checkpoints for a motion group.

    The released policy first, then every ``policy_<name>.onnx`` exported next
    to it (Dex-Supermimic's export_deploy_onnx.py writes those, with a
    ``policy_<name>.json`` whose "label" is what the page shows).
    """
    folder = os.path.join(DATA_DIR, "checkpoints", group)
    if not os.path.isdir(folder):
        return []
    found = []
    for name in sorted(os.listdir(folder)):
        if name == RELEASED_POLICY:
            found.append({"file": name, "label": "released (Wuji PPO)", "tag": ""})
        elif name.startswith("policy_") and name.endswith(".onnx"):
            tag = name[len("policy_"):-len(".onnx")]
            label = tag
            try:
                with open(os.path.join(folder, name[:-len(".onnx")] + ".json")) as f:
                    label = json.load(f).get("label") or tag
            except (OSError, ValueError):
                pass
            found.append({"file": name, "label": label, "tag": tag})
    found.sort(key=lambda entry: entry["file"] != RELEASED_POLICY)
    return found


def make_sysid_run_dir(group: str, clip: str, mode: str, policy: dict | None = None) -> str:
    """Create runs_sysid/<ts>_<group>_<mode>[_<checkpoint>]/ and snapshot the rig state.

    A sysid fit is only as good as its record of the rig that produced the
    data, so every calibration that defines the pipeline is copied in.
    """
    import shutil
    from datetime import datetime
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = (policy or {}).get("tag") or ""
    run_dir = os.path.join(SYSID_ROOT, f"{ts}_{group}_{mode}" + (f"_{tag}" if tag else ""))
    os.makedirs(run_dir, exist_ok=True)
    cfg_dir = os.path.join(run_dir, "rig_snapshot")
    os.makedirs(cfg_dir, exist_ok=True)
    for name in ("tag_frame.yaml", "camera_realsense.yaml", "camera_oak.yaml",
                 "pen_tags.json", "pen_tags_override.json", "pen_spin_policy.json",
                 "control.yaml"):
        src = os.path.join(DEPLOY_DIR, "config", name)
        if os.path.exists(src):
            shutil.copy2(src, cfg_dir)
    code, head = _run(["git", "-C", REPO_ROOT, "rev-parse", "HEAD"], timeout=10)
    with open(os.path.join(run_dir, "run_meta.json"), "w") as f:
        json.dump({"group": group, "clip": clip, "mode": mode,
                   "policy_file": (policy or {}).get("file", RELEASED_POLICY),
                   "policy_label": (policy or {}).get("label", "released (Wuji PPO)"),
                   "timestamp": ts, "git_head": head if code == 0 else None,
                   "camera_sn": "943222070387", "hand_sn": "WH2KA01260918005"},
                  f, indent=1)
    return run_dir


def detect_camera_source() -> str:
    """Pick the observer source from what's on the USB bus: OAK (03e7) else
    RealSense (8086) else RealSense as the default."""
    code, out = _run(["lsusb"], timeout=5)
    if code == 0 and "03e7:" in out:
        return "oak"
    if code == 0 and "8086:0b" in out:
        return "realsense"
    return "oak" if (code == 0 and "03e7" in out) else "realsense"


def clips_for(group: str) -> list[str]:
    d = os.path.join(DATA_DIR, "rawdata", "clips", group)
    if not os.path.isdir(d):
        return []
    return sorted(f for f in os.listdir(d) if f.endswith(".npz"))


# ----- Wuji Hand 2 link management -------------------------------------------
# The hand presents as a USB network interface whose kernel name follows its
# adapter MAC (enx<mac>), so every replug invalidates an interface-name-pinned
# NetworkManager profile. These helpers re-detect the interface and repoint the
# profile; they only run when the operator presses the dashboard buttons.

HAND_PROFILE = "wuji-hand"


def _run(cmd: list[str], timeout: float = 25.0) -> tuple[int, str]:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
        return 1, str(exc)


def _hand_ifaces() -> list[dict]:
    base = "/sys/class/net"
    out = []
    try:
        names = sorted(os.listdir(base))
    except OSError:
        return out
    for name in names:
        if not name.startswith("enx"):
            continue
        try:
            with open(os.path.join(base, name, "carrier")) as f:
                carrier = f.read().strip() == "1"
        except OSError:
            carrier = False
        out.append({"iface": name, "carrier": carrier})
    return out


def _scan_hand() -> dict:
    code, out = _run([sys.executable, "-c", (
        "import json, wuji_sdk\n"
        "devs = wuji_sdk.SdkManager.instance().scan()\n"
        "print('HANDSCAN:' + json.dumps("
        "[{'sn': d.sn, 'ip': d.ip} for d in devs]))\n")], timeout=30)
    for line in out.splitlines():
        if line.startswith("HANDSCAN:"):
            try:
                return {"devices": json.loads(line[len("HANDSCAN:"):])}
            except json.JSONDecodeError:
                break
    return {"devices": [], "error": out[-300:] if code else "scan output unparsed"}


def hand_check() -> dict:
    ifaces = _hand_ifaces()
    _, active = _run(["nmcli", "-t", "-f", "NAME,DEVICE", "connection", "show",
                      "--active"], timeout=10)
    bound = next((ln.split(":", 1)[1] for ln in active.splitlines()
                  if ln.startswith(HAND_PROFILE + ":")), None)
    scan = _scan_hand()
    devs = scan.get("devices", [])
    if devs:
        msg = "hand ONLINE: " + ", ".join(f"{d['sn']} @ {d['ip']}" for d in devs)
    elif not ifaces:
        msg = "no enx* USB network interface — is the hand plugged in and powered?"
    elif bound is None:
        msg = f"profile '{HAND_PROFILE}' not active — press Reconnect hand"
    elif not any(i["iface"] == bound and i["carrier"] for i in ifaces):
        msg = (f"profile bound to {bound} but link is down/renamed "
               f"({ifaces}) — press Reconnect hand")
    else:
        msg = "link up but no hand answered the scan — check hand power"
    return {"msg": msg, "ifaces": ifaces, "bound": bound, **scan}


def hand_reboot() -> dict:
    """Reboot the hand and wait for all joints to re-enumerate.

    Recovers supervisor-parked joints (seen: finger5's four drivers streaming
    diagnostics with zero error codes yet counted offline, hottest in the
    hand). clear_fault alone did not re-admit them; a reboot did.
    """
    code, out = _run([sys.executable, "-c", (
        "import time, wuji_sdk\n"
        "mgr = wuji_sdk.SdkManager.instance()\n"
        "h = mgr.connect(sn='WH2KA01260918005', device_name='wuji_hand_2',\n"
        "                options=wuji_sdk.ConnectOptions(enable_bridge=False))\n"
        "before = h.online_joints_count().get()\n"
        "h.reboot()\n"
        "mgr.disconnect_all()\n"
        "time.sleep(12)\n"
        "for _ in range(5):\n"
        "    try:\n"
        "        h = mgr.connect(sn='WH2KA01260918005', device_name='wuji_hand_2',\n"
        "                        options=wuji_sdk.ConnectOptions(enable_bridge=False))\n"
        "        print('HANDREBOOT:', before, '->', h.online_joints_count().get())\n"
        "        mgr.disconnect_all()\n"
        "        break\n"
        "    except Exception:\n"
        "        time.sleep(5)\n")], timeout=60)
    for line in out.splitlines():
        if "HANDREBOOT:" in line:
            return {"msg": "rebooted; joints online " + line.split("HANDREBOOT:")[1].strip()}
    return {"msg": f"reboot attempt finished without confirmation: {out[-200:]}"}


def hand_reconnect() -> dict:
    ifaces = _hand_ifaces()
    # Try every candidate, carrier-up first, and keep the first one on which
    # the hand actually answers a scan: binding blindly to the alphabetically
    # first enx* can grab an unrelated USB NIC and strand the hand.
    candidates = ([i["iface"] for i in ifaces if i["carrier"]]
                  + [i["iface"] for i in ifaces if not i["carrier"]])
    if not candidates:
        return {"msg": "no enx* interface to bind — plug in / power the hand first"}
    steps = []
    for target in candidates:
        code, out = _run(["nmcli", "connection", "modify", HAND_PROFILE,
                          "connection.interface-name", target], timeout=15)
        if code != 0:
            steps.append(f"{target}: modify failed ({out})")
            continue
        code, out = _run(["nmcli", "connection", "up", HAND_PROFILE], timeout=30)
        if code != 0:
            steps.append(f"{target}: up failed ({out})")
            continue
        scan = _scan_hand()
        devs = scan.get("devices", [])
        if devs:
            listing = ", ".join(f"{d['sn']} @ {d['ip']}" for d in devs)
            steps.append(f"{target}: hand ONLINE: {listing}")
            return {"msg": "; ".join(steps), **scan}
        steps.append(f"{target}: up, but no hand answered the scan")
    return {"msg": "; ".join(steps) + " — no candidate found the hand; check "
                   "hand power, then press Check hand"}


def make_handler(state: dict):
    observer: Proc = state["observer"]
    policy: Proc = state["policy"]
    stream_port: int = state["stream_port"]

    class Handler(BaseHTTPRequestHandler):
        disable_nagle_algorithm = True

        def log_message(self, *_):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if not n:
                return {}
            try:
                return json.loads(self.rfile.read(n))
            except json.JSONDecodeError:
                return {}

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/index"):
                body = PAGE.replace("__STREAM_PORT__", str(stream_port)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/state"):
                self._json({
                    "observer": {"running": observer.running,
                                 "pid": observer.proc.pid if observer.running else None,
                                 "log": list(observer.tail)[-60:]},
                    "policy": {"running": policy.running,
                               "pid": policy.proc.pid if policy.running else None,
                               "mode": state.get("policy_mode"),
                               "checkpoint": state.get("policy_label"),
                               "log": list(policy.tail)[-60:]},
                })
            elif self.path.startswith("/clips"):
                from urllib.parse import parse_qs, urlparse
                q = parse_qs(urlparse(self.path).query)
                group = q.get("group", [GROUPS[2]])[0]
                if group not in GROUPS:
                    self._json({"error": "unknown group"}, 400)
                    return
                self._json({"group": group, "clips": clips_for(group),
                            "policies": policies_for(group)})
            elif self.path.startswith("/preview"):
                from urllib.parse import parse_qs, urlparse
                q = parse_qs(urlparse(self.path).query)
                group = q.get("group", [""])[0]
                clip = q.get("clip", [""])[0]
                if (group not in GROUPS or os.sep in clip or "/" in clip
                        or clip not in clips_for(group)):
                    self._json({"error": "unknown group/clip"}, 400)
                    return
                status = ensure_preview(group, clip)
                if "status" in q:
                    mtime = (int(os.path.getmtime(preview_path(group, clip)))
                             if status == "ready" else 0)
                    self._json({"status": status, "v": mtime})
                    return
                if status != "ready":
                    self._json({"status": status}, 202)
                    return
                with open(preview_path(group, clip), "rb") as f:
                    body = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "max-age=3600")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            req = self._body()
            if self.path == "/observer/start":
                # Source auto-detect: OAK (MyriadX 03e7) if present, else
                # RealSense (8086). A request body {"source": "..."} overrides.
                src = req.get("source") or detect_camera_source()
                cmd = [sys.executable, "-u", os.path.join(DEPLOY_DIR, "scripts",
                                                          "pen_world_observer.py"),
                       "--source", src, "--stream-port", str(stream_port)]
                # The estimator solves each end block on its own and measures
                # the bottom head's roll online, so the SHIPPED layout
                # (config/pen_tags.json) is correct however the head is seated.
                # The hand-corrected layouts from earlier sessions baked one
                # day's roll into the geometry and went stale the next; pass a
                # layout only when the operator deliberately provides one.
                override = os.path.join(DEPLOY_DIR, "config", "pen_tags_override.json")
                if os.path.exists(override):
                    cmd += ["--tag-layout", override]
                group = req.get("group", GROUPS[2])
                clip = req.get("clip", "")
                if group in GROUPS and os.sep not in clip and "/" not in clip:
                    clips = clips_for(group)
                    if clip not in clips:
                        clip = clips[0] if clips else ""
                    if clip:
                        cmd += ["--mj-overlay",
                                os.path.join(DATA_DIR, "rawdata", "clips", group, clip)]
                self._json({"msg": observer.start(cmd)})
            elif self.path == "/observer/stop":
                self._json({"msg": observer.stop()})
            elif self.path == "/policy/start":
                # Instant guard: the runtime refuses to start without a live
                # tracked pen anyway, but only after loading everything. Check
                # the observer's status here so the operator hears in 1 s.
                try:
                    import urllib.request
                    with urllib.request.urlopen(
                            f"http://127.0.0.1:{stream_port}/status.json",
                            timeout=2) as r:
                        ost = json.load(r)
                    if not ost.get("world_fixed"):
                        self._json({"msg": "not starting: observer world frame "
                                           "not FIXED — show the wrist tag"}, 409)
                        return
                    if not ost.get("published"):
                        self._json({"msg": "not starting: pen not currently "
                                           "tracked — bring the pen into view "
                                           "(status line must show a pen pose)"},
                                   409)
                        return
                except OSError:
                    self._json({"msg": "not starting: observer is not running "
                                       "(start it first)"}, 409)
                    return
                group = req.get("group", GROUPS[2])
                clip = req.get("clip", "")
                if group not in GROUPS or os.sep in clip or "/" in clip:
                    self._json({"msg": "bad group/clip"}, 400)
                    return
                clips = clips_for(group)
                if clip not in clips:
                    clip = clips[0] if clips else ""
                if not clip:
                    self._json({"msg": f"no clips found for {group}"}, 400)
                    return
                # Checkpoint: the released policy unless the page picked another
                # one from this group's folder. Only names the folder actually
                # contains are accepted, so the request cannot point elsewhere.
                wanted = req.get("policy") or RELEASED_POLICY
                chosen = next((entry for entry in policies_for(group)
                               if entry["file"] == wanted), None)
                if chosen is None:
                    self._json({"msg": f"no checkpoint {wanted!r} for {group}"}, 400)
                    return
                onnx = os.path.join(DATA_DIR, "checkpoints", group, chosen["file"])
                npz = os.path.join(DATA_DIR, "rawdata", "clips", group, clip)
                cmd = [sys.executable, "-u", "-m", "runtime",
                       "--policy", onnx, "--motion", npz, "--no-sim"]
                stub = bool(req.get("no_hardware", True))
                if stub:
                    cmd.append("--no-hardware")
                state["policy_mode"] = "STUB" if stub else "REAL"
                state["policy_label"] = chosen["label"]
                if req.get("hand_sn"):
                    cmd += ["--hand-sn", str(req["hand_sn"])]
                # Every run records sysid data: per-tick proprio/actions/pen in
                # the runtime, the raw camera stream in the observer, and a
                # snapshot of every calibration that defines the rig.
                run_dir = make_sysid_run_dir(group, clip, state["policy_mode"], chosen)
                cmd += ["--sysid-record", run_dir]
                state["sysid_dir"] = run_dir
                msg = policy.start(cmd)
                # Freeze the observer's live 1 Hz base identification: the
                # world frame must not move under a running policy.
                _run(["curl", "-s", "-X", "POST",
                      f"http://127.0.0.1:{stream_port}/basemode",
                      "-d", '{"live": false}'], timeout=5)
                _run(["curl", "-s", "-X", "POST",
                      f"http://127.0.0.1:{stream_port}/record",
                      "-d", json.dumps({"path": run_dir})], timeout=5)
                self._json({"msg": f"{msg} | sysid -> {os.path.basename(run_dir)}"})
            elif self.path == "/policy/stop":
                # The runtime's SIGINT path opens a controller and eases the
                # hand open (~3 s) before Session.close(); a short grace would
                # SIGKILL it mid-easing with the hand energized.
                msg = policy.stop(grace_s=25.0)
                _run(["curl", "-s", "-X", "POST",
                      f"http://127.0.0.1:{stream_port}/basemode",
                      "-d", '{"live": true}'], timeout=5)
                _run(["curl", "-s", "-X", "POST",
                      f"http://127.0.0.1:{stream_port}/record",
                      "-d", '{"off": true}'], timeout=5)
                self._json({"msg": msg})
            elif self.path == "/policy/key":
                key = req.get("key")
                data = {"enter": b"\n", "r": b"r"}.get(key)
                if data is None:
                    self._json({"msg": "unknown key"}, 400)
                    return
                self._json({"msg": policy.send(data)})
            elif self.path == "/hand/check":
                self._json(hand_check())
            elif self.path == "/hand/reconnect":
                self._json(hand_reconnect())
            elif self.path == "/hand/reboot":
                if policy.running:
                    self._json({"msg": "refusing to reboot the hand while the "
                                       "policy is running — Stop wuji2 first"}, 409)
                    return
                self._json(hand_reboot())
            else:
                self.send_response(404)
                self.end_headers()

    return Handler


PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Wuji PenSpin deployment practice</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 16px; background: #111; color: #ddd; }
  h1 { font-size: 18px; } h2 { font-size: 14px; margin: 8px 0 4px; color: #9cf; }
  #cols { display: flex; gap: 16px; align-items: flex-start; flex-wrap: wrap; }
  #cam { max-width: 820px; } #cam img { width: 100%; border: 1px solid #444; background: #000; min-height: 240px; }
  #panel { min-width: 420px; flex: 1; }
  button { margin: 2px; padding: 6px 14px; border-radius: 6px; border: 1px solid #555;
           background: #2a2a2a; color: #eee; cursor: pointer; font-size: 14px; }
  button:hover { background: #3a3a3a; }
  button.primary { background: #0a5; color: #fff; border-color: #0a5; }
  button.danger { background: #a33; color: #fff; border-color: #a33; }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 5px; margin-right: 6px; }
  .on { background: #0f0; } .off { background: #f33; }
  pre { background: #000; border: 1px solid #333; padding: 8px; height: 190px; overflow-y: auto;
        font-size: 11px; white-space: pre-wrap; margin: 4px 0 12px; }
  #obsstatus { font-size: 13px; color: #fc6; margin: 4px 0; }
  select, label { font-size: 13px; } select { background:#222; color:#eee; border:1px solid #555; padding:3px; }
</style></head><body>
<h1>Wuji Hand 2 &middot; PenSpin deployment practice (localhost debug)</h1>
<div id="cols">
  <div id="cam">
    <h2>observer stream (RealSense)</h2>
    <img id="mjpeg" alt="observer stream appears here once the observer is started">
    <div id="obsstatus">observer status: &ndash;</div>
    <button onclick="startObserver()" class="primary">Start observer</button>
    <button onclick="post('/observer/stop')" class="danger">Stop observer</button>
    <button onclick="resample()">Resample world frame (w)</button>
    <h2>mujoco ghost &middot; tag calibration (moves the ghost in the TAG frame)</h2>
    <div>
      <label><input type="checkbox" id="ovon" checked onchange="overlayToggle()"> ghost overlay</label>
      &nbsp; translate 5mm:
      <button onclick="nudgeP(0,-0.005)">X&minus;</button><button onclick="nudgeP(0,0.005)">X+</button>
      <button onclick="nudgeP(1,-0.005)">Y&minus;</button><button onclick="nudgeP(1,0.005)">Y+</button>
      <button onclick="nudgeP(2,-0.005)">Z&minus;</button><button onclick="nudgeP(2,0.005)">Z+</button>
    </div>
    <div>
      rotate 2&deg;:
      <button onclick="nudgeR(0,-2)">RX&minus;</button><button onclick="nudgeR(0,2)">RX+</button>
      <button onclick="nudgeR(1,-2)">RY&minus;</button><button onclick="nudgeR(1,2)">RY+</button>
      <button onclick="nudgeR(2,-2)">RZ&minus;</button><button onclick="nudgeR(2,2)">RZ+</button>
      &nbsp; coarse: <button onclick="nudgeR(2,90)">RZ+90&deg;</button>
      <button onclick="nudgeR(2,-90)">RZ&minus;90&deg;</button>
      &nbsp; <button onclick="cal({op:'reset'})">Reset</button>
      <button onclick="saveCal()" class="primary">Save calibration</button>
      <div id="calmsg" style="font-size:12px;color:#fc6"></div>
    </div>
  </div>
  <div id="panel">
    <h2><span id="obsdot" class="dot off"></span>observer log</h2>
    <pre id="obslog"></pre>
    <h2><span id="poldot" class="dot off"></span>wuji2 policy control <span id="polmode" style="color:#f90"></span></h2>
    <div>
      <label>group <select id="group"></select></label>
      <label>clip <select id="clip"></select></label>
      <label>checkpoint <select id="policy"></select></label>
      <label><input type="checkbox" id="nohw"> no-hardware (stub hand; unchecked = REAL hand moves)</label>
    </div>
    <div style="margin-top:4px">
      <video id="prevvid" width="320" height="240" autoplay loop muted
             style="border:1px solid #444;background:#000"></video>
      <div id="prevmsg" style="font-size:12px;color:#9cf">
        reference trajectory preview: pick a group/clip</div>
    </div>
    <div style="margin-top:6px">
      <button onclick="startPolicy()" class="primary">Start wuji2</button>
      <button onclick="post('/policy/stop')" class="danger">Stop wuji2</button>
      <button onclick="post('/policy/key',{key:'enter'})">Enter (FROZEN&rarr;HOLD&rarr;POLICY)</button>
      <button onclick="post('/policy/key',{key:'r'})">Reset (r)</button>
    </div>
    <div style="margin-top:6px">
      <button onclick="handAct('/hand/check')">Check hand</button>
      <button onclick="handAct('/hand/reconnect')">Reconnect hand (repoint NIC profile)</button>
      <button onclick="handAct('/hand/reboot')">Reboot hand (recover offline joints, ~20s)</button>
      <span id="handstat" style="font-size:13px;color:#fc6">hand: unknown</span>
    </div>
    <pre id="pollog"></pre>
  </div>
</div>
<script>
const GROUPS = ["01_single_axis","02_continuous_single_axis","03_continuous_multi_axis",
                "04_stable_grasp_rotation","05_multi_axis_two_rotations"];
const sp = __STREAM_PORT__;
const gsel = document.getElementById('group'), csel = document.getElementById('clip');
const psel = document.getElementById('policy');
GROUPS.forEach(g => gsel.add(new Option(g, g)));
gsel.value = "03_continuous_multi_axis";
let prevSeq = 0;
async function loadPreview() {
  const seq = ++prevSeq;
  const g = gsel.value, c = csel.value;
  if (!c) return;
  const vid = document.getElementById('prevvid');
  const msg = document.getElementById('prevmsg');
  for (let i = 0; i < 60; i++) {
    if (seq !== prevSeq) return;  // selection changed under us
    const r = await fetch(`/preview?group=${g}&clip=${c}&status=1`,
                          {method: 'GET'}).catch(() => null);
    const j = r ? await r.json().catch(() => ({})) : {};
    if (j.status === 'ready') {
      vid.src = `/preview?group=${g}&clip=${c}&v=${j.v || 0}`;
      msg.textContent = `reference trajectory: ${g} / ${c} (kinematic playback)`;
      return;
    }
    msg.textContent = `rendering reference preview for ${c}... (~20 s first time)`;
    await new Promise(res => setTimeout(res, 3000));
  }
  msg.textContent = 'preview render timed out — check dashboard log';
}
async function loadClips() {
  const r = await fetch('/clips?group=' + gsel.value); const j = await r.json();
  csel.innerHTML = ''; (j.clips || []).forEach(c => csel.add(new Option(c, c)));
  // Checkpoints trained for this group; keep the current pick if it still exists.
  const keep = psel.value;
  psel.innerHTML = ''; (j.policies || []).forEach(p => psel.add(new Option(p.label, p.file)));
  if ([...psel.options].some(o => o.value === keep)) psel.value = keep;
  loadPreview();
}
gsel.onchange = loadClips; csel.onchange = loadPreview; loadClips();
async function post(path, body) {
  const r = await fetch(path, {method: 'POST', body: JSON.stringify(body || {})});
  const j = await r.json().catch(() => ({}));
  if (j.msg) console.log(j.msg);
}
async function startPolicy() {
  const r = await fetch('/policy/start', {method: 'POST', body: JSON.stringify(
    {group: gsel.value, clip: csel.value, policy: psel.value,
     no_hardware: document.getElementById('nohw').checked})}).catch(()=>null);
  const j = r ? await r.json().catch(() => ({})) : {};
  if (r && !r.ok && j.msg) {
    document.getElementById('polmode').textContent = '— ' + j.msg;
  }
}
function startObserver() { post('/observer/start', {group: gsel.value, clip: csel.value}); }
function resample() { fetch('http://127.0.0.1:' + sp + '/resample', {method: 'POST'}).catch(()=>{}); }
function cal(body) {
  return fetch('http://127.0.0.1:' + sp + '/tagcal',
               {method: 'POST', body: JSON.stringify(body)}).catch(()=>null);
}
async function saveCal() {
  const el = document.getElementById('calmsg');
  const r = await cal({op: 'save'});
  if (!r || !r.ok) { el.textContent = 'save failed (observer running?)'; return; }
  let msg = 'calibration saved to config/tag_frame.yaml';
  try {
    const s = await (await fetch('/state')).json();
    if (s.policy.running) {
      msg += ' — RESTART wuji2 to apply: the running policy still uses the old calibration';
    }
  } catch (e) {}
  el.textContent = msg;
}
function nudgeP(i, s) { const d = [0, 0, 0]; d[i] = s; cal({op: 'nudge', dpos: d}); }
function nudgeR(i, deg) { cal({op: 'nudge', drot: [i, deg]}); }
function overlayToggle() {
  fetch('http://127.0.0.1:' + sp + '/overlay', {method: 'POST',
    body: JSON.stringify({on: document.getElementById('ovon').checked})}).catch(()=>{});
}
async function handAct(path) {
  const el = document.getElementById('handstat');
  el.textContent = 'hand: checking...';
  try {
    const r = await fetch(path, {method: 'POST', body: '{}'});
    const j = await r.json();
    el.textContent = 'hand: ' + (j.msg || 'no response');
  } catch (e) { el.textContent = 'hand: dashboard error'; }
}
let streaming = false, streamPid = null;
const img = document.getElementById('mjpeg');
img.onerror = () => { streaming = false; };  // next tick re-arms the stream
async function tick() {
  try {
    const s = await (await fetch('/state')).json();
    document.getElementById('obsdot').className = 'dot ' + (s.observer.running ? 'on' : 'off');
    document.getElementById('poldot').className = 'dot ' + (s.policy.running ? 'on' : 'off');
    document.getElementById('polmode').textContent =
      s.policy.running && s.policy.mode
        ? '— running ' + s.policy.mode + ' hand · ' + (s.policy.checkpoint || 'released') : '';
    for (const [id, log] of [['obslog', s.observer.log], ['pollog', s.policy.log]]) {
      const el = document.getElementById(id);
      const atEnd = el.scrollTop + el.clientHeight >= el.scrollHeight - 8;
      el.textContent = (log || []).join('\\n');
      if (atEnd) el.scrollTop = el.scrollHeight;
    }
    // (Re)connect the MJPEG stream whenever the observer (re)starts: a
    // restarted observer leaves the old <img> connection dead-frozen.
    if (s.observer.running && (!streaming || s.observer.pid !== streamPid)) {
      img.src = 'http://127.0.0.1:' + sp + '/stream?pid=' + s.observer.pid;
      streaming = true; streamPid = s.observer.pid;
    } else if (!s.observer.running && streaming) {
      img.removeAttribute('src'); streaming = false; streamPid = null;
    }
    if (s.observer.running) {
      try {
        const o = await (await fetch('http://127.0.0.1:' + sp + '/status.json')).json();
        const fix = o.world_fixed ? 'FIXED' :
          `sampling ${o.world_samples}/${o.world_samples_needed}` +
          (o.world_tag_seen ? ' (tag seen)' : ' (show wrist tag id 0)');
        const pen = o.pen_pose ? `pen ${o.pen_tags} tags, reproj ${(o.reproj_px||0).toFixed(2)}px`
                  : (o.predicted ? `pen COASTING ${(o.coast_ms||0).toFixed(0)}ms (predicted)`
                                 : `no pen pose${o.rejection ? ': ' + o.rejection : ''}`);
        const twist = (o.omega_radps == null) ? '' :
          ` | ${(o.omega_radps||0).toFixed(1)} rad/s, ${((o.speed_mps||0)*100).toFixed(0)} cm/s`;
        document.getElementById('obsstatus').textContent =
          `world frame ${fix} | ${pen}${twist} | ${(o.fps||0).toFixed(1)} FPS`;
        const ov = document.getElementById('ovon');
        if (o.overlay && ov.checked !== !!o.overlay.enabled && document.activeElement !== ov) {
          ov.checked = !!o.overlay.enabled;  // reflect the observer's actual state
        }
      } catch (e) {}
    } else {
      document.getElementById('obsstatus').textContent = 'observer stopped';
    }
  } catch (e) {}
  setTimeout(tick, 1000);
}
tick();
</script></body></html>
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8787, help="dashboard port")
    ap.add_argument("--stream-port", type=int, default=8788,
                    help="observer MJPEG port (passed to the observer)")
    args = ap.parse_args()

    state = {
        "observer": Proc("observer"),
        "policy": Proc("wuji2-policy", use_pty=True),
        "stream_port": args.stream_port,
    }
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    httpd.daemon_threads = True
    print(f"[dashboard] http://127.0.0.1:{args.port}  (observer stream on :{args.stream_port})")

    # Children run in detached sessions, so a dashboard killed by SIGTERM or
    # SIGHUP (closed terminal, logout, kill) would orphan them: the runtime
    # then dies on EIO from its closed PTY WITHOUT easing the hand open or
    # disabling the joints. Funnel those signals into the same cleanup path
    # as Ctrl+C.
    def _shutdown(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGHUP, _shutdown)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if state["policy"].running:
            print("[dashboard] stopping wuji2 policy (hand eases open, ~up to 25 s)")
            print(state["policy"].stop(grace_s=25.0))
        if state["observer"].running:
            print("[dashboard] stopping observer")
            print(state["observer"].stop())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
