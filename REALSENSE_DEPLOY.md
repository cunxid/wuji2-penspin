# PenSpin deployment with Wuji Hand 2 + Intel RealSense (local setup)

Standalone testing rig extracted from [wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab)'s
`deploy/pen_spin`, replacing the Hikrobot/MVS camera with an Intel RealSense color
stream (no MVS SDK needed) and bundling the hand/pen MJCF assets, released ONNX
checkpoints, and motion clips so it installs with `uv sync` alone. The torch
training stack is not included; only the torch-free deploy runtime.

## What was added over upstream

- `scripts/pen_world_observer.py`: new `--source realsense`
  (plus `--camera-config`, `--rs-serial`). Factory intrinsics/distortion are read
  from the device at startup and override the YAML, so no manual calibration is
  needed to start. ROI saves (`s` key) now write to the active config file.
- `config/camera_realsense.yaml`: stream mode + exposure/gain.
  Default 848x480 @ 60 FPS color, 5 ms fixed exposure (auto-exposure disabled).
- `pyproject.toml`: `pyrealsense2` (RealSense) and `depthai` (OAK) camera sources.

## Verified offline (no hardware attached)

- All 5 released `policy.onnx` files run inference (obs 155 -> act 20).
- `uv run pytest tests`: all pass.
- Synthetic observer + `python -m runtime --no-hardware --no-sim`: full preflight
  passes (policy, clip, obs builder, stub hand, camera stream) and the runtime
  reaches FROZEN awaiting Enter.
- `--source realsense` with no device fails cleanly ("No device connected").

## Debug dashboard (deployment practice)

`uv run scripts/debug_dashboard.py` then open http://127.0.0.1:8787
(localhost only, no auth). One page with:

- the observer's annotated camera view as a live MJPEG stream
  (`pen_world_observer.py --stream-port` serves `/stream` + `/status.json` +
  `POST /resample`; drawing/encoding only happens while a client watches),
- Start/Stop for the observer, a world-frame resample button, and a live
  world-fixed / pen-pose / FPS status line,
- Start/Stop for the wuji2 policy process with group + clip selectors and a
  `no-hardware` (stub hand) checkbox, plus Enter and Reset(r) buttons. The
  policy runs under a PTY so the runtime keeps its interactive
  FROZEN -> HOLD -> POLICY gating (a piped stdin would skip FROZEN and start
  the hand immediately); Stop sends SIGINT, which eases the hand open first.

Verified live on the bench (2026-11-24): world frame FIXED off the base-station
tag, pen tracked at ~0.5-0.8 px reproj / 30 FPS, runtime placement gate
correctly refusing Enter while the pen is reversed, clean SIGINT shutdown.

## Tracking filter and dropout coasting

The observer now publishes an alpha-beta filtered pose by default
(`--no-smooth` restores upstream raw PnP). On frames where PnP fails it
extrapolates the last estimated twist (constant linear + angular velocity)
for up to `--coast-ms` (default 250 ms) instead of publishing nothing — a
held/absent pose reads as a frozen pen (zero velocity) to the policy mid-spin.
Coasted samples carry `"predicted": true` on the wire and show as COASTING in
the stream overlay and dashboard status. Bench-validated against a synthetic
12 rad/s spin with 25% dropped frames at 30 FPS: steady-state 2.0 mm / 1.7 deg
on measured frames (raw noise 3.1 mm / 1.5 deg), 4.1 mm / 3.4 deg while
coasting (a 200 ms hold would be off by up to 138 deg). Reinitializes on
>150 mm jumps or >0.5 s gaps rather than filtering through a teleport.

The observer also falls back automatically when the configured stream mode is
unavailable (e.g. the D435 on a USB 2 port only offers 1280x720 at 15 FPS) and
prints the available rates; plug the camera into a USB 3 port for 30 FPS.

## MuJoCo ghost overlay and tag recalibration

`pen-observer --mj-overlay <clip.npz>` (the dashboard passes the selected clip
automatically) renders the deploy scene — hand at its mount, the clip's
first-frame pen, the tag axis markers — from the real camera's calibrated pose
and blends it into the stream once the world frame fixes. Correspondence chain:
`T_scene<-cam = T_scene<-palm (scene mount) o T_palm<-tag (physical calibration)
o T_tag<-cam (world fix)`. Note the scene world is intentionally NOT the
physical tag frame; the chain goes through the palm.

The ghost shows where the policy believes the hand and start pen are. If the
wrist tag is not at the official mount placement (e.g. taped to the base
station), the ghost will not sit on the real hand: use the dashboard's
tag-calibration nudges (tag-frame translations, palm-centred rotations, coarse
RZ±90°) until the ghost hand covers the physical hand, then Save — this writes
`config/tag_frame.yaml` (TAG_IN_PALM override), which
`pen_in_palm` and therefore the policy runtime load on next start. Delete the
YAML to return to the official calibration.

## Choosing the checkpoint (2026-11-29)

The dashboard has a "checkpoint" dropdown next to group and clip. For each
motion group it lists the released policy (`policy.onnx`, the default) and
every `policy_<name>.onnx` found in
`data/checkpoints/<group>/`. Everything else on
the page is unchanged; the header shows which checkpoint is running and the
sysid run folder and `run_meta.json` are tagged with it.

Policies trained in Dex-Supermimic (same 155-value observation, same
residual-on-reference action interface, same clips) are exported with:

    cd ../Dex-Supermimic
    uv run python export_deploy_onnx.py --checkpoint logs/.../model_final.pt --name <tag> [--label "..."]

The export writes the ONNX plus a JSON holding the label and a few reference
input/output pairs. Currently exported: `policy_diffsim.onnx` under Group 3 =
the differentiable-simulation run `2026-11-16_22-07-48-diffsim-onpolicy`,
iteration 8000 (the deploy runtime reproduces the trained actor to 3e-7; a
stub-hand dry run completes the clip), and `policy_worldmodel.onnx` = the
SuperMimic world-model run `2026-11-05_03-04-28`, iteration 8000.

Holding and spinning are one policy. After the first Enter the runtime runs the
same network every 20 ms with the clip stopped on its first frame
(`runtime/loop.py`); training sends 15% of resets through such a hold of
0.5-3 s (`first_frame_hold_*` in `env_cfgs.py`).

The three Group 3 checkpoints in the Wuji simulation, 64 worlds, 4 s hold then
the clip (lost = pen more than 50 mm or 60 deg from the reference):

| checkpoint | clean: lost in hold | clean: lost by 8 s of spin | disturbed: lost in hold | disturbed: lost by 8 s of spin |
| --- | --- | --- | --- | --- |
| released (Wuji PPO) | 0% | 0% | 0% | 8% |
| SuperMimic world model | 0% | 36% | 19% | 89% |
| diff-sim | 16% | 100% | 72% | 100% |

"Disturbed" is the training environment at full curriculum (sensor noise,
camera model, pushes on the pen, fingertip bumps, action dropouts, start-state
noise). Both Dex-Supermimic runs trained with that curriculum at zero
throughout: it is paced on real-environment steps and they reached 20,064 of
the 40,000-step warmup. On the real hand (2026-11-29) the diff-sim policy
pushed a pen placed 15 mm from the reference to 48 mm within 0.5 s of the
first Enter; the released policy keeps it at 13-17 mm.

## Tag-to-palm calibration from depth (2026-11-29)

Aligning the ghost by eye leaves depth along the viewing ray unresolved; every
eyeballed calibration on this rig was tens of millimetres off once the camera
moved (the last one by 70 mm). Measure it instead, with the observer stopped,
the hand powered and still, and the wrist tag plus the whole hand in view:

    uv run scripts/calibrate_tag_frame_depth.py

It reads the hand's joint angles, captures aligned depth from the RealSense,
segments the dark-gloved hand in the tag frame, and ICP-fits the hand model's
visible surface to the measured one. It writes `config/tag_frame.yaml` and a
check image `config/tag_frame_fit.jpg` (yellow = model, red = measured hand),
and refuses to write if the surface residual exceeds 8 mm. Current result:
palm in tag = (36.6, 69.1, 5.5) mm, residual 3.9 mm, repeatable to 1 mm across
two captures. The calibration belongs to the base station (tag vs hand), not to
the camera pose: redo it only if the tag or the hand mount moves. `--dry-run`
fits without writing; `--dark-threshold` and the range options adapt it to a
different glove or mount direction.

## Two-block pen solver (2026-11-29)

The end blocks are each rigid, but the head pressed onto the shaft gets
re-seated at an arbitrary roll (measured ~180 deg one session, ~2 deg another),
so no fixed two-block layout stays correct. `lib/pen_pose.py` therefore:

- solves each end block on its own tags, against the SHIPPED
  `config/pen_tags.json` (the hand-corrected `pen_tags_calibrated.json` and
  `pen_tags_top_only.json` are no longer used; `pen_tags_override.json` is the
  only layout the dashboard will pass, and only if you create it);
- fuses the two on the shaft axis through the block centres (214 mm baseline),
  which also picks the right planar twin for a block seen on one face;
- measures the bottom head's roll online (`bottom_roll_deg` in status.json) and
  uses it for a joint refinement over every tag (`solve_mode: joint`);
- with one block in view, prefers the better-conditioned block (two faces over
  one, more tags over fewer) rather than the lowest reprojection error.

Detection runs on a 2x cubic-upsampled crop that follows the pen ("search 2x"
box in the stream). At 848x480 the tags are 13-19 px wide, about 2 px per cell;
the upsampled crop raised recall on the far block from 17% to 85% and is
cheaper than a full-frame pass. The policy only consumes two points on the
shaft axis, so roll about the shaft never reaches it.

Resting pen, D405 848x480@90, before -> after: shaft-axis spread (p95) 74 deg
-> 0.1 deg; jumps >10 deg per 3 s 28 -> 0; depth noise 33 mm -> 0.2 mm; tags
used per frame ~2 -> 4-6. Synthetic moving pen with the head rolled 0/37/137/
180/-95 deg: axis error 0.2 deg median, 0.6 deg p95, roll recovered to 0.3 deg
(`tests/test_pen_pose_blocks.py`). Exposure default is now 1 ms / gain 248
(static wobble 0.16 deg) to limit motion smear while spinning; adjust live with
`POST :8788/exposure {"exposure_us": ..., "gain": ...}`.

## Hand 2 network (this rig)

The hand presents as a USB network interface (currently `enx6c1ff75a0465` —
the name follows the adapter MAC and changes if replugged) with a static
device IP `192.168.1.111:7447` (UDP/Zenoh). NetworkManager profile `wuji-hand`
assigns `192.168.1.2/24` (required for the unicast control session — broadcast
discovery alone is not enough) plus `10.42.0.1/24`. After a replug:
`nmcli connection modify wuji-hand connection.interface-name <new-ifname> &&
nmcli connection up wuji-hand`. Verified: SDK scan finds
sn=WH2KA01260918005, adapter connects, 20/20 joints online, live joint reads.

## Deployment steps (with hardware)

1. Plug the RealSense into USB 3 (a USB 2 link caps the color modes; `rs-enumerate-devices`
   or the observer startup line shows the active mode). Plug in / power the Hand 2.
2. Rig per the upstream wuji-mjlab `src/wuji_mjlab/tasks/pen_spin/docs/setup.md`:
   right Hand 2 on its jig, 250 mm tagged pen, wrist AprilTag36h11 id 0 (50.4 mm),
   oblique camera view that sees both pen ends + wrist tag with minimal occlusion.
3. Terminal 1 — observer:
   `uv run scripts/pen_world_observer.py --source realsense --preview`
   Keep the wrist tag visible until the world frame reports FIXED; check the pen
   wireframe tracks the physical pen without flips/dropouts; `w` resamples.
   Exposure/gain/stream mode: edit `config/camera_realsense.yaml`
   (or `--exposure-us` for one run). If tags blur at speed, lower exposure before
   raising gain.
4. Terminal 2 — policy (Group 3 example):
   `uv run python -m runtime \
     --policy data/checkpoints/03_continuous_multi_axis/policy.onnx \
     --motion data/rawdata/clips/03_continuous_multi_axis/clip_001.npz`
   Clear the hand's motion area. First Enter = HOLD (refused if the pen pose is
   stale/off by >50 mm/>60 deg/end-for-end), second Enter = POLICY, `r` = reset,
   Ctrl+C = exit (not an e-stop).

## Caveats

- The policies were trained and demonstrated against a 90 FPS global-shutter
  Hikrobot; RealSense color is rolling-shutter and tops out at 60 FPS at 848x480.
  Expect somewhat noisier pen poses and possibly lower spin success; keep exposure
  short (<= 5 ms) to limit rolling-shutter skew and motion blur. 1280x720@30 trades
  the opposite way (sharper tags, staler poses).
- D400-family color streams report inverse Brown-Conrady distortion; the observer
  uses the coefficients as plumb-bob (standard practice, small bias) and prints a
  NOTE when they are nonzero. Chessboard-calibrate into a copy of the YAML if PnP
  residuals look high.
- 18 mm tag faces at 848x480 want the camera fairly close (~0.4-0.6 m) to keep
  enough pixels per tag; watch the `reproj px` readout in the preview.

## Bench results (2026-11-24, D435 SN 943222070387, USB 3.2, pen at 0.60 m)

- 848x480: tags detect (~19 px) but the pen PnP fails every frame
  ("behind camera" — quads too coarse). 1280x720: 95-100% pose rate at 30 FPS,
  reproj ~0.55 px, 4-5 tags/frame. Default config switched to 1280x720 @ 30.
  To run 848x480 @ 60 instead, bring the camera to <= 0.45 m.
- Wrist AprilTag (36h11 id 0, 50.4 mm) was not in the scene — print/mount it
  before deployment; without it the world frame never fixes and the policy
  gets no poses. (The 4x4 ArUco sheets on the bench are from another project
  and are ignored.)
