# The v3n8 reference (Wuji clip_002 retargeted), tracked by policy ftA 10000

This folder contains the reference motion that the released policy tracks, where that motion came from, and flat per-frame tables for checking the lab's perception and joint readings against what the policy expects.

- **Policy**: ftA `model_10000.pt` (sha256 `3c7d7c4bbecdd21e93290f3510800684c30964e917c884420fe4d1709ac216dd`), run `2026-12-03_10-32-53_ftA`, task `OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR`.
- **Reference it tracks**: clip `orcahand_v1_lab20261130_v3n8/clip_002`, sha256 `b23673335dd2d37023618ea41760d1c37284c0ab0fcff103390a46997adefd74`. The policy was fine-tuned on exactly this clip.
- The reference does not depend on the checkpoint. Only the policy identification (the first line above and Section 7, item 9) is specific to ftA 10000.

Every convention below was checked against the running training environment (mjlab play config, CPU), not only read from the code. `tools/export_demonstration.py` regenerates the tables and repeats the checks; the results are in `verification.json`. "Demonstration" in the file names of this folder means this reference.

> **The v3n8 reference is not a lab recording.** It is the Wuji official pen-spin dataset clip `02_continuous_single_axis/clip_002` (MediaPipe hand landmarks + pen pose, 658 frames at 50 Hz; wuji-mjlab v2026.10.22 assets) retargeted to OrcaHand v1, refitted to the joint ranges measured on the lab hand on 2026-11-30, V3 "v3n" variant (trimmed at source frame 92 = 1.84 s, retimed ×1.228 to the measured servo speed/acceleration budget, 695 frames), then sliced at v3n frame 64 (source 0.818 s after the trim) = "v3n8" (631 frames). "20261130" in the names is the date of the lab **hardware measurements** (servo response and the encoder-ticks-to-joint-angle map, `orcahand_sim2real_info_20261130/`). No lab capture of this motion exists, and the data has no "raw lab time". To compare the lab's current perception with this motion, use the v3n8 reference in the palm frame (Section 8). The Wuji source pen trajectory, mapped into the same palm frame, is included for context only: it is 16.9 mm (median) and at most 26.6 mm away from what the policy tracks (Section 7).

## 1. At a glance

| Item | Value |
|---|---|
| Clip length | 631 frames (v3n8 frames 0..630) at 50 fps, one frame per 0.02 s control tick: **12.62 s of frames** (631 × 0.02, `references.json` `duration_s`), **12.60 s span** from frame 0 to frame 630. |
| Start | v3n frame 64 = source frame 132.890 = source time 2.658 s = **0.818 s after the V3 trim**. "Source 0.8 s" is the nominal value; `make_late_start.py` picks the first v3n frame at or after it. |
| End | source frame 657 (the last frame of the 658-frame Wuji source clip) = 11.300 s after the trim |
| Pen motion | v3n8 frames 0..530 (source frames ≤ 558). Frames 531..630 (2.0 s) are the source's static tail: the hand and pen are almost still (joints change by ≤ 1.7 mrad per frame, the pen by ≤ 0.07 mm per frame). |
| Speed relative to the source | 1.202× slower over the whole clip, 1.250× slower over the moving part. The local stretch varies: each v3n8 frame (one control tick) advances **0.30 to 1.00 source frames**. `references.json` `time_scale` 1.2283 is the value for v3n, copied unchanged. |
| Joint targets | 16 finger joints, MuJoCo qpos in radians. All values lie inside the action clamp `command_range_rad`; some sit exactly on its boundary (Section 2). |
| Pen in the palm frame | x −0.025..−0.006 m, y 0.048..0.090 m, z 0.045..0.087 m. Speed: median 1.6 cm/s, max 9.3 cm/s. Shaft rotation rate: median 22°/s, max 170°/s. |

## 2. Conventions (verified in the running env)

- **Units**: metres, radians, seconds. `ticks_*` are Feetech STS3215 encoder ticks under the 2026-11-30 linear map (`profile.json`).
- **Quaternions**: `[qw, qx, qy, qz]`, scalar first, Hamilton. A pose `[x, y, z, qw, qx, qy, qz]` gives the child frame's origin and orientation in the parent frame, as in MuJoCo, mjlab, the perception `bridge.py` and the deploy `geometry.py`. The reader normalizes quaternions on load. The policy never sees a quaternion directly (see below).
  - **The sign is not canonical across files.** q and −q are the same rotation. This folder keeps the raw sign: 97 of 631 rows have `pen_palm_qw` < 0 (290 of 631 for `pen_w_qw`). The rollout traces in `../rollouts` store w ≥ 0. Compare rotations (for example the angle of q_a⁻¹ ⊗ q_b, or |⟨q_a, q_b⟩|) or shaft axes, never quaternion components.
- **World frame** (`*_w`): the training scene world. +Z is up, gravity is −Z at 9.81 m/s², and the env origin is (0, 0, 0). It only matters through the palm pose. The policy observes everything relative to the palm.
- **Palm frame, called "wrist" in the code** (`wrist_pose_w`, `*_wrist_local`): the body `right_palm_link` of the OrcaHand v1 training model. It is the same frame as `robot/right_palm_link` in the perception `wrist_tag.yaml` and the deploy guide.
  - Its world pose is fixed at `ORCAHAND_V1_FIXED_WRIST_POSE_W` = `[3.5829e-08, 3.0386e-07, 0.4952998, 0.42831563, 0.55687705, -0.54706568, -0.45514043]`. The clip's `wrist_pose_w` equals this pose in every frame (difference ≤ 2e-8). After a reset, the simulated palm body sits exactly there.
  - Axes:
    - +Z points from the wrist toward the fingertips.
    - +Y is the palm-side normal, the side the fingers curl toward.
    - +X points from the thumb and index side toward the pinky (index knuckle x ≈ −0.025 m, pinky knuckle x ≈ +0.054 m).
    - The origin lies about 5 cm proximal to the middle-finger MCP.
  - The palm axes in world coordinates, i.e. the **columns** of R_world_palm (v_world = R_world_palm · v_palm; `verification.json` `palm_axes_in_world`): +X = (−0.013, −0.999, −0.038), +Y = (−0.219, −0.035, 0.975), +Z = (−0.976, 0.021, −0.219).
  - **Gravity in the palm frame: (0.0383, −0.9750, 0.2188).** The palm faces up: palm **+Y is 12.8° from vertical-up**, and the fingers (palm +Z) point **12.6° below horizontal** (`verification.json` `gravity_palm_frame_angles_deg`). This tilt comes from the Wuji fixed-wrist mount that `align.py` reproduced; the reference was repaired under this gravity direction.
  - A different measure, not to be confused with the numbers above: the anatomical directions from forward kinematics of the training model (middle finger MCP→distal at q = 0: (0, −0.011, 1.000); its flexion normal: (0, 1.000, 0.011)) are 0.6° off the palm axes and give 13.4° / 13.3° (`palm_frame_axes_from_fk`).
- **Pen frame**: the body `cube` of `aruco_pen250/xmls/pen_tracking.xml`.
  - The origin is at the shaft midpoint. +X runs along the shaft toward the `A_top` end block. Y and Z are the roll axes, which the policy does not observe.
  - In the play config the pen is pinned to the hardware size: 250 mm long, 14.9 mm in diameter, 30 g. The perception "policy frame" in `pen_pose.py` uses the same origin and +X axis.
- **What the policy receives from this reference** (policy observation, 127 values):
  - `motion` (73 values), taken from the current reference frame:
    - `q_ref` (16): command joint order.
    - The bounded pen axis points (6): the +0.10 m point xyz first, then the −0.10 m point xyz.
    - `link_pos` in the palm frame (51): 17 links × xyz, link-major. Link 0 is the palm itself and is always (0, 0, 0).
  - The other terms are `joint_pos` (16), `joint_vel` × 0.25 (16), `object_pose` (6, the measured pen as bounded axis points) and `last_action` (16).
  - **Pen observation**: two shaft points at ±0.10 m along pen +X (toward A_top) from the shaft midpoint, in the `right_palm_link` frame, each coordinate mapped to `0.15 * tanh(c / 0.15)` (c in metres), +X point first. Roll about the shaft is unobserved. Swapping the pen ends is **not** symmetric: it swaps the two points, which the policy reads as a reversed pen.
  - `joint_pos` is absolute qpos: `default_joint_pos` is 0 for all 16 joints, verified. This holds even though the MJCF `qpos0` (`ref`) is nonzero for six joints, listed in the table below.
  - **Measured pen (camera model)** in the play config: 15 Hz sample-and-hold with a random phase, plus a constant 1-tick (20 ms) lag, with no bias, noise or dropout. The observed pen pose is therefore **20–80 ms old (mean ~44 ms)** in play. The training config adds a per-episode bias of ±8 mm / ±0.05 rad, per-step jitter of ±2 mm / ±0.015 rad, and dropout bursts (enter 0.03, continue 0.78, max 40 ticks).
- **Residual action**: `target = ref_qpos[frame] + EMA_0.5(clip(0.5 * raw, ±0.6 rad))`, clamped to the profile `command_range_rad` (the lab usable range, `hard_range_rad`, minus 1° on each side), **not** to the MJCF ctrlrange (which the lab task sets to `hard_range_rad`). The measured-servo model then quantizes the target to integer ticks and clamps again. The frame used is the same one shown in that tick's observation (verified for every tick of a play episode).
  - **The reference sits on the clamp boundary for some joints**: index_pip on its lower bound in ~30% of frames, ring_mcp on its upper bound in ~57%, ring_abd on its upper bound in ~24% (within 1e-6 rad; exactly equal in float32 for 29.6%, 52.6% and 22.7%). It never goes below or above the bound: clipping the float32 reference to the float32 bounds, as the servo model does, changes no value (`verification.json` `outputs.reference_vs_action_clamp`). On those frames only a residual pointing into the range moves the target.

Joint order (the order of `reference_qpos`, of all `q_*` / `ticks_*` columns, and of the policy's joint terms): `right_finger1_joint1..4` (thumb mcp, abd, pip, dip), then for fingers 2..5 `joint2` (abd), `joint1` (mcp), `joint3` (pip). **Lab joint names** in this folder (`thumb_mcp`, ...; CSV columns `q_thumb_mcp_rad`, `ticks_thumb_mcp`; NPZ `joint_names`) are the `joint` names of the lab `joint_mapping.json` / `profile.json` without the `right_` prefix: `thumb_mcp` = `right_thumb_mcp`, and so on.

| # | Command joint (training model) | Lab joint | Servo ID | rad/tick | offset_rad | Command range (deg) | Reference range in v3n8 (deg) | Reference range (ticks) | MJCF qpos0 (deg) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | `right_finger1_joint1` | thumb_mcp | 13 | -0.0018209 | +3.647149 | -30.93 .. 48.97 | -2.5 .. 8.3 | 1923 .. 2027 | 0.00 |
| 1 | `right_finger1_joint2` | thumb_abd | 14 | -0.0021892 | +5.625364 | -60.39 .. -1.06 | -23.2 .. -3.0 | 2593 .. 2755 | -42.00 |
| 2 | `right_finger1_joint3` | thumb_pip | 16 | -0.0019626 | +1.225146 | -44.51 .. 68.86 | 15.2 .. 32.6 | 334 .. 489 | -33.52 |
| 3 | `right_finger1_joint4` | thumb_dip | 15 | -0.0019540 | +7.066590 | -47.87 .. 78.21 | -47.2 .. -28.1 | 3867 .. 4038 | -28.92 |
| 4 | `right_finger2_joint2` | index_abd | 3 | +0.0021400 | -6.829863 | -53.50 .. 13.04 | -15.3 .. 4.7 | 3067 .. 3230 | -22.92 |
| 5 | `right_finger2_joint1` | index_mcp | 2 | -0.0019225 | +2.046251 | -9.20 .. 93.88 | 44.9 .. 93.9 | 212 .. 657 | 0.00 |
| 6 | `right_finger2_joint3` | index_pip | 1 | -0.0020873 | +5.771589 | -18.95 .. 104.74 | -19.0 .. -8.1 | 2833 .. 2924 | 0.00 |
| 7 | `right_finger3_joint2` | middle_abd | 4 | +0.0021760 | -1.014208 | -27.56 .. 35.89 | -19.6 .. 19.0 | 309 .. 618 | 0.00 |
| 8 | `right_finger3_joint1` | middle_mcp | 9 | -0.0019393 | +3.471958 | -18.97 .. 89.48 | 43.4 .. 84.8 | 1027 .. 1400 | 0.00 |
| 9 | `right_finger3_joint3` | middle_pip | 8 | -0.0020087 | +4.359815 | -18.98 .. 99.99 | 39.3 .. 100.0 | 1302 .. 1829 | 0.00 |
| 10 | `right_finger4_joint2` | ring_abd | 12 | -0.0017313 | -0.134356 | -16.92 .. 30.58 | 21.1 .. 30.6 | -386 .. -290 | 9.74 |
| 11 | `right_finger4_joint1` | ring_mcp | 10 | -0.0019775 | +7.917118 | -18.98 .. 86.09 | 80.9 .. 86.1 | 3244 .. 3289 | 0.00 |
| 12 | `right_finger4_joint3` | ring_pip | 11 | -0.0019491 | +4.787182 | -17.31 .. 102.20 | -7.7 .. 72.1 | 1810 .. 2525 | 0.00 |
| 13 | `right_finger5_joint2` | pinky_abd | 5 | +0.0022428 | -3.193973 | -5.95 .. 60.67 | 11.7 .. 25.9 | 1515 .. 1626 | 29.98 |
| 14 | `right_finger5_joint1` | pinky_mcp | 7 | -0.0019145 | +6.918843 | -18.98 .. 96.94 | 28.0 .. 64.7 | 3024 .. 3358 | 0.00 |
| 15 | `right_finger5_joint3` | pinky_pip | 6 | -0.0019780 | +2.281942 | -18.98 .. 106.97 | -19.0 .. 17.2 | 1001 .. 1321 | 0.00 |

- Servo IDs in command order: 13, 14, 16, 15, 3, 2, 1, 4, 9, 8, 12, 10, 11, 5, 7, 6.
- Ticks map to qpos by `qpos_rad = rad_per_tick * ticks + offset_rad`. The values come from `profile.json`, frozen from the lab `joint_mapping/joint_mapping.json` of 2026-11-30.
- `ring_abd` ticks are negative in the reference. Keep native ticks in the mapping's coordinate and do not wrap them modulo 4096.
- Joints that come within 1° of a command-range bound in some frames: thumb_dip, index_mcp, index_pip, middle_pip, ring_abd, ring_mcp and pinky_pip. Of these, index_pip, ring_abd, ring_mcp and pinky_pip (< 1% of frames) sit on the bound itself.

## 3. Time mapping

| Clock | Definition | Value at v3n8 frame k |
|---|---|---|
| v3n8 frame | Row of `clip_002.npz` | k = 0..630 |
| v3n frame | Parent clip row | k + 64 |
| Reference time | Time since the clip started advancing | 0.02 · k s |
| Source frame | Fractional frame index in the 658-frame Wuji source clip at 50 Hz (`clip_002` of the official dataset, which is also the frame index of every `demo_repair` and V1/V2 array) | S[k] = `source_frame_for_training[k]` (`v3n8_clip_002_preparation.npz`). Monotonic; S[0] = 132.890, S[630] = 657; S[k+1] − S[k] = 0.30..1.00 |
| Source time | Time in the Wuji source recording | S[k] / 50 s |
| Source time after trim | The project's "source time" (as used by the evaluation scripts and summary, `eval_20261203/*.py` and `SUMMARY.md`: internal, not shipped; provenance only): seconds after the V3 trim at source frame 92 = 1.84 s | S[k] / 50 − 1.84 s (0.818 s at k = 0, 11.300 s at k = 630) |
| Play control tick | Control tick after reset, play config. Each tick is 0.02 s = 4 × 0.005 s physics steps. | Frame k is observed **and** acted on at tick 49 + k. Frame 0 is observed on ticks 0..49. |
| Deploy runtime | `penspin_deploy` `Clip.frame_at`, anchored to the wall clock | Frame = round(elapsed_s · 50) after entering `POLICY`, so the first `POLICY` tick shows frame 0 (= play tick 49). `HOLD` shows frame 0 for as long as the operator waits. |

**Play reset, tick by tick.** Frame 0 is observed on ticks 0..49 (1.0 s). Ticks 0..48 have `time_steps` < 0: this is the hold (`HOLD` in the deploy). Tick 49 is frame 0 with `time_steps` = 0, which corresponds to the deploy's first `POLICY` tick. Frame k follows at tick 49 + k. The episode ends (`reference_end`, timeout) after tick 679: 680 ticks, 13.6 s in total. The hold is 49 ticks with `time_steps` < 0, not 50, because `prepare_reset` sets `time_steps = −50` and the reset path then calls the command's `_update_command(env_ids)` once more. In training, 40% of resets (the ftA override; the code default is 15%) hold frame 0 for 0.5–3.0 s. The other resets start at an adaptively sampled frame.

Anchor rows, all values from `demonstration_v3n8.csv` (also listed in `verification.json` `outputs.anchor_rows`). The project quotes nominal "source times after trim" such as 1.6 s or 5.75 s. Those instants fall between frames, so each anchor is the **first frame at or after** the nominal time, printed with its exact value:

| v3n8 frame | Reference t (s) | Play tick | Source frame | Source t (s) | After trim (s) | Note |
|---|---|---|---|---|---|---|
| 0 | 0.00 | 49 (also 0..48, hold) | 132.890 | 2.658 | 0.818 | Start grasp: place the pen here |
| 10 | 0.20 | 59 | 142.890 | 2.858 | 1.018 | First frame ≥ 1.0 s after trim |
| 40 | 0.80 | 89 | 172.890 | 3.458 | 1.618 | First frame ≥ 1.6 s. The shaft turns 45.7° between this row and frame 106. |
| 106 | 2.12 | 155 | 212.069 | 4.241 | 2.401 | First frame ≥ 2.4 s |
| 324 | 6.48 | 373 | 379.938 | 7.599 | 5.759 | First frame ≥ 5.75 s. Stress-test failures cluster at 5.75–7.0 s after trim (frames 324–406): fast shaft rotation, median 65°/s, peak 170°/s between frames 343 and 344 (5.988 s after trim). |
| 407 | 8.14 | 456 | 442.246 | 8.845 | 7.005 | First frame ≥ 7.0 s |
| 530 | 10.60 | 579 | 557.017 | 11.140 | 9.300 | Last moving frame |
| 531 | 10.62 | 580 | 558.017 | 11.160 | 9.320 | Static tail begins |
| 630 | 12.60 | 679 | 657.000 | 13.140 | 11.300 | Last frame; the episode ends after this tick |

## 4. Files

| Path | What it is |
|---|---|
| `demonstration_v3n8.csv` | One row per v3n8 frame (631 rows, 85 columns; Section 6). |
| `demonstration_v3n8.npz` | The same data plus link positions, joint velocities, the exact 73-wide `motion` command, names and the mapping constants (Section 6). |
| `verification.json` | Results of the checks against the running env: max differences, observation layout, joint and link names, qpos0, gravity and its angles, palm axes, play timing, clamp-boundary shares, quaternion-sign counts and the anchor rows. |
| `tools/export_demonstration.py` | Regenerates the three files above from `reference/` and re-runs the checks (Section 9). |
| `SHA256SUMS` | sha256 of every file here except `README.md` and `SHA256SUMS`. Leaving out `README.md` is by design (see the notes below the next table). |
| `reference/` | Byte-identical copies (checked with `cmp`) of the source files, at their paths relative to the training workspace root. These are the same relative paths as in the team repo: `tasks/pen_spin/...`, `tasks/reorient/wuji-mjlab/...`. |

Inside `reference/` (prefix `W = tasks/reorient/wuji-mjlab/src/wuji_mjlab/tasks/pen_spin/data`):

| File | Role | sha256 (first 16) |
|---|---|---|
| `W/recipe/lab20261130_v3n8_clip2.json` | Recipe of the policy's task: `["orcahand_v1_lab20261130_v3n8/clip_002"]` | 78b41718d288250a |
| `W/sim2real_20261130_v3n8/references.json` | Frames, `duration_s` 12.62 (= 631 × 0.02), `late_start` {source_variant v3n, start_frame 64, start_source_s 0.8}, `trim_start_s` 2.6578 (the source time of v3n8 frame 0) | 62b930d2419f94b6 |
| `W/sim2real_20261130_v3n8/clips/orcahand_v1_lab20261130_v3n8/index.json` | Clip index, `frame_dt` 0.02 | 2ace1bc9b3f13c32 |
| `W/sim2real_20261130_v3n8/clips/orcahand_v1_lab20261130_v3n8/clip_002.npz` | **The v3n8 reference the policy tracks** | b23673335dd2d370 |
| `tasks/pen_spin/training/sim2real_20261130_v3/reports/v3n8_clip_002_preparation.npz` | `source_frame_for_training` (631,) float64, `trim_start_frame` = 92, `command_range_rad` (16, 2) | 136bb7c9ad50e7ce |
| `W/recipe/lab20261130_v3n_clip2.json`, `W/sim2real_20261130_v3n/...` (`references.json`, `index.json`, `clip_002.npz`, `clip_004.npz`) | Parent v3n group (full clip2 from the trim, 695 frames). `clip_004` is included only so the group still loads (the index lists it). | `clip_002` 8e458a1628e6725d |
| `tasks/pen_spin/training/sim2real_20261130_v3/reports/v3n_clip_002_preparation.npz`, `v3n_clip_002.json` | v3n source-frame map (695,) and generation report: time scale, servo-budget ratios, penetrations | e82bda75f943ea8a / 20f7f653c49481a4 |
| `tasks/pen_spin/training/sim2real_20261130_v3/prepare_v3.py`, `make_late_start.py` | Scripts that produced v3n and v3n8 (`prepare_v3.py` sha256 matches `preparation_script_sha256` in the v3n report) | fe3c2a1c55dc06e0 / 8dedca842b484713 |
| `W/sim2real_20261130/profile.json` | Frozen 2026-11-30 hardware profile: ticks↔qpos map, ranges, servo delay, speed, acceleration, deadband, backlash, camera 15 Hz | 168dbbfca1098d41 |
| `W/sim2real_20261130_v2/clips/orcahand_v1_lab20261130_v2/clip_002.npz`, `tasks/pen_spin/training/sim2real_20261130_v2/clip_002_v2_report.json` | V2 clip2 (the input to V3) and its report | 13fbe7c31911f66c |
| `W/rawdata/clips/orcahand_v1_continuous_single_axis/clip_002.npz` | Repaired OrcaHand clip exported for wuji-mjlab, identical to the `demo_repair` trajectory. This is the clip the previous policy (`clip002_004_dr_scratch`) and the deploy guide's `--clip clip_002` used. | 437ceaaef69453c3 |
| `tasks/pen_spin/data/demo_repair/results/trajectory/02_continuous_single_axis__clip_002/reference.npz` | Contact-repaired OrcaHand trajectory (658 frames, `motion_end_frame` 558) | 477aef6d07372756 |
| `tasks/pen_spin/data/demo_repair/results/aligned/02_continuous_single_axis__clip_002/mapped.npz`, `alignment.json` | Wuji pen trajectory mapped into the OrcaHand palm frame (`object_pose_palm`, `object_pose_w`) and the mapping parameters | af7a1e1c03113321 |
| `tasks/pen_spin/data/demo_repair/results/converted/02_continuous_single_axis/clip_002/reference.npz` | First-pass MediaPipe→OrcaHand joint retarget (`training_eligible: false`) | e2fe3685e1ce20bc |
| `tasks/pen_spin/data/demo_repair/results/wuji/02_continuous_single_axis__clip_002.npz` | Wuji reference in the Wuji palm frame: `pen_pose_palm`, link positions, contacts, `gravity_palm` | 783bfe40db835c62 |
| `tasks/pen_spin/data/official/rawdata/clips/02_continuous_single_axis/clip_002.npz`, `index.json`, `../LICENSE`, `../NOTICE` | **Wuji source clip** (Wuji official pen-spin dataset, Apache-2.0): MediaPipe hand landmarks + pen pose. The index lists clips 001–004; only 002 is copied here. | a4f27add2002036e |

Notes on the checksums and on the copied files:

- **`SHA256SUMS` does not list `README.md`, by design.** The documentation can then be corrected without touching the data checksums. The package's top-level `SHA256SUMS` and `MANIFEST.json` do cover this README.
- **`make_late_start.py`, line 3** cites `../../../../../eval_20261203/SUMMARY.md`. That is an internal diagnosis summary (internal, not shipped; provenance only). Its conclusion is restated in Section 7, stage 8. The comment is left as it is because the script is a byte-identical copy of the training-workspace file (the same sha256 as `../overlay/tasks/pen_spin/training/sim2real_20261130_v3/make_late_start.py`).
- **Two upstream files contain an absolute path from a teammate's machine**: `tasks/pen_spin/training/sim2real_20261130_v2/clip_002_v2_report.json` (the `source_geometry` field) and the `metadata` string of `tasks/pen_spin/data/demo_repair/results/converted/02_continuous_single_axis/clip_002/reference.npz` (the `source` field). Both are kept byte-identical to the team-branch copies on purpose, so their sha256 can be checked against the team's files: the converted NPZ against `tasks/pen_spin/data/demo_repair/results/converted/...` on the team branches, the v2 report against the copy inside `tasks/pen_spin/training/handoff_20261201/training_workspace.tar.gz` on `share-penspin-handoff-20261201`. Those paths are provenance only: nothing in this folder reads them, and they do not need to exist on your machine.

## 5. Arrays in `clip_002.npz` (what the training reader loads)

Stored with `np.savez` (uncompressed), every array float32. Read by `mdp/commands.py` `SingleHandTrackingReader._read_trajectory` (`_ARRAY_KEYS`):

| Key | Shape | Units / frame | Meaning |
|---|---|---|---|
| `reference_qpos` | (631, 16) | rad, MuJoCo qpos | Finger joint targets, in the joint order of Section 2 |
| `wrist_pose_w` | (631, 7) | m + wxyz, world | Palm (`right_palm_link`) pose. Constant and equal to the fixed wrist pose. |
| `object_pose_w` | (631, 7) | m + wxyz, world | Pen body `cube` pose (origin at the shaft midpoint, +X toward A_top). Raw quaternion sign (290 rows with w < 0). |
| `link_pos_w` | (631, 17, 3) | m, world | Body-frame origins (MuJoCo `xpos`) of `right_palm_link`, `right_finger1_link1..4`, `right_finger2_link1..3`, ..., `right_finger5_link1..3` |

How the reader and the command term transform the arrays (each step reproduced in `export_demonstration.py`; the max differences are in `verification.json`):

- **Load**: float32 cast, quaternion normalization.
- **Pen in the palm frame**: `object_pose = wrist⁻¹ ∘ object_pose_w`. Matches to ≤ 3e-8 m / 2e-7 (quaternions compared up to sign).
- **Links in the palm frame**: `link_pos = R_wristᵀ (link_pos_w − p_wrist)`. Matches to ≤ 3e-8 m.
- **Joint velocities**: `joint_vel = (q[k+1] − q[k]) / 0.02`, with the last frame repeating the one before.
- **Rebase**: the command term re-expresses everything on `fixed_wrist_pose_w`, which is identical here.
- **Pen world velocities**: the pose finite difference. Used only to inject the reference state at reset.
- **Forward-kinematics check**: setting the training model to `reference_qpos[0]` reproduces `link_pos` to 0.0002 mm. After a reset, the simulated joints and the pen in the palm frame equal frame 0 to ≤ 2e-7.
- **Observation**: `command` = `[q_ref, 0.15·tanh(axis_points/0.15), link_pos]`. It equals `obs['policy'][:, :73]` exactly at every tick of a play episode.

## 6. Flat export: `demonstration_v3n8.csv` / `.npz`

One CSV row per v3n8 frame. Float columns carry 9 significant digits. Quaternions are wxyz throughout, with the raw sign (Section 2).

| Columns | Meaning |
|---|---|
| `v3n8_frame`, `v3n_frame`, `reference_time_s`, `play_control_step` | Section 3 (`play_control_step` is the play control tick) |
| `source_frame`, `source_time_s`, `source_time_after_trim_s` | Section 3 (Wuji source clip at 50 Hz; the trim is at 1.84 s) |
| `source_in_motion` | 1 while source frame ≤ 558; 0 in the static tail (v3n8 frames 531..630) |
| `q_<joint>_rad` ×16 | Reference joint targets (MuJoCo qpos), Section 2 order. Lab names (`right_` prefix dropped): `thumb_mcp, thumb_abd, thumb_pip, thumb_dip, index_abd, index_mcp, index_pip, middle_abd, middle_mcp, middle_pip, ring_abd, ring_mcp, ring_pip, pinky_abd, pinky_mcp, pinky_pip` |
| `ticks_<joint>` ×16 | The same targets as unrounded servo ticks: `(q − offset_rad) / rad_per_tick` (2026-11-30 map). The sim servo rounds to integer ticks. Compare these directly with raw servo position reads. |
| `palm_w_{x,y,z}_m, palm_w_{qw,qx,qy,qz}` | Palm pose in the world (constant) |
| `pen_w_*` | Pen pose in the world |
| `pen_palm_*` | **Pen pose in the palm frame**: what the perception observer must publish (`pen.pose` in `bridge.py`) when the real pen is where the reference says. Compare rotations, not components (sign). |
| `pen_palm_shaft_{x,y,z}` | Unit pen +X axis (toward A_top) in the palm frame, the "A_top direction" printed in deploy guide step 5 |
| `pen_palm_atop_pt_*_m`, `pen_palm_abot_pt_*_m` | Points +0.10 m and −0.10 m along the shaft, in the palm frame (m) |
| `obs_pen_atop_pt_*`, `obs_pen_abot_pt_*` | The same points after `0.15·tanh(p/0.15)`: the 6 values the policy sees for the pen (command and measured-pen terms), A_top point first |
| `orig_pen_palm_*` | Wuji source pen pose mapped into the OrcaHand palm frame by `align.py` (before repair, refits, smoothing and retiming), sampled at `source_frame` (linear position, slerp rotation) |
| `ref_minus_orig_pen_pos_mm`, `ref_minus_orig_pen_shaft_deg` | Distance between the tracked reference and that Wuji source pose |

The NPZ has the same per-frame series under array names:

- **Frame and time indices**: `v3n8_frame`, `v3n_frame`, `reference_time_s`, `play_control_step`, `source_frame`, `source_time_s`, `source_time_after_trim_s`, `source_in_motion`.
- **Joints**: `q_ref_rad` (631, 16), `qd_ref_rad_s` (631, 16), `ticks_ref` (631, 16).
- **Poses** (631, 7): `palm_pose_w`, `pen_pose_w`, `pen_pose_palm`, `orig_pen_pose_palm`.
- **Pen axis**: `pen_shaft_palm` (631, 3), `pen_axis_points_palm` (631, 2, 3), `obs_pen_axis_points_bounded` (631, 2, 3).
- **Links**: `link_pos_w` and `link_pos_palm` (631, 17, 3).
- **Policy command**: `motion_command_73` (631, 73). This is the same layout as `command` in the deploy bundle's `clips/<clip>.npz`; `q_ref_rad` and `pen_pose_palm` correspond to its `reference_qpos` and `object_pose_local`.
- **Comparison with the Wuji source**: `ref_minus_orig_pen_pos_mm`, `ref_minus_orig_pen_shaft_deg`.
- **Names and constants**: `joint_names` (lab names without `right_`), `training_joint_names`, `servo_ids`, `rad_per_tick`, `offset_rad`, `command_range_rad`, `hard_range_rad`, `link_names`.
- **`metadata`**: a JSON string restating the conventions: provenance of the reference, quaternion order and sign, gravity in the palm frame, play timing and clip length.

The NPZ is written with fixed zip timestamps, so re-running the export on the same inputs reproduces it byte for byte.

## 7. Provenance chain

Each stage keeps the 50 Hz frame index of the Wuji source clip until V3 retiming. After that, `source_frame_for_training` maps back to it.

0. **Wuji official pen-spin dataset**: `02_continuous_single_axis/clip_002` (sha256 a4f27add…).
   - 658 frames at 50 Hz, 13.14 s. The pen is still after frame 558 (11.16 s).
   - Arrays: `mediapipe_landmarks_w` (658, 21, 3), the human hand landmarks; `object_pose_w` (658, 7), the pen; `wrist_pose_w` (658, 7), the Wuji `right_palm_link` pose, which moves with the human wrist (558 distinct poses); `reference_qpos` (658, 20), the Wuji Hand 2 retarget; `link_pos_w` (658, 21, 3).
   - Everything is in the capture world frame and in metres. According to `pen_spin_env_cfg.py`, the Wuji capture used a 220 mm pen; the lab pen is 250 mm.
1. **`demo_repair/scripts/convert.py`**: MediaPipe landmarks are retargeted to the 16 OrcaHand joints with the `orca_teleop` retargeter (`assets/retarget_04.yaml`), and the pen goes through the same spatial normalization. Output: `results/converted/...`, a probe that is not eligible for training.
2. **`export_wuji_reference.py`**: expresses the Wuji pen and contacts in the Wuji palm frame (`results/wuji/...`). Gravity in the Wuji palm frame is (0, −0.985, −0.174).
3. **`align.py`**: builds a constant rotation from the Wuji palm frame to the OrcaHand palm frame from anatomical frames (rotation angle 178.8°).
   - Pen offsets from the knuckle centre are scaled per axis: finger direction 0.8827, lateral 1.461, normal 0.8827.
   - The OrcaHand is mounted so that gravity has the same direction in its palm frame as on Wuji's fixed wrist: (0.0383, −0.9750, 0.2188). The resulting palm pose, (0, 0, 0.4953, 0.42831563, 0.55687705, −0.54706568, −0.45514043), is the training `fixed_wrist_pose_w`.
   - Output: `results/aligned/.../mapped.npz`.
4. **`repair_first_frame.py` and `repair_trajectory.py`**: contact-aware joint and pen repair (`results/trajectory/.../reference.npz`, `motion_end_frame` 558; the static tail repeats the last solved frame). `export_training_clip.py` then writes `wuji-mjlab/.../rawdata/clips/orcahand_v1_continuous_single_axis/clip_002.npz` (identical arrays). The repair moves the pen a median of 11.3 mm (max 23.5 mm) from the `align.py` pose.
5. **V1 `training/sim2real_20261130/prepare_references.py`**: refits to the joint ranges measured on the lab hand on 2026-11-30 (usable ticks ∩ model limits, 1° margin) and adds contact goals. V1's 4.57× retiming is not used downstream; V2 starts from V1's geometry at the original timing.
6. **V2 `training/sim2real_20261130_v2/prepare_v2.py`**: adds a second supporting finger on single-finger frames and applies Gaussian joint smoothing (σ = 3 frames) at the original timing. Output: 658 frames, sha256 13fbe7c3….
7. **V3 `prepare_v3.py`, variant `v3n`**:
   - Pen-path smoothing (σ = 2 frames), penetration refit (finger–finger ≤ 0.8 mm, pen–hand ≤ 2 mm) and lost-contact repair.
   - Trim of the unholdable clip2 start: the first statically holdable start is source frame 92 = 1.84 s.
   - Local retiming that is never faster than the source, calibrated so the stored 50 Hz samples use at most the nominal servo budget (1900 ticks/s, 5000 ticks/s²). Peak reference acceleration is 0.95 × nominal; velocity is 0.38 × nominal.
   - The palm pose is constant (frame 0 of stage 4), and the links are recomputed by forward kinematics.
   - Output: 695 frames (13.90 s of frames, 13.88 s span), 1.228× slower. `source_frame_for_training` = piecewise-linear interpolation of the retiming knot times (`np.interp`) + 92. The joints use PCHIP along the new timeline, the pen position PCHIP and the pen rotation slerp.
8. **`make_late_start.py --src v3n --dst v3n8 --start-s 0.8`**:
   - k = `searchsorted(S_v3n, S_v3n[0] + 40)` = 64, i.e. source 0.818 s after the trim.
   - Every array is sliced `[64:]` with no refitting, so v3n8 is bit-identical to v3n[64:] (verified).
   - The preparation map is sliced the same way.
   - This was the 2026-12-03 diagnosis: every policy stalls when clip2 starts at its first frame, but v3n completes the clip from source 0.8 s.
9. **Policy**: v3n was trained from scratch for 7500 iterations on `OrcaHandV1_PenSpin_Lab20261130v3n_Clip2_DR`. Run `2026-12-03_10-32-53_ftA` resumed from that `model_7500.pt` (internal, not shipped; provenance only) and fine-tuned on `OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR` with `first_frame_hold_prob` = 0.4 (hold 0.5–3.0 s). The released checkpoint is ftA `model_10000`, after 2500 fine-tuning iterations. The `../policy/params/env.yaml` in this package names this recipe and these joint and link orders.
   - Why this checkpoint (large-sample GPU evaluation from source 0.8 s, details in `../eval`): stress test (full DR + disturbances, 2048 episodes) success 47.0% [44.9, 49.2], tied best with ftA 9000 and ft0 8500 (v3n 7500 before fine-tuning: 38.7%); DR only, no disturbances (1024 episodes) 89.6% ± 1.9, start-hold failures 0.1% (v3n 7500: 78.1%).

How far the tracked reference is from the Wuji source pen (palm frame, at the same source instant): position median 16.9 mm, p95 24.5 mm, max 26.6 mm; shaft direction median 1.1°, p95 8.4°, max 10.8°. A real pen following the Wuji source pen path would therefore read about 2 cm away from what this policy expects, even with perfect perception.

## 8. Checking the lab's perception against this reference

1. **Frames**: the observer must publish the pen in `right_palm_link` as `[x, y, z, qw, qx, qy, qz]`, with the origin at the shaft midpoint and +X toward A_top. That is what `palm.py` `pen_in_palm` and `bridge.py` already do, and it matches the training side. Compare against `pen_palm_*` and `pen_palm_shaft_*`, not against `pen_w_*`, and compare rotations or shaft axes, not quaternion components. Only the two shaft points (`obs_pen_*`, A_top point first) reach the policy: roll about the shaft is never observed, but an observer that swaps A_top and A_bot shows the policy a reversed pen.
2. **Static check**: pose the hand at v3n8 frame 0, either `q_*_rad` or `ticks_*` of row 0. The deploy `EASE` state moves the hand to frame 0 of its bundle's clip, so it gives this pose **only with a bundle exported from the v3n8 task** (`OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR`; see the "Clip" item below). Do not use the `EASE` pose of the existing `clip002_004_dr_scratch` bundle: its `clip_002` frame 0 differs from v3n8 frame 0 by up to 38.4° per joint (middle_pip −38.4°, thumb_abd −35.5°, index_abd −21.4°, thumb_dip −18.2°), and its pen sits 19.2 mm away. Place the pen in that grasp and compare the observer pose with row 0:
   - pen position (−10.5, 71.1, 66.7) mm;
   - A_top direction (0.912, −0.065, 0.405).
   - The deploy runtime refuses to start beyond 50 mm or 60°, and reports "the pen is reversed" beyond 120°.
3. **Dynamic check**: replay the reference open loop. Log the observer at its native rate with capture timestamps, then align the log to the reference with `reference_time_s`, or with `play_control_step` (deploy `POLICY` tick j shows frame j = play tick 49 + j). `../rollouts/README.md` covers comparing a `penspin_deploy --log` with the simulated rollouts. The policy was trained to expect:
   - 50 Hz control (0.02 s ticks);
   - a pen pose sampled at 15 Hz with a random phase and held, plus a 1-tick (20 ms) lag, so the observed pose is 20–80 ms old (mean ~44 ms) in play;
   - per-step jitter of ≤ 2 mm / 0.015 rad and per-run bias of ≤ 8 mm / 0.05 rad;
   - short dropouts.

   `penspin_deploy` logs `pen_age` in control ticks, and it is a **lower bound** of the true age: the capture timestamp is taken after `cv2.read()` returns, so exposure, USB and driver time are excluded. Measure the end-to-end age (exposure to control tick) once and compare it with the 20–80 ms band; `../docs/POLICY_IO.md` gives the latency budget. At the reference's peak shaft rate of 170°/s, one control tick is 3.4° and one 15 Hz frame is 11°.
4. **Joints**: compare raw servo reads with `ticks_*`, or the mapped qpos with `q_*_rad`. The policy's joint observation is absolute MuJoCo qpos (`default_joint_pos` = 0), obtained through the 2026-11-30 linear map `qpos_rad = rad_per_tick * ticks + offset_rad`.

**Where the deployment guides on `origin/share-penspin-handoff-20261201` do not match this policy:**

- **Clip**: `deploy/README.md` runs `--clip clip_002` from the old bundle `policies/clip002_004_dr_scratch/deploy`. That clip is the original-timing repaired clip from stage 4: 658 frames, starting at source frame 0 with a different start grasp. This policy needs the v3n8 clip: 631 frames, starting at source 2.658 s (0.818 s after the trim), about 1.2× slower. A bundle has to be exported from this task. The deploy `Clip` format is `command` (T, 73), `reference_qpos`, `object_pose_local` and `fps` = 50, which this NPZ provides as `motion_command_73`, `q_ref_rad` and `pen_pose_palm`.
- **Joint readings**: the guide's chain is orca_core `calibrate.py` → `calibration.yaml` → degrees → `JointMap` (`qpos = qpos0 + radians(sign · deg)`, with qpos0 = MJCF `ref`). The policy instead assumes the 2026-11-30 ticks→qpos map in `profile.json`. Before trusting joint observations, check on the hand that both chains give the same qpos; the `ticks_*` columns allow a direct check. qpos0 is nonzero for six joints: thumb_abd −42.0°, thumb_pip −33.5°, thumb_dip −28.9°, index_abd −22.9°, ring_abd +9.7°, pinky_abd +30.0°.
- **Mount orientation**: the guide says "palm facing up" and `--wrist-deg 0`. The reference was repaired and the policy trained with gravity at (0.0383, −0.9750, 0.2188) in the palm frame: palm +Y 12.8° from vertical-up, fingers (palm +Z) 12.6° below horizontal. A level palm-up mount is about 13° away from the training condition. The pen pose in the palm frame does not reveal the mismatch, so check the mount itself.
- **Hold**: the deploy `HOLD` state has no fixed length. Training held frame 0 for 0.5–3.0 s in 40% of resets (ftA). The play/eval config observes frame 0 for 1.0 s (ticks 0..49, of which ticks 0..48 are the hold with `time_steps` < 0). Holds much longer than 3 s are outside the training distribution. In the stress test (full DR + disturbances, 2048 episodes), about 35% of episodes fail during this 1 s start hold, mostly driven by the pushes; without disturbances the start-hold failure rate is 0.1%.
- **"Original speed"**: guide step 3 says `--replay` plays "at the demonstration's original speed". For v3n8 that means the retimed speed (1.2× slower than the Wuji source clip), because the reference rows are already retimed.

## 9. Reproduce

`<workspace>` is the team training workspace with this release's `overlay/` applied (`orcahand_training_workspace` from "Rebuilding the task from the team repo" in `../README.md`). `<release>` is this release folder. Quote paths that contain spaces.

```bash
cd "<workspace>/tasks/reorient/wuji-mjlab"
MPLCONFIGDIR=/tmp/mpl WARP_CACHE_PATH=/tmp/warp \
  python -B "<release>/demonstration/tools/export_demonstration.py"
cd "<release>/demonstration"
shasum -a 256 -c SHA256SUMS
```

The script finds `reference/` relative to its own location, so the release folder can sit anywhere. (The usage line in its docstring shows the relative path of the original layout, where the release folder sat next to the workspace.)

The script's derivation reads only `reference/`. It points the task's recipe and clips root at the copies in this folder, builds the play environment on the CPU, asserts every equality listed in `verification.json`, checks that the reference never leaves the action clamp, steps one zero-action play episode (680 ticks) to verify the timing, and rewrites the CSV, NPZ and `verification.json`. It prints `ok` at the end.

- It needs the training workspace's Python environment (torch, mjlab, mujoco, wuji-mjlab installed editable), run from the `wuji-mjlab` directory so that `src` is importable, and the task `OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR` must be registered there (the team workspace registers it only after `../overlay/apply_overlay.sh`). The environment also loads the package's own `profile.json` and MJCF; the copies in `reference/` are byte-identical to the workspace files.
- On macOS arm64 (CPU) a re-run reproduces `SHA256SUMS` exactly. On another platform, the env-derived values (`motion_command_73` in the NPZ and the max differences in `verification.json`) can differ in the last bits; compare those numerically. The CSV is pure numpy and should match exactly.
- If you change anything, recompute `SHA256SUMS` (every file except `README.md` and `SHA256SUMS`).

## 10. Caveats

- The v3n8 reference is a human pen spin (Wuji source clip) mapped onto the OrcaHand geometrically. Only stages 4–8 checked geometry, contacts and servo limits. The V3 audit found unsupported moments in all versions: about 16–26% of samples lack support even under gravity alone.
- The palm frame's relation to the real hand depends on the wrist tag's measured pose, `perception/config/wrist_tag.yaml`. On the branch it is still a placeholder with `measured: false`.
- The 15 Hz / 20 ms camera model comes from the 2026-11-30 profile (`camera.capture_hz` 15, "slow stereo camera: 1280x720 at 15 fps") plus the earlier 1-tick lag assumption; the profile itself notes that end-to-end latency has not been measured. It is not a measured latency distribution of the current pipeline.
- History: this folder was first prepared for an internal ftA 9500 build (never published). For ftA 10000 the reference data are unchanged: the CSV and `reference/` are byte-identical to that earlier preparation, and the NPZ has identical arrays with extended `metadata` and deterministic zip timestamps. The README and `verification.json` were corrected and extended (canonical gravity angles, quaternion sign, clamp boundary, exact anchor rows).
