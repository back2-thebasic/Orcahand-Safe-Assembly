# Policy I/O Specification: ftA 10000 (OrcaHand v1 pen spin)

This document specifies exactly what the released policy reads and writes. Use it to check whether the lab's current perception (pen pose from the cameras, hand joint readings) matches what the policy saw in training: frames, units, quaternion order, update rate, latency, noise, joint order and timing.

| | |
|---|---|
| Checkpoint | `../policy/model_10000.pt` (iteration 10000, sha256 `3c7d7c4bbecdd21e93290f3510800684c30964e917c884420fe4d1709ac216dd`). It is byte-identical to the training-run file `carc_checkpoints/runpod/2026-12-03_10-32-53_ftA/model_10000.pt` (internal, not shipped; provenance only). |
| Task | `OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR`: tracks the v3n8 reference (Wuji clip_002 retargeted), starting at source 0.818 s after the trim |
| Reference | The Wuji official pen-spin dataset clip `02_continuous_single_axis/clip_002` (MediaPipe hand landmarks + pen pose, 658 frames at 50 Hz), retargeted to OrcaHand v1 and refitted to the joint ranges measured on the lab hand on 2026-11-30. V3 "v3n" variant: trimmed at source frame 92 (1.84 s) and retimed ×1.228 to the measured servo speed and acceleration budget (695 frames). Then sliced at v3n frame 64 = "v3n8" (631 frames). It is **not** a lab recording: "20261130" in the names is the date of the lab hardware measurements. |
| History | v3n was trained from scratch for 7500 iterations. It was then fine-tuned for 2500 iterations (7500 → 10000) on v3n8 with `first_frame_hold_prob=0.4`, which applies only to training resets. The run's configuration is in `../policy/params/agent.yaml` and `../policy/params/env.yaml`. An internal ftA 9500 build (never published) came from the same run with the same params. |
| Why ftA 10000 | Quoted from the release's large-sample GPU evaluation from source 0.8 s (summaries in `../eval/`; not re-measured here). **Stress test** (full DR + disturbances, 2048 episodes): success 47.0 % [44.9, 49.2], tied best with ftA 9000 and ft0 8500; v3n 7500 (before fine-tuning) 38.7 %. **DR only, no disturbances** (1024 episodes): 89.6 % ± 1.9, the best group, with 0.1 % start-hold failures; v3n 7500 78.1 %. **Nominal play:** completes the clip. |
| Software used for the checks | mjlab 1.6.0, rsl-rl-lib 5.4.2, torch 2.7.1, mujoco / mujoco-warp 3.11.0, CPU |

The numbers below were read from, or measured on, the running environment by `tools/dump_io.py`. They were not copied from config files alone. Section 6 lists the checks. The machine-readable version is `policy_io.json`.

---

## 0. Summary

The policy runs at **50 Hz**. Each tick it takes a **127-D float32** observation and passes it through an MLP. The normalizer is built into the weights. It returns **16 raw values**. These become joint position targets in the **MuJoCo qpos** convention: `target = reference_qpos[frame] + EMA_0.5(clip(0.5·raw, ±0.6))`. Each target is then clamped to that joint's profile `command_range_rad`, which is the lab usable range minus 1°. It is **not** the MJCF ctrlrange.

Each tick, the real system must supply:

| Input | Comes from | Exact form |
|---|---|---|
| reference frame index | controller clock | 0 to 630. Frame 0 during the start hold, then one frame per 20 ms tick (section 5) |
| 16 joint angles | servo encoders | rad, MuJoCo qpos convention, policy joint order (section 3): `qpos_rad = rad_per_tick·ticks + offset_rad` from the lab `joint_mapping.json` |
| 16 joint velocities | estimated from the encoders | rad/s in the same convention, multiplied by 0.25 |
| pen pose | **perception** | The latest pose **in the palm frame `right_palm_link`**. Position: the pen's **geometric centre (shaft midpoint)**, in metres. Orientation: a quaternion **(w, x, y, z)**, scalar first, Hamilton, either sign. Its body **+X points along the shaft to the A_top head**. |
| previous raw action | controller state | the 16 raw outputs of the last tick, zeros at the start of the hold |

What perception must deliver, compared with what the policy was trained on:

| Property | Training (and nominal play) | Requirement for the lab pipeline |
|---|---|---|
| Frame | `right_palm_link` body frame (section 1.2) | the same frame the lab calls "MuJoCo right_palm body frame" in `cameras.json` |
| Pen origin / axis | geometric centre; +X toward A_top | The two ends must never swap. A swap is a 180° shaft error, and training terminates at 60°. Roll about the shaft is not observed and need not be accurate. |
| Update rate | 15 Hz sample-and-hold inside the 50 Hz loop. A new value every 3 or 4 ticks (measured 14.9/s) | ≥ 15 Hz; 30 Hz gives far more latency room (next row) |
| Age at the policy input | 20 to 80 ms without dropouts. Play mean 44 ms. In training, ages above 80 ms come only from dropouts (section 2.4). | Measure the end-to-end latency D, from exposure until the pose is usable by the control tick. A free-running camera at f Hz gives ages of D to D + 1000/f ms. **At 15 Hz, keeping the maximum ≤ 80 ms needs D ≤ 13.3 ms, and matching the 44 ms mean needs D ≈ 10.7 ms: there is no room for latency beyond the modelled 20 ms. At 30 Hz: D ≤ 46.7 ms (mean match at 27.3 ms).** Derivation in section 2.4. The deploy's logged `pen_age` is only a lower bound. |
| Constant calibration error | position bias up to ±8 mm per palm axis and 0.05 rad (2.9°) rotation, drawn per episode | palm-frame calibration well inside ±8 mm / 0.05 rad (2.9°) (M6) |
| Jitter | ±2 mm per axis and ±0.015 rad (0.86°) per capture, uniform | similar or better (the training config cites a measured PnP jitter of σ 0.2 to 0.3 mm and 0.15°, `pen_spin_env_cfg.py:110`) |
| Dropouts | the last frame is held and ages (enter 0.03, continue 0.78, at most 40 ticks) | hold the last valid pose; no smoothing, interpolation or prediction |

---

## 1. Conventions and frames

### 1.1 Units and rotations
- SI units throughout: metres, radians, seconds. Joint velocity is in rad/s before the 0.25 scale.
- Quaternions are **scalar-first (w, x, y, z), Hamilton product**, as in MuJoCo and mjlab. A quaternion maps body-frame vectors into the parent frame: `v_parent = R(q)·v_body`. This was checked against CPU MuJoCo `mj_kinematics`; the axis points agree to 4.4e-9 m.
- **The quaternion sign is not canonical across the files of this release.** `../rollouts/` stores w ≥ 0. `../demonstration/` and this folder keep the raw sign:
  - in `reference_command_v3n8_clip_002.npz`, 97 of the 631 frames have w < 0 (min −0.629);
  - in `golden_trace_play.npz` `pen_pose_palm`, 290 of the 680 ticks have w < 0.

  q and −q are the same rotation. **Compare rotations or shaft axes, never quaternion components.** The policy itself is sign-blind, because the observation uses points and not the quaternion.

### 1.2 Palm frame (`right_palm_link`)
Every Cartesian quantity in the observation is expressed in this frame. Nothing is expressed in world coordinates.

- **Body:** `robot/right_palm_link`. This is the upstream MJCF body `right_palm` (`orcahand_right.mjcf`), made the root, with the tower and wrist joint removed (`wuji_mjlab/assets/robots/orcahand_v1/orcahand_v1_cfg.py:92-137`). It is the same frame the lab calls "MuJoCo right_palm body frame" in `orcahand_sim2real_info_20261130/cameras/cameras.json`, and the "palm frame" in the team's `perception/config/wrist_tag.yaml`.
- **Axes**, checked against landmarks:
  - **+X** points from the index toward the pinky (ulnar).
  - **+Y** is the palm normal, out of the palm face. The pen is held at y = +5 to +9 cm.
  - **+Z** is distal, toward the finger bases. The middle-finger knuckle body is at z = +5 cm.
- **Origin:** the right_palm body origin. It lies 3.9 cm distal of the removed wrist hinge, which sits at (0.002, −0.0014, −0.0387) m in this frame with its axis along palm +X (MJCF `right_wrist`, ref −0.15 rad).
- **Pose in the simulation world (fixed, mocap):** position (3.6e-8, 3.0e-7, 0.4953) m, quaternion wxyz (0.42832, 0.55688, −0.54707, −0.45514). The world has +Z up. The palm axes expressed in world, i.e. the **columns** of R_world_from_palm:
  - +X = (−0.0129, −0.9992, −0.0383);
  - +Y = (−0.2194, −0.0345, 0.9750);
  - +Z = (−0.9756, 0.0210, −0.2188).

  `policy_io.json → palm_frame.R_world_from_palm_row_major` stores the same matrix as a list of its rows.
- **Gravity in the palm frame:** **(0.0383, −0.9750, 0.2188)**. Palm +Y is **12.8° from vertical-up**, and the fingers (palm +Z) point **12.6° below horizontal**. These are angles of the palm-frame axes, which is what an IMU or a level on the palm measures. The v3n8 reference was contact-repaired in simulation under this gravity direction, which comes from the Wuji fixed-wrist mount. The policy has no wrist action.

Landmarks in the palm frame, in metres (body origins from the MJCF; fingertip sites at reference frame 0):

| Landmark | x | y | z |
|---|---|---|---|
| thumb MP body `right_finger1_link1` | −0.0282 | 0.0178 | −0.0132 |
| index knuckle `right_finger2_link1` | −0.0251 | 0.0017 | 0.0451 |
| middle knuckle `right_finger3_link1` | −0.0021 | 0.0000 | 0.0499 |
| ring knuckle `right_finger4_link1` | 0.0329 | 0.0023 | 0.0372 |
| pinky knuckle `right_finger5_link1` | 0.0536 | 0.0080 | 0.0237 |
| thumb tip site (frame 0) | −0.0223 | 0.0591 | 0.0517 |
| index tip site (frame 0) | −0.0227 | 0.0617 | 0.0915 |
| middle tip site (frame 0) | −0.0021 | 0.0661 | 0.0452 |
| ring tip site (frame 0) | 0.0308 | 0.0862 | 0.0407 |
| pinky tip site (frame 0) | 0.0735 | 0.0613 | 0.0660 |
| simulated wrist-tag site (back of the palm) | pos (0, −0.016, −0.010), quat wxyz (0.7071, 0.7071, 0, 0): the tag's +Z points along palm −Y | | |

### 1.3 Pen frame (body `cube`)
The asset `wuji_mjlab/assets/objects/aruco_pen250/xmls/pen_tracking.xml` is identical to the team branch's `models/pen/assets/pen_tracking.xml`.

- **Origin:** the geometric centre, which is the shaft midpoint between the two head centres. The pose is the body frame (`root_link_pos_w` = MuJoCo `xpos`), **not the centre of mass**. Training randomizes the COM by ±4 cm along the shaft, while the observed origin stays at the geometric centre.
- **+X:** along the shaft toward the **A_top** head. The A_bottom head is at −X. Y and Z follow the head box axes; the policy does not observe them.

Dimensions in the play config (the real 250 mm pen):

| Part | Value |
|---|---|
| total length | 0.250 m (ends at ±0.125 m) |
| shaft cylinder | diameter 0.0149 m, length 0.178 m (from −0.089 to +0.089 m) |
| heads A_top / A_bottom | boxes 18 × 18 × 36 mm (36 mm along the shaft), centred at x = +0.107 / −0.107 m |
| mass | 0.030 kg, COM at the origin |
| training randomization | length U(0.205, 0.265) m with the heads kept 36 mm long at the ends; diameter U(0.014, 0.016) m; mass ×U(0.4, 1.6); COM offset ±4 cm axial and ±0.5 mm radial |

The points the policy observes always sit at ±0.100 m along +X, whatever the pen length. On the 250 mm pen they are 7 mm inboard of the head centres.

### 1.4 Joint angle convention
Joint angles are **MuJoCo qpos of the official OrcaHand v1 MJCF, including each joint's `ref`**. The lab's bundle-adjusted mapping `joint_mapping.json` (the 2026-11-30 map) produces exactly this coordinate: `qpos_rad = rad_per_tick·ticks + offset_rad`. The training `profile.json` uses identical slopes and offsets: its `mapping_sha256 = cec38f52…` equals the sha256 of `joint_mapping.json`. These are **not** orca_core degrees. `default_joint_pos` is 0 for all 16 joints (verified), so the joint observation is the absolute qpos.

**Joint names.** This release uses the short lab names (`thumb_mcp`, `index_abd`, …, `pinky_pip`), which are also the orca_core joint ids. `joint_mapping.json` and `profile.json` spell the same joints with a `right_` prefix: `right_thumb_mcp`, and so on. The MJCF and training names are `right_fingerN_jointM`. Section 3 maps all three. `policy_io.json` gives `lab_joint` (short) and `joint_mapping_json_name` for each joint.

---

## 2. Observation vector (127 float32, group `policy`)

The five terms are concatenated in the order below. The order and slices were verified every tick of a full play rollout.

| Slice | Dim | Term | Source on hardware | Frame and units | Noise in training (play: none) | Rate / latency in sim |
|---|---|---|---|---|---|---|
| 0:73 | 73 | `motion` | reference table, by frame | mixed (2.1) | none | 50 Hz, 1 frame per tick |
| 73:89 | 16 | `joint_pos` | encoders + lab mapping | rad, MuJoCo qpos | U(±0.015) rad per joint per tick; per-world calibration error | 50 Hz, 0 latency |
| 89:105 | 16 | `joint_vel` | estimated | 0.25·rad/s | U(±0.05) rad/s before ×0.25 | 50 Hz, 0 latency |
| 105:111 | 6 | `object_pose` | **perception** | palm frame, m, tanh-bounded | bias, jitter, dropout (2.4) | 15 Hz hold, 20 to 80 ms age |
| 111:127 | 16 | `last_action` | controller | raw policy units | none | 50 Hz |

None of the terms uses mjlab's observation `clip`, `delay` or `history`. The only scale is ×0.25 on `joint_vel`. mjlab applies the steps in the order compute → noise → clip → scale (`site-packages/mjlab/managers/observation_manager.py:346-356`).

### 2.1 `motion` [0:73]: the reference (no measurement)
Function: `mjlab.envs.mdp.observations.generated_commands` → `SingleHandTrackingCommand.command` (`…/pen_spin/mdp/commands.py:457-463`). For the current frame (`frame_ids`, `commands.py:400-403`) it holds:

| Slice | Content | Units / frame |
|---|---|---|
| 0:16 | reference joint angles in policy joint order (`reference_qpos` of the clip, `commands.py:727`) | rad, MuJoCo qpos |
| 16:22 | reference pen axis points [p_plus.xyz, p_minus.xyz], bounded `0.15·tanh(c/0.15)`. Computed from the reference pen pose in the reference palm frame, `subtract_frame_transforms(wrist_pose_w, object_pose_w)` (`commands.py:751-757`, `observations.py:144-183`) | m, palm |
| 22:73 | reference body-origin positions of 17 bodies, xyz each, not bounded (`commands.py:758-762`). Order: 0 `right_palm_link`, 1 to 4 `right_finger1_link1..4`, 5 to 7 `right_finger2_link1..3`, 8 to 10 `right_finger3_link1..3`, 11 to 13 `right_finger4_link1..3`, 14 to 16 `right_finger5_link1..3`. `right_palm_link` is always 0 and the link1 bodies are constant. | m, palm |

All 73 values for each of the 631 frames are in `reference_command_v3n8_clip_002.npz["command"]`. They were recomputed independently from the clip `.npz` and match the live observation to 7e-8. That file does not depend on the checkpoint; it is byte-identical to the one made for an internal ftA 9500 build (never published).

### 2.2 `joint_pos` [73:89]
`measured_joint_pos` (`…/mdp/lab20261130.py:192-197`) = `servo.nominal_position(true qpos) − default_joint_pos`, where the default is 0.

- In play, nominal equals true, so this is the qpos itself.
- In training, each simulated world has a fixed calibration error, shared by commands and readings: `true = anchor + scale·(nominal − anchor) + offset`, with scale ±2 to 3.3 % and offset ±1.5 to 5.5° per joint (`lab20261130.py:63-66`, `92-96`). On top of that comes U(±0.015) rad noise per tick. Verified: min/max ±0.0150, std 0.00866.
- The reading is not quantized in sim. The model joint range is `hard_range_rad` (section 3), so sim readings stay inside it except for the calibration error and noise.
- **Hardware:** convert present-position ticks with `joint_mapping.json` and do not clamp. Sync-reading 17 positions runs at about 345 Hz on the lab bus.

### 2.3 `joint_vel` [89:105]
`measured_joint_vel` (`lab20261130.py:200-203`) = qvel / calibration_scale, plus U(±0.05) rad/s in training (verified: std 0.0289), times **0.25**.

- The sim uses the exact physics velocity at the tick, with no lag.
- **Hardware** must estimate it. One encoder tick (about 0.0019 rad) per 20 ms is 0.096 rad/s, roughly twice the training noise bound. A backward difference lags about 10 ms.

### 2.4 `object_pose` [105:111]: the pen, from perception
Function: `StereoCaptureCameraModel` (`…/mdp/lab20261130.py:206-236`) on top of `ObjectPoseCameraModel` (`…/mdp/observations.py:193-351`).

The policy input is computed from the pen pose in the palm frame. The true value is `object_pose_wrist_local`, `observations.py:35-44`: `subtract_frame_transforms(palm pos/quat, pen root pos/quat)`, with the quaternion in wxyz.

```
p_plus  = pos + R(q) · (+0.10, 0, 0)        # A_top side, first
p_minus = pos + R(q) · (−0.10, 0, 0)        # A_bottom side
obs[105:111] = 0.15 · tanh([p_plus, p_minus] / 0.15)     # per coordinate, metres
```

- The tanh bound matters in the operating range. A coordinate of 0.10 m becomes 0.0874, and the largest reference coordinate (0.150 m) is compressed to 76 %. To invert: `p = 0.15·atanh(obs/0.15)`.
- Rotating the pen about its shaft changes nothing. Swapping the ends exchanges the two points, so a swap is **not** symmetric for the policy.

**How the camera is modelled** (verified by `dump_io.py`):

1. Each tick the camera model computes the true pose.
2. In training, it adds a per-episode bias and a per-tick jitter:
   - position bias U(±8 mm) per palm axis;
   - orientation bias of U(±0.05) rad about a random axis, left-multiplied, so the pen rotates about its own centre in the palm frame;
   - jitter of U(±2 mm) per axis and U(±0.015) rad about a random axis.
3. It pushes the result into a history and selects the frame **1 tick old** (`lag_ticks=(1,1)`).
4. In training, a dropout holds the old frame instead (enter 0.03, continue 0.78, at most 40 ticks).
5. A **15 Hz latch** (period 1/15 s, random phase at each reset) copies that value into the observation only on capture ticks and **holds it** in between.
6. The first observation after a reset is fresh (age 0).

**Play config:** bias, jitter and dropout are zero, but the 1-tick lag and the 15 Hz latch remain.

**Measured age of the pen value at the policy input:**

| Config | Age histogram (ticks of 20 ms) | Mean | p50 / p95 / p99 / max |
|---|---|---|---|
| play rollout, 680 ticks | 1: 204, 2: 204, 3: 203, 4: 68 (plus age 0 once, at reset) | 44 ms | at most 80 ms |
| training (bias and jitter zeroed to read the age exactly), 16 envs × 300 ticks with this policy | 1: 940, 2: 969, 3: 996, 4: 393, 5 to 30: 347 (plus age 0 four times) | 58 ms | 40 / 140 / 300 / 600 ms; 9.5 % older than 80 ms |

New pen values arrive every 3 ticks (134 times) or 4 ticks (68 times), 14.9 per second. The training row is a sample. Its dropout tail varies from run to run, because the policy's resets change the random draws. (History: the same measurement on an internal ftA 9500 build (never published) gave p95 120 ms.)

**Translating to hardware: the latency budget.**

*What the sim does.* On a capture tick c (every 3 or 4 ticks, 15 Hz, random phase) the camera latches the true pose of tick c − 1 and holds it. At tick n the age is therefore (n − c + 1) ticks: 20, 40, 60 or 80 ms. The latched pose is always tick-aligned. So the hold adds only 0, 20, 40 or 60 ms to a fixed 20 ms, with a mean hold of 1.2 ticks = 24 ms, a mean age of 20 + 24 = 44 ms and a maximum of 80 ms.

*What a real camera does.* The camera is free-running at f Hz, with period T = 1/f and any phase relative to the 50 Hz loop. Let D be the end-to-end latency from exposure until the pose is usable by the control loop: exposure and readout, USB and driver, detection and PnP, and transport to the controller. Each tick uses the newest usable pose, so the age at a tick is D + w. Here w, the time since that pose became usable, is spread uniformly over [0, T). Hence:

- age range D to D + T, mean D + T/2;
- **max age ≤ 80 ms** (the trained maximum without dropouts) requires **D ≤ 80 − T**;
- **mean age = 44 ms** (the trained mean) requires **D = 44 − T/2**.

| Capture rate | T | Age range | Mean age | D for max ≤ 80 ms | D for mean = 44 ms | Same as extra latency L = D − 20 ms |
|---|---|---|---|---|---|---|
| 15 Hz | 66.7 ms | D to D + 66.7 | D + 33.3 | **≤ 13.3 ms** | **10.7 ms** | L ≤ −6.7 ms / L = −9.3 ms |
| 30 Hz | 33.3 ms | D to D + 33.3 | D + 16.7 | ≤ 46.7 ms | 27.3 ms | L ≤ +26.7 ms / L = +7.3 ms |
| 60 Hz | 16.7 ms | D to D + 16.7 | D + 8.3 | ≤ 63.3 ms | 35.7 ms | L ≤ +43.3 ms / L = +15.7 ms |

How to read this:

- **Shift view.** Add an extra latency L to the modelled 20 ms and keep the sim's tick-aligned capture: the whole trained band moves to 20 + L … 80 + L (mean 44 + L). At 15 Hz any L > 0 already puts the oldest values beyond 80 ms. A free-running camera adds up to another 6.7 ms to the maximum (T − 60 ms) and 9.3 ms to the mean (T/2 − 24 ms). That is why the 15 Hz row asks for D below 20 ms.
- **15 Hz cannot fit the band.** At 15 Hz the age band is 66.7 ms wide, wider than the trained 60 ms, so no D keeps every age inside 20 to 80 ms. The D it needs (≤ 13.3 ms) is shorter than the modelled 20 ms and unrealistic for a USB camera pipeline. Example: D = 40 ms at 15 Hz gives ages of 40 to 107 ms, mean 73 ms.
- **30 Hz has room.** At 30 Hz any D from 20 to 46.7 ms keeps the whole band inside 20 to 80 ms.
- **Older ages in training.** Ages above 80 ms occurred in training only during dropouts. In this policy's sample they were 9.5 % of all samples.
- (The previous version of this document gave "about 20 ms or less" for 15 fps. That was wrong; the bound is 13.3 ms.)

**Comparing with the lab log.** `penspin_deploy` timestamps a frame after `cv2.read()` returns (`perception/pen_perception/camera.py:78`). So exposure, sensor readout and USB/driver time are excluded, and the logged `pen_age` is a **lower bound** of the true age (and of D). Measure D once end to end, for example with a blinking LED or a moving pen filmed next to a running clock. Add the missing part before comparing with `cam_age_ticks` in `golden_trace_play.npz`.

### 2.5 `last_action` [111:127]
`mjlab last_action(action_name="joint_pos")` (`site-packages/mjlab/envs/mdp/observations.py:80-83`) is the raw 16-D output of the previous tick, taken before scale, clip and EMA. It is zero right after reset. On hardware it is zero on the first HOLD tick.

### 2.6 Input normalization and sensitivity
The actor normalizes its own input: `(obs − mean) / (std + 0.01)` (rsl_rl `EmpiricalNormalization`, eps 1e-2). Its statistics are frozen in the checkpoint, so feed the raw 127-D vector.

The normalizer std of the ftA 10000 checkpoint shows how widely each input varied in training. That indicates where reading errors weigh most:

- `joint_pos`: a 1° error on **ring_mcp** is 0.53 normalized units, because its std is only 1.3° (the joint sits at its clamp). **ring_abd** gives 0.23 (std 3.9°), thumb_dip 0.14 and pinky_abd 0.13. Most other joints give 0.03 to 0.09 per degree.
- `object_pose`: std is 24 to 68 mm per coordinate. The palm-normal (y) coordinates are the tightest, at 24 to 28 mm, so 1 mm is about 0.03 normalized units there.

### 2.7 Critic group (reference only, 245-D)
The critic group is privileged and not needed for deployment: `motion` 0:73, `joint_pos` 73:89 (`joint_pos_rel`, no noise), `joint_vel` 89:105 (×0.25), `object_pose` 105:111 (true bounded axis points, no camera model), `last_action` 111:127, `link_pos` 127:178, `joint_position_error` 178:194, `link_position_error` 194:245.

---

## 3. Joints: order, lab mapping, ranges

The action and the observation use the same order. It is also the MuJoCo model order: `right_finger1_joint1..4` (thumb mcp, abd, pip, dip), then for fingers 2 to 5 joint2 (abd), joint1 (mcp), joint3 (pip). Servo IDs in this order: 13, 14, 16, 15, 3, 2, 1, 4, 9, 8, 12, 10, 11, 5, 7, 6.

- **Target clamp** is profile `command_range_rad` = **model range used** shrunk by 1° on each side. It is not the MJCF ctrlrange.
- **Model range used** is profile `hard_range_rad` = the lab `usable_ticks` mapped to radians, intersected with the original MJCF range. The joint range and actuator ctrlrange in sim are set to this.
- Servo IDs and the lab mapping come from `orcahand_sim2real_info_20261130/joint_mapping/joint_mapping.json` (the 2026-11-30 map; identical slope and offset in `profile.json`; `usable_ticks` differs by 1 tick for middle_abd, pinky_abd and pinky_mcp).
- The **lab name** column is the name used throughout this release and the orca_core joint id. In `joint_mapping.json` it is spelled with a `right_` prefix, for example `right_thumb_mcp`.

| # | policy joint (training / MJCF) | lab name (= orca_core id) | servo ID | rad/tick | offset_rad | target clamp [deg] | model range used [deg] | ref frame 0 [deg] | play target min..max [deg] |
|---|---|---|---|---|---|---|---|---|---|
| 0 | `right_finger1_joint1` | thumb_mcp | 13 | -0.0018209 | 3.64715 | -30.93 .. 48.97 | -31.93 .. 49.97 | 3.31 | -5.5 .. 39.5 |
| 1 | `right_finger1_joint2` | thumb_abd | 14 | -0.0021892 | 5.62536 | -60.39 .. -1.06 | -61.39 .. -0.06 | -5.14 | -36.7 .. -1.1 |
| 2 | `right_finger1_joint3` | thumb_pip | 16 | -0.0019626 | 1.22515 | -44.51 .. 68.86 | -45.51 .. 69.86 | 31.18 | -19.1 .. 34.5 |
| 3 | `right_finger1_joint4` | thumb_dip | 15 | -0.0019540 | 7.06659 | -47.87 .. 78.21 | -48.87 .. 79.21 | -30.18 | -47.9 .. -20.2 |
| 4 | `right_finger2_joint2` | index_abd | 3 | 0.0021400 | -6.82986 | -53.50 .. 13.04 | -54.50 .. 14.04 | -0.87 | -41.2 .. 13.0 |
| 5 | `right_finger2_joint1` | index_mcp | 2 | -0.0019225 | 2.04625 | -9.20 .. 93.88 | -10.20 .. 94.88 | 57.96 | 19.3 .. 93.9 |
| 6 | `right_finger2_joint3` | index_pip | 1 | -0.0020873 | 5.77159 | -18.95 .. 104.74 | -19.95 .. 105.74 | -18.75 | -19.0 .. 16.3 |
| 7 | `right_finger3_joint2` | middle_abd | 4 | 0.0021760 | -1.01421 | -27.56 .. 35.89 | -28.56 .. 36.89 | -5.91 | -21.2 .. 35.9 |
| 8 | `right_finger3_joint1` | middle_mcp | 9 | -0.0019393 | 3.47196 | -18.97 .. 89.48 | -19.97 .. 90.48 | 60.75 | 40.8 .. 89.5 |
| 9 | `right_finger3_joint3` | middle_pip | 8 | -0.0020087 | 4.35981 | -18.98 .. 99.99 | -19.98 .. 100.99 | 65.81 | 4.9 .. 100.0 |
| 10 | `right_finger4_joint2` | ring_abd | 12 | -0.0017313 | -0.13436 | -16.92 .. 30.58 | -17.92 .. 31.58 | 29.57 | 12.1 .. 30.6 |
| 11 | `right_finger4_joint1` | ring_mcp | 10 | -0.0019775 | 7.91712 | -18.98 .. 86.09 | -19.98 .. 87.09 | 86.09 | 85.7 .. 86.1 |
| 12 | `right_finger4_joint3` | ring_pip | 11 | -0.0019491 | 4.78718 | -17.31 .. 102.20 | -18.31 .. 103.20 | -7.68 | -17.3 .. 81.4 |
| 13 | `right_finger5_joint2` | pinky_abd | 5 | 0.0022428 | -3.19397 | -5.95 .. 60.67 | -6.95 .. 61.67 | 24.08 | 12.7 .. 57.8 |
| 14 | `right_finger5_joint1` | pinky_mcp | 7 | -0.0019145 | 6.91884 | -18.98 .. 96.94 | -19.98 .. 97.94 | 45.88 | -6.3 .. 95.1 |
| 15 | `right_finger5_joint3` | pinky_pip | 6 | -0.0019780 | 2.28194 | -18.98 .. 106.97 | -19.98 .. 107.97 | -18.98 | -19.0 .. 16.9 |

Exact radians, usable ticks, the original MJCF ranges and the calibration randomization per joint are in `policy_io.json → joints`.

---

## 4. Action interface

The action is 16 unbounded raw values (`clip_actions=None`) in the joint order above. The class is `MeasuredResidualAction` (`…/mdp/lab20261130.py:171-189`), which extends `SingleHandResidualEMAAction` (`…/mdp/actions.py:13-124`).

```
residual = clip(0.5 · raw, −0.6, +0.6)                 # rad          actions.py:51-53
ema      = 0.5 · residual + 0.5 · ema_prev              # ema = 0 at reset / HOLD   actions.py:54-56
target   = reference_qpos[frame] + ema                  # frame = the frame in THIS tick's observation   actions.py:59-61
target   = clip(target, clamp_lo, clamp_hi)             # section 3 "target clamp" (command_range_rad)   lab20261130.py:178-180
goal_ticks = round((target − offset_rad) / rad_per_tick)  # quantized exactly like this in the sim servo, lab20261130.py:129-131
```

- `encoder_bias` is 0, because this task removes that event.
- Training only: action masking. With probability 0.06 × curriculum per tick, 3 random joints keep their previous target for 1 to 5 ticks. There is none at deployment.
- One target is sent per 20 ms tick and held over the 4 physics substeps. There is no interpolation, filtering or rate limiting other than the servo itself.

**The clamp is part of the policy's behaviour.** In the nominal play rollout of ftA 10000 (680 ticks), every tick has at least one joint at the clamp, and 34 % of all joint-ticks are at it. "At the clamp" means within 1e-5 rad, the same tolerance as `../rollouts/summary.json`.

| Joint | Share of ticks at the clamp | Share of ticks hitting the ±0.6 rad residual clip |
|---|---|---|
| ring_mcp | 99.9 % at the upper bound | 5 % |
| thumb_dip | 96.9 % lower | 66 % |
| index_pip | 81.2 % lower | 9 % |
| pinky_pip | 73.4 % lower | 68 % |
| ring_abd | 72.8 % upper | 1 % |
| middle_pip | 37.4 % upper | 48 % |
| index_abd | 24.9 % upper | 27 % |
| middle_mcp | 23.2 % upper | 18 % |
| ring_pip | 20.7 % lower | 58 % |
| thumb_abd | 9.0 % upper | 0.1 % |
| index_mcp | 4.3 % upper | 2 % |
| middle_abd | 0.9 % upper | 14 % |

The other four joints (thumb_mcp, thumb_pip, pinky_abd, pinky_mcp) never reach the clamp. The residual clip is also hit often by pinky_mcp (62 %), thumb_mcp (51 %) and thumb_pip (41 %). Some joint hits it on 99.9 % of ticks. The median |EMA residual| is 0.32 rad.

**The reference itself sits on the clamp boundary for some joints.** It is within 1e-6 rad of the bound for:
- index_pip lower bound, 30 % of the 631 frames;
- ring_mcp upper bound, 57 % (86.09°, which is also its frame-0 value);
- ring_abd upper bound, 24 %;
- pinky_pip lower bound, 0.5 %.

It never goes beyond the clamp. Comparing the float32 clip with the float64 bounds leaves residues of at most 1.2e-8 rad, which are float32 rounding and not violations. Float32 against float32 gives 0 frames outside. A deployment that clamps to a wider range (the MJCF ctrlrange, M2) lets these joints go where the policy never went.

**Servo model** (`MeasuredServo`, `lab20261130.py:33-155`; profile from the 2026-11-30 lab STS3215 tests). It represents what the real servo will do; do not reproduce it in software. Each goal goes through, in order:

1. clamp and quantization to encoder ticks;
2. **pure delay**: nominal 45 ms; in training U{30 … 70} ms in 5 ms steps, drawn per episode;
3. backlash of 5 ticks (scaled U(0, 1) per world in training) and a 3-tick deadband;
4. a trapezoidal profile: 1900 ticks/s (×U(0.85, 1.15)) and 5000 ticks/s² (×U(0.8, 1.2));
5. the MuJoCo position actuator.

Measured on index_mcp in play: the goal changed at substep 20 and the output started moving at substep 29, a **9-substep = 45 ms** pure delay. Maximum speed is 3.65 rad/s and acceleration 9.6 rad/s² for this joint.

Policy compute and bus write time are modelled as **zero**. On hardware they count against the 30 to 70 ms delay band.

---

## 5. Timing

- Physics: dt 0.005 s (implicitfast), decimation 4. **Control: 0.02 s (50 Hz)**, i.e. 4 × 0.005 s physics steps.
- Reference: 50 fps, **one frame per control tick**. `frame_dt == step_dt` is enforced (`commands.py:352-361`).
- Clip: the v3n8 reference (Wuji clip_002 retargeted), **631 frames**: 12.62 s of frames at one frame per 20 ms tick, or a 12.60 s span from the first to the last frame. These are v3n frames 64 to 694.
- Source time: source time after the trim = source_frame/50 − 1.84 s. It is 0.818 s at frame 0 and 11.30 s at frame 630. The source advances 0.30 to 1.00 source frames per tick; the per-frame mapping is in `../demonstration/`. v3n is clip_002 trimmed at source frame 92 (1.84 s) and retimed ×1.228 slower.

**Order within one tick** (mjlab `ManagerBasedRlEnv.step`, `site-packages/mjlab/envs/manager_based_rl_env.py:386-506`):

1. The policy reads `obs[n]`: the state at t_n and reference frame f_n.
2. `target[n] = clip(ref_qpos[f_n] + EMA(…))`.
3. Four physics substeps run with the servo model.
4. Terminations and the tracking metrics are evaluated on the post-physics state, still against f_n.
5. The reference advances to f_{n+1}.
6. `obs[n+1]` is computed after the physics.

So the reference in an observation is the target for the next 20 ms, and the residual of that tick is added to that same frame.

**Frame index (play config, verified every tick).** Tick n = 0 is the first observation after reset.
- Observation n shows frame `clamp(n − 49, 0, 630)`, and `time_steps = n − 49`.
- On a play reset, frame 0 is observed on ticks 0..49 (50 ticks, 1.0 s). Ticks 0..48 have time_steps < 0; this is HOLD. Tick 49 is frame 0 with time_steps 0, which corresponds to the deploy's first POLICY tick.
- Frame k is shown at tick 49 + k, so frame 630 is at tick 679.
- The episode ends after the action of tick 679 (`reference_end`: `time_steps + 1 ≥ 631`): 680 ticks, 13.6 s.

**What the policy expects at t = 0, the start of HOLD** (verified at reset):
- Hand at reference frame 0. The joint angles in degrees, in policy order, are: 3.31, −5.14, 31.18, −30.18, −0.87, 57.96, −18.75, −5.91, 60.75, 65.81, 29.57, 86.09, −7.68, 24.08, 45.88, −18.98. The rad values are in `policy_io.json → start_pose`.
- Joint velocities 0, last action 0, EMA state 0.
- Pen at the reference frame-0 pose in the palm frame:
  - centre (−0.0105, 0.0711, 0.0667) m;
  - quaternion wxyz (0.8772, 0.4318, −0.2007, 0.0615), raw sign;
  - shaft (A_top) direction (0.912, −0.065, 0.405): toward the pinky side and slightly distal.
- Over the whole clip the pen centre stays within x −2.5 to −0.6 cm, y 4.8 to 9.0 cm, z 4.5 to 8.7 cm.

**Training start distribution (ftA).**
- 40 % of resets set time_steps = −k, with k drawn uniformly from 25 to 150. Frame 0 is then observed for k ticks (**0.5 to 3.0 s**). Of those, k − 1 ticks have time_steps < 0, the deploy HOLD equivalent (0.48 to 2.98 s).
- The other 60 % start at a frame s chosen by adaptive sampling (0.5 s bins, 20 % uniform mix). The state is written at frame s, and the first observation already shows frame s + 1.
- Every reset places the hand exactly on the reference. The pen is placed exactly too, except for an axial slide of U(±2 cm) and a roll about the shaft of U(±20°), both scaled by the curriculum. The pen is never offset sideways or tilted at reset.
- The policy has therefore **never observed frame 0 for more than 3 s**. The evaluation and the nominal play used exactly 1.0 s: 49 HOLD ticks plus the first POLICY tick. In the stress evaluation, many failures happen in this start hold under pushes.

---

## 6. Verification performed (`tools/dump_io.py` with ftA 10000, all passed)

| Check | Result |
|---|---|
| Checkpoint sha256 | `3c7d7c4b…16dd`, iteration 10000 |
| Observation order and slices: each 127-D vector compared with each term's own output (scale applied) | 0.0 difference, 680 ticks |
| `motion` vs independent numpy recomputation from the clip `.npz` | max 7.3e-8 |
| `joint_pos` vs raw MuJoCo `qpos` at the joint addresses | max 1.2e-7 |
| `joint_vel` vs 0.25 × raw `qvel` | 0.0 |
| `object_pose` vs numpy axis points from raw `xpos/xquat` of the palm and pen, matched to a past tick | max 7.7e-8; age found every tick (0 ambiguous) |
| warp state vs CPU MuJoCo `mj_kinematics` (tick 120) | xpos 0.0; axis points 4.4e-9 |
| `last_action` = previous raw output | 0.0 |
| EMA state and joint target vs the formula in section 4 | max 6.3e-8 / 1.2e-7 rad |
| frame index = `clamp(n − 49, 0, 630)`, time_steps = n − 49 | exact |
| policy deterministic (same output for the same input) | yes |
| reset state = reference frame 0 (qpos, pen 8.8e-9 m, qvel 0, last action 0) | yes |
| training noise: joint_pos U(±0.015), joint_vel U(±0.05) before ×0.25 | verified (bounds and std) |
| servo pure delay (play) | 9 substeps = 45 ms |
| reference vs target clamp | on the boundary for 4 joints, never beyond (section 4) |
| `reference_command_v3n8_clip_002.npz` rebuilt from the clip | identical arrays; file unchanged (sha256 `4d8a4f35…`) |
| `tools/obs_builder_reference.py` (numpy only) rebuilds every observation and target of the golden trace | max 1.2e-7: PASS |
| nominal tracking in this rollout, for orientation | **median pen-centre error 1.88 cm, shaft-axis error 5.59°.** Measured right after each tick's physics against the frame shown in that tick, over the 631 ticks with time_steps ≥ 0 (ticks 49..679). This is the definition of the `eval_*` columns in `../rollouts/`. At observation time: 1.87 cm / 5.60°. Maximum shaft-axis error 44.6°, below the 60° failure limit. |

---

## 7. Comparison with the team deployment guide

This compares the policy against branch `origin/share-penspin-handoff-20261201` of `back2-thebasic/Orcahand-Safe-Assembly`. The branch head is `a91c879`, which only adds `tasks/pen_spin/training/handoff_20261201`. The deploy, perception and policies files are unchanged since `32f03ce`/`45318e6`. The files compared are `tasks/pen_spin/deploy/README.md`, `deploy/export_bundle.py`, `deploy/penspin_deploy/*`, `perception/*` and `policies/clip002_004_dr_scratch/deploy/contract.json`. Each item was re-checked against that branch for ftA 10000. The same list, with more detail, is in `tools/deploy_guide_comparison.json` and `policy_io.json → team_deploy_guide_comparison`.

| ID | Severity | Topic | This policy expects | Team guide / code | What to do |
|---|---|---|---|---|---|
| M1 | high | bundle, task, clip | task `…v3n8_Clip2_DR`; the v3n8 reference (Wuji clip_002 retargeted), 631 frames, starting at source 0.818 s, v3n timing | `README.md:15` uses the old bundle (`clip002_004_dr_scratch`: task `OrcaHandV1_PenSpin_Continuous002004_DR`, clip_002 = 658 frames). `export_bundle.py:46,56` forces the old recipe. The branch's training workspace does not register the v3n8 task. | Add the task with this release's `../overlay/`. Then export a new bundle from `model_10000.pt` with the v3n8 task and **without** the recipe override. Its clip must equal `reference_command_v3n8_clip_002.npz`. |
| M2 | high | target clamp | clamp to `command_range_rad` (section 3); binds every tick | `control.py:58-60` clamps to the MJCF ctrlrange. It is wider than the training clamp by up to 19.1° (thumb_mcp lower), 15.6° (ring_abd upper), 10.8° (index_mcp lower), 10.3° (ring_abd lower), 9.4° (middle_abd lower) and 7.0° (middle_pip upper). For ring_mcp upper, which binds 99.9 % of ticks, it is +4.9°. Re-exporting with the same script would give `hard_range` (still 1° wider). | clamp to `target_clamp_range_rad` |
| M3 | high | joint angle convention | lab `joint_mapping.json` (ticks → MuJoCo qpos); the calibration randomization covers only ±1.5 to 5.5° | `joint_map.py`: orca_core degrees + MJCF `ref` offset, sign +1, "still has to be confirmed on the hand". The lab notes warn against mixing the two. | read and write through `joint_mapping.json`, or prove that orca_core + qpos0 matches it within about 1° |
| M4 | medium | palm orientation | gravity in the palm frame (0.0383, −0.9750, 0.2188): palm +Y 12.8° from vertical-up, fingers 12.6° below horizontal | `--wrist-deg 0` (`README.md:70`) has no stated relation to gravity. The lab measured "palm up, flat". Wrist servo 17 is unmapped. | Set the mount or wrist so the gravity direction matches within a few degrees. Use the same wrist angle for calibration and runs. |
| M5 | medium | pen latency accounting | age 20 to 80 ms (mean 44). At 15 Hz that needs D ≤ 13.3 ms, at 30 Hz D ≤ 46.7 ms (section 2.4). | `camera.py:78` timestamps a frame after `cv2.read()` returns, so exposure, readout and USB/driver time are not counted. The logged `pen_age` is a **lower bound**, and the 150 ms timeout bounds only the measured part. | Measure D end to end once (LED or clock test). Prefer 30 Hz if D > 13.3 ms. Keep "latest valid pose, no smoothing". |
| M6 | medium | palm-frame calibration | error well inside ±8 mm / 0.05 rad (2.9°) | `wrist_tag.yaml` is a placeholder (`measured: false`, a sim site on the back of the palm). The guide uses AprilTag ID 0 (50.4 mm) on the palm. The lab uses tag id 320 (20 mm) on the wrist base plus a wrist-hinge model, and the `cameras.json` extrinsics are valid only for the 2026-11-30 setup. | Pick one chain to `right_palm_link`. Check it with a known pen placement (README step 5, `README.md:115`). |
| M7 | medium | hold length | frame 0 observed 0.5 to 3.0 s in training (HOLD 0.48 to 2.98 s); 1.0 s (HOLD 49 ticks) in evaluation | HOLD lasts until Enter is pressed (`loop.py:262-263`). The guide says "watch for a few seconds". | Start the clip about 1 s (at most 3 s) after entering HOLD. |
| M8 | medium | start tolerance | exact frame-0 pose; only ±2 cm axial slide and ±20° roll seen | `loop.py:205-221` starts within 5 cm / 60° (the failure thresholds) | Treat 5 cm / 60° as a failure limit, not as the start region. |
| M9 | low | joint velocity | exact velocity (+U(±0.05) rad/s) × 0.25 | `control.py:63-89`: finite difference with a 100 Hz low-pass. Quantization (0.096 rad/s per tick) is about twice the training noise, and it lags about 10 ms. | Acceptable. Consider the servo's speed register. |
| M10 | low | actuator path and delay | 30 to 70 ms command → motion in total (nominal 45); 1900 ticks/s, 5000 ticks/s², deadband 3, backlash 5 | orca_core `set_joint_positions` with its own mode and current limit | Keep compute + write to a few ms, with no extra smoothing. Set the servo registers as measured. |
| M11 | low | contract camera model | `capture_hz` 15 sample-and-hold; training hold 0.5 to 3.0 s | The old `contract.json` `camera_model` has no `capture_hz`. `first_frame_hold_s` is the play value. | Add both to the new contract. |
| M12 | low | frame index during POLICY | frame k exactly at tick 49 + k; the first POLICY tick shows frame 0 (time_steps 0) | `bundle.py:29-35`, `loop.py:190-191`: the first POLICY tick shows frame 0, **which matches play tick 49**. The index is wall-clock anchored, so a late tick skips a frame. | Keep the loop on time and log frame and tick time. (An earlier version called the first POLICY tick "one extra tick"; it is not.) |
| C1 | consistent | observation layout and action math | 73/16/16/6/16; ×0.25; 0.5 scale; ±0.6 clip; EMA 0.5; resets at HOLD; 50 Hz | `control.py`, `bundle.py`, `loop.py` match, apart from M2 | reuse |
| C2 | consistent | pen message and pen frame | palm-frame [x, y, z, qw, qx, qy, qz], centre origin, +X toward A_top, tanh-bounded ±0.10 m points | `bridge.py`, `palm.py:118-121` (`POLICY_IN_TAG`, +X toward A_top), `pen_tags.json` origin at the shaft midpoint, `geometry.py` bounded points, identical `pen_tracking.xml` | Keep. Confirm the ends never swap. |

---

## 8. How to check the lab perception against this spec

1. **Run the reference implementation.** `python3 -B tools/obs_builder_reference.py` needs only numpy and should print PASS (any python with numpy). Use its `build_observation` and `ActionProcessor`, or diff your own code against `golden_trace_play.npz`. That file records obs, raw, ema, target, qpos, qvel, the true and observed pen pose, the camera age, the frame, time_step and the tracking errors.
2. **Check the start pose, the frame and the pen ends.**
   - Put the hand at v3n8 reference frame 0. Command row 0 of the `ticks_*` columns of `../demonstration/demonstration_v3n8.csv` (rounded to whole ticks), or `start_pose.reference_qpos_frame0_rad` in `policy_io.json` mapped through `joint_mapping.json`. Read the joints back through `joint_mapping.json`; each should agree within the 3-tick deadband of about 0.35°.
   - **Do not use the start (EASE) pose of the existing `clip002_004_dr_scratch` bundle.** Its frame 0 differs from v3n8 frame 0 by up to 38° (middle_pip; thumb_abd 35.5°).
   - Place the pen in the start grasp and log the perceived pose in the palm frame.
   - Compare it with `start_pose.reference_pen_pose_palm_frame0_wxyz` (the same pose as the `pen_palm_*` columns of CSV row 0). Compare the rotation or the shaft axis, not the quaternion components (section 1.1).
   - **Pass criterion:** the centre is within 1 to 2 cm of (−0.0105, 0.0711, 0.0667) m, and the A_top direction is ≈ (0.912, −0.065, 0.405) in the palm frame, never reversed.
   - The result depends on the palm-frame calibration (M6). A failure can come from the calibration chain to `right_palm_link`, not only from the pen detection.
   - Then move the pen about 20 mm along palm +X, +Y and +Z (the axes in 1.2) and check the sign and size of each change.
3. **Check the calibration error.** Any constant offset of the palm frame beyond ±8 mm / 0.05 rad (2.9°) is outside training (M6).
4. **Check latency and rate.** Measure the exposure → control-tick latency D end to end (section 2.4). The deploy's `pen_age` alone underestimates it. At 15 Hz, ages stay within the trained 20 to 80 ms only if D ≤ 13.3 ms. At 30 Hz the limit is D ≤ 46.7 ms. Dropouts should be rare and short.
5. **Check the joint conventions.** Readings and commands go through `joint_mapping.json`, and targets are clamped to section 3 (M2, M3).
6. **Check gravity.** Gravity in the palm frame should be (0.0383, −0.9750, 0.2188): palm +Y 12.8° from vertical-up and fingers 12.6° below horizontal (M4).
7. **Check the hold.** Start the clip about 1 s after entering HOLD (M7).

---

## 9. Files in this directory

| File | Content |
|---|---|
| `POLICY_IO.md` | this document |
| `policy_io.json` | Machine-readable spec: observation terms (name, slice, dim, function, file:line, params, noise in train and play, frame, units, representation, source, rate, latency, the hardware latency budget, measured camera age), action (clamp activity, reference vs clamp), servo, timing, pen, palm frame, joints, start pose, verification, checkpoint selection, team-guide comparison |
| `golden_trace_play.npz` | One full nominal play rollout of this policy (680 ticks), seed 7. Includes the hardware-style inputs (`qpos`, `qvel`, `pen_pose_palm_observed`, `frame`, `time_step`) and outputs (`raw`, `ema`, `target`), plus `eval_pos_err_cm` / `eval_axis_err_deg`. Its `notes` entry describes every key; `hold_ticks` = 49 and `frame0_ticks` = 50. |
| `reference_command_v3n8_clip_002.npz` | Per frame: `command` (631 × 73), `reference_qpos` (631 × 16), `object_pose_local` (631 × 7, palm frame, wxyz, raw sign), `link_pos_local` (631 × 17 × 3), `fps` = 50. Checkpoint independent. |
| `tools/dump_io.py` | Regenerates `tools/dump_io_runtime.json` and `golden_trace_play.npz` from the running mjlab environment (CPU, about 3 min). It rebuilds `reference_command_v3n8_clip_002.npz` and rewrites it only if its content changed. |
| `tools/build_policy_io.py` | builds `policy_io.json` from the runtime dump and `tools/deploy_guide_comparison.json` |
| `tools/obs_builder_reference.py` | numpy-only observation and action reference, with a self-test against the golden trace |
| `tools/dump_io_runtime.json` | raw runtime dump, including the full observation-manager configuration for train and play |
| `tools/deploy_guide_comparison.json` | the section 7 comparison with the team deployment guide |
| `SHA256SUMS` | sha256 of every file in this folder (`shasum -a 256 -c SHA256SUMS` from this folder) |

To regenerate, use a python with mjlab 1.6.0 and a training workspace that registers the v3n8 task (the handoff workspace, or the team workspace after `../overlay/apply_overlay.sh`). `tools/dump_io.py` reads the released checkpoint `../policy/model_10000.pt` by default (resolved relative to the script, so it works from any directory) and checks its sha256; `--ckpt PATH` selects another copy. It finds the training repo `<workspace>/tasks/reorient/wuji-mjlab` as the current directory if that is such a checkout, else through the handoff layout (this release in `<handoff>/release/`, the workspace in `<handoff>/orcahand_training_workspace/`).

**Outside the handoff layout** (for example this release inside the team repo), pass the workspace argument explicitly: `--wuji-mjlab <workspace>/tasks/reorient/wuji-mjlab`, or run from that folder. Pass `--ckpt` as well if this `docs` folder is no longer next to the release's `policy/` folder.

```bash
MPLCONFIGDIR="$TMP/mpl" WARP_CACHE_PATH="$TMP/warp" "$VENV/bin/python" -B "$DOCS/tools/dump_io.py" --wuji-mjlab "$WS/tasks/reorient/wuji-mjlab"
python3 -B "$DOCS/tools/build_policy_io.py"
"$VENV/bin/python" -B "$DOCS/tools/obs_builder_reference.py"
cd "$DOCS" && find . -type f ! -name SHA256SUMS ! -name .DS_Store | sed 's|^\./||' | sort | xargs shasum -a 256 > SHA256SUMS
```

Here `DOCS` is this `docs` folder, `VENV` is the python environment (for example the handoff `.venv`), `WS` is the training workspace root (`orcahand_training_workspace`), and `TMP` is any scratch directory.
