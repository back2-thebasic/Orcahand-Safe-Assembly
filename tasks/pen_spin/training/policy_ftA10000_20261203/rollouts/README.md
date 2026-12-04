# Rollout traces: ftA 10000 in simulation, tick by tick

These are simulation traces of the released pen-spin policy **ftA 10000**: `../policy/model_10000.pt`, iteration 10000 of training run `carc_checkpoints/runpod/2026-12-03_10-32-53_ftA` (internal, not shipped; provenance only), sha256 `3c7d7c4bbecdd21e93290f3510800684c30964e917c884420fe4d1709ac216dd`. Each file has one row per 50 Hz control tick. Each row holds what the policy observed, what it commanded, and where the hand and pen actually were. Use them to line up a lab run, meaning the perception output and the `penspin_deploy --log` file, against what the policy saw and expected in training: by frame, by time and by convention. `tools/align_lab_log.py` does this alignment for a deploy log.

All runs use task `OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR`, which tracks **the v3n8 reference (Wuji clip_002 retargeted)**. The reference is **not a lab recording**. It is the Wuji official pen-spin dataset clip `02_continuous_single_axis/clip_002` (MediaPipe hand landmarks + pen pose, 658 frames at 50 Hz), retargeted to OrcaHand v1 and refitted to the joint ranges measured on the lab hand on 2026-11-30. It is the V3 "v3n" variant: trimmed at source frame 92 = 1.84 s, then retimed ×1.228 to the measured servo speed and acceleration budget (695 frames). It was then sliced at v3n frame 64 (source 0.818 s after the trim) into "v3n8" (631 frames). "20261130" in the names is the date of the lab hardware measurements. See `../demonstration/` for the reference itself.

**Why ftA 10000.** These numbers are quoted from the large-sample GPU evaluation from source 0.8 s (`../eval/`) and were not re-measured here. Stress test (full DR + disturbances, 2048 episodes): success 47.0 % [44.9, 49.2], tied best with ftA 9000 and ft0 8500; v3n 7500 (before fine-tuning) reached 38.7 %. DR only, no disturbances (1024 episodes): 89.6 % ± 1.9, the best group, with 0.1 % start-hold failures; v3n 7500 reached 78.1 %. Nominal play completes the clip. Failures cluster in two places:

- the 1 s start hold under pushes (about 35 % of stress episodes, mostly caused by the disturbances);
- source time 5.75–7.0 s (fast shaft rotation), mostly through shaft-axis errors.

When the pen is lost, the physics often also trips the `unstable` termination in the same step. Training had occasional numerically exploding episodes, which caused value-loss blow-ups and policy collapses (ft0 ≥ 11800, ftB2k 13300+). ftA 10000 precedes ftA's minor event at iteration 10147.

Every number below comes from the running code. The scripts check their own consistency (see [How the traces were checked](#how-the-traces-were-checked)).

## Files

| File | What it is |
|---|---|
| `nominal_seed7.npz` / `.csv` | **Nominal** run (play config, seed 7): nominal measured servo, no domain randomization (DR), noiseless 15 Hz camera model, no disturbances. 1 s hold of frame 0, then the full clip up to `reference_end`. 680 ticks. **Result: completes the clip.** Median tracking error 1.88 cm / 5.59 deg (definition under [summary.json](#summaryjson)). |
| `stress_seed4.npz` / `.csv` | **Stress** run (training config, everything at full strength, seed 4). **Result: completes the clip**, 680 ticks. Median tracking error 2.10 cm / 6.95 deg. Pen pushes on 160 ticks, fingertip pushes on 420, action masking on 122. Servo pure delay 30 ms, camera bias (3.8, 6.1, −2.5) mm and 0.76 deg. |
| `stress_seed3.npz` / `.csv` | **Stress** run, seed 3. **Result: fails during tracking** at t_s = 8.02 s (tick 401), frame 352, **source 6.10 s** after the trim (shaft axis ≥ 60 deg). The physics trips `unstable` 7 ticks later, which ends the trace (408 ticks), before the 1 s tail the script would otherwise keep. Median tracking error before the failure 2.55 cm / 8.51 deg. |
| `*_pen.png` | Pen position and shaft axis in the palm frame. Each panel plots the sim, the reference and what the camera model delivered to the policy. Also shown: eval errors, source time against control time, a histogram of the pen-pose age and the active disturbances. |
| `*_joints.png` | All 16 joints in action order. Each panel plots the measured angle, the reference and the commanded target (deg). |
| `summary.json` | Outcome of **every** run, including all 10 scanned stress seeds: failure step, time, frame and source time, failure reason, env terminations, tracking medians, push counts, servo delay, camera-age histogram and how often each joint target sits at its limit. Also records the selection of the stress traces. |
| `tools/make_traces.py` | Regenerates everything (see [Regenerate](#regenerate)). The output is deterministic: repeated runs give bit-identical arrays. |
| `tools/align_lab_log.py` | Aligns a `penspin_deploy --log` file with a trace and writes per-tick comparisons, summary statistics and optional plots (see [Align a lab log](#align-a-penspin_deploy---log-with-a-trace)). It first checks that the log comes from a v3n8 bundle and starts at the v3n8 start pose, and refuses (exit status 3) otherwise unless `--force`. numpy only. **Tested on synthetic logs only.** |
| `tools/test_align_lab_log.py` | Builds synthetic deploy logs with known injected deviations and checks that `align_lab_log.py` recovers them and that its input checks refuse logs from a wrong clip or a wrong start pose. |
| `tools/verify_traces.py` | Independent numpy re-check of every trace (frames, axes, errors, observation layout, action processing, timing, CSV). |
| `SHA256SUMS` | Checksums of every file in this folder: `shasum -a 256 -c SHA256SUMS`. |

## Stress seeds 1–10 and how the two stress traces were chosen

**Selection rule.** `make_traces.py` runs stress seeds 1 to 10 in increasing order and reports every outcome in `summary.json` (`runs`, `stress_selection`). Trace files are kept for two seeds only:

- the **lowest-numbered seed that succeeds**, meaning it reaches `reference_end` (frame 630) without a 5 cm / 60 deg failure;
- the **lowest-numbered seed that fails during tracking**, meaning its first failure happens at `ref_step ≥ 0`, after the 1 s start hold.

Seeds that fail in the start hold are reported but never kept. The script deletes stale `stress_seed<N>.*` files of seeds that are no longer selected. For ftA 10000 the rule selects **seed 4** (success) and **seed 3** (tracking failure).

| seed | outcome | first failure: tick / t_s | frame | source s | reason | env ended by | median error (tracked) | pen / tip / mask ticks | servo delay |
|---|---|---|---|---|---|---|---|---|---|
| 1 | failed in hold | 17 / 0.34 s | 0 (hold) | 0.818 | position | (tail kept) | – | 17 / 29 / 6 | 60 ms |
| 2 | failed in hold | 48 / 0.96 s | 0 (hold) | 0.818 | position | unstable | – | 9 / 30 / 15 | 45 ms |
| **3** | **failed tracking (kept)** | 401 / 8.02 s | 352 | **6.102** | axis | unstable | 2.55 cm / 8.51 deg | 91 / 208 / 70 | 35 ms |
| **4** | **success (kept)** | – | – | – | – | reference_end | 2.10 cm / 6.95 deg | 160 / 420 / 122 | 30 ms |
| 5 | failed in hold | 17 / 0.34 s | 0 (hold) | 0.818 | axis | (tail kept) | – | 17 / 29 / 7 | 70 ms |
| 6 | failed tracking | 398 / 7.96 s | 349 | 6.067 | position | unstable | 1.98 cm / 6.55 deg | 96 / 283 / 55 | 30 ms |
| 7 | success | – | – | – | – | reference_end | 1.82 cm / 5.18 deg | 159 / 426 / 92 | 40 ms |
| 8 | success | – | – | – | – | reference_end | 1.98 cm / 6.49 deg | 167 / 409 / 105 | 60 ms |
| 9 | failed in hold | 19 / 0.38 s | 0 (hold) | 0.818 | axis | (tail kept) | – | 12 / 21 / 7 | 65 ms |
| 10 | failed tracking | 453 / 9.06 s | 404 | 6.945 | axis | unstable | 2.21 cm / 7.79 deg | 101 / 302 / 87 | 65 ms |

Totals: 3 successes, 4 hold failures and 3 tracking failures, all three tracking failures between source 6.07 and 6.95 s. Ten seeds are only an illustration; use the 2048-episode evaluation above for rates. Seeds 1–4 are the four episodes of `../videos/ftA10000_stress_seeds1-4_start0.8s.mp4`, which was recorded with the same seeds by `eval_20261203/record_stress.py` (internal, not shipped; provenance only). The outcomes match: the video's 1414 frames are exactly the four trace lengths (67 + 59 + 408 + 680) plus 50 result frames per episode, and episode 3 shows "FAILED (6.10 s)".

The stress config is the same as in the evaluation scripts `eval_20261203/eval_ckpts3.py --mode stress` and `eval_20261203/record_stress.py` (internal, not shipped; provenance only). `make_traces.py` sets it up itself, so those scripts are not needed to regenerate the traces:

- the registered task's training config with startup DR, observation noise, pen and fingertip pushes, action masking and reset noise;
- the disturbance curriculum at full strength (`total_env_steps=0`, `warmup_env_steps=-1`, checked == 1.0 after reset);
- `trajectory_sampling_mode=uniform`, `first_frame_hold_prob=1.0`, `first_frame_hold_s=(1.0, 1.0)`;
- the 5 cm / 60 deg failure terminations removed (failure is evaluated after each tick's physics, as `eval_ckpts3.py` does; internal, not shipped; provenance only). Other env terminations stay active. `unstable` ends the trace early when the physics explodes after the pen is lost;
- `num_envs=1`. A stress trace stops 1 s after its first failure, at `reference_end`, or when the env terminates.

## Load a trace

```python
import json, numpy as np, pandas as pd
d = np.load('nominal_seed7.npz')
meta = json.loads(str(d['meta']))        # timing, conventions, joint table, obs layout, camera/action params, episode DR constants
cols = json.loads(str(d['columns']))     # per key: shape, dtype, units, frame, description
pen_palm = d['pen_pos_palm']             # (T, 3), metres, right_palm_link frame
df = pd.read_csv('nominal_seed7.csv')    # flat subset of the columns, one row per tick
```

## Conventions

| Item | Convention |
|---|---|
| Quaternions | `(w, x, y, z)`, **scalar first**, Hamilton product, as in MuJoCo/mjlab and the lab `penspin_deploy.geometry`. `q_A_B` maps vectors from frame B into frame A, so `pen_quat_palm` = palm_from_pen and `pen_quat_w` = world_from_pen. **The sign is not canonical across files.** These traces store every quaternion with w ≥ 0. The demonstration and docs files keep the raw sign: 97 of the 631 reference frames have w < 0 there. A lab observer may publish either sign. **Compare rotations or shaft axes, never quaternion components.** The policy never sees a quaternion; it sees the axis points below. |
| World frame | MuJoCo world: z up, gravity (0, 0, −9.81) m/s², env origin at 0. |
| Palm frame | Body **`right_palm_link`** of the OrcaHand v1 MJCF. In simulation this is the fixed mocap root at `pos (3.58e-08, 3.04e-07, 0.49530) m`, `quat (0.428316, 0.556877, -0.547066, -0.455140)`. The lab perception defines its palm frame as this same body (wrist tag → `right_palm_link`, `perception/pen_perception/palm.py`). Fingers extend along palm **+Z**, the palm normal is **+Y** (the pen sits at y ≈ +7 cm), the index finger is on −X and the pinky on +X. |
| Gravity in the palm frame (training) | **(0.0383, −0.9750, 0.2188)** (unit direction, `meta['conventions']['gravity_in_palm_frame']`). Palm +Y is **12.8 deg** from vertical-up, and the fingers (palm +Z) point **12.6 deg** below horizontal. The policy only ever saw this orientation of gravity, so the real mount should match it. |
| Pen frame | Body `cube` of the aruco_pen250 asset. The origin is the **shaft midpoint** and **+X runs along the shaft toward A_top**. This is the same as the lab perception "policy frame" (`pen_pose.py`: tag frame +Z → policy frame +X via `POLICY_IN_TAG`). |
| Pen observation | The policy sees two shaft points only: `p± = pos + R·(±0.10, 0, 0)` in the palm frame. Each coordinate is mapped by `c → 0.15·tanh(c/0.15)` and stored **+X point first**: `[p+x, p+y, p+z, p−x, p−y, p−z]`. This matches `penspin_deploy.geometry.bounded_axis_points`. Roll about the shaft is not observed. **Swapping the pen ends is not symmetric.** A pen detected end-for-end (A_top and A_bottom swapped) swaps the two points, which reads as a 180 deg shaft error. |
| Units | SI (m, rad, rad/s, s, N, N·m), except columns whose names end in `_cm`, `_deg` or `_ticks`. |
| Joint order | Action and observation order: `right_finger1_joint1..4` (thumb mcp, abd, pip, dip), then for fingers 2–5 **joint2 (abd), joint1 (mcp), joint3 (pip)**. See the table below. |
| Lab joint names | One convention throughout: `thumb_mcp`, `index_pip`, … These are the names of `joint_mapping.json` / `profile.json` without their `right_` prefix (`thumb_mcp` = `right_thumb_mcp`). |

### Joint order and lab mapping

Lab joint names, servo IDs and the ticks→rad mapping come from the measured 2026-11-30 map in `profile.json` (`wuji_mjlab/tasks/pen_spin/data/sim2real_20261130/profile.json`; copy in this release: `../demonstration/reference/tasks/reorient/wuji-mjlab/src/wuji_mjlab/tasks/pen_spin/data/sim2real_20261130/profile.json`). It holds the same values as the lab's own `orcahand_sim2real_info_20261130/joint_mapping/joint_mapping.json` / `.csv` (lab measurement files, not part of this release). The mapping is `qpos_rad = rad_per_tick · ticks + offset_rad`. The command range is the lab usable range minus a 1 deg margin, and training clamps every target to it.

| # | training joint (action/obs order) | lab joint (`right_` + name in joint_mapping.json) | servo id | rad_per_tick | offset_rad | command range (deg) |
|---|---|---|---|---|---|---|
| 0 | `right_finger1_joint1` | thumb_mcp | 13 | -0.0018209 | 3.64715 | -30.9 .. 49.0 |
| 1 | `right_finger1_joint2` | thumb_abd | 14 | -0.0021892 | 5.62536 | -60.4 .. -1.1 |
| 2 | `right_finger1_joint3` | thumb_pip | 16 | -0.0019626 | 1.22515 | -44.5 .. 68.9 |
| 3 | `right_finger1_joint4` | thumb_dip | 15 | -0.0019540 | 7.06659 | -47.9 .. 78.2 |
| 4 | `right_finger2_joint2` | index_abd | 3 | 0.0021400 | -6.82986 | -53.5 .. 13.0 |
| 5 | `right_finger2_joint1` | index_mcp | 2 | -0.0019225 | 2.04625 | -9.2 .. 93.9 |
| 6 | `right_finger2_joint3` | index_pip | 1 | -0.0020873 | 5.77159 | -19.0 .. 104.7 |
| 7 | `right_finger3_joint2` | middle_abd | 4 | 0.0021760 | -1.01421 | -27.6 .. 35.9 |
| 8 | `right_finger3_joint1` | middle_mcp | 9 | -0.0019393 | 3.47196 | -19.0 .. 89.5 |
| 9 | `right_finger3_joint3` | middle_pip | 8 | -0.0020087 | 4.35981 | -19.0 .. 100.0 |
| 10 | `right_finger4_joint2` | ring_abd | 12 | -0.0017313 | -0.13436 | -16.9 .. 30.6 |
| 11 | `right_finger4_joint1` | ring_mcp | 10 | -0.0019775 | 7.91712 | -19.0 .. 86.1 |
| 12 | `right_finger4_joint3` | ring_pip | 11 | -0.0019491 | 4.78718 | -17.3 .. 102.2 |
| 13 | `right_finger5_joint2` | pinky_abd | 5 | 0.0022428 | -3.19397 | -5.9 .. 60.7 |
| 14 | `right_finger5_joint1` | pinky_mcp | 7 | -0.0019145 | 6.91884 | -19.0 .. 96.9 |
| 15 | `right_finger5_joint3` | pinky_pip | 6 | -0.0019780 | 2.28194 | -19.0 .. 107.0 |

The default joint position is 0 for every joint (absolute qpos), so the policy's `joint_pos` observation is the measured angle itself. The `encoder_bias` DR term is removed in this task, which the script asserts.

## Timing

| Quantity | Value |
|---|---|
| Control period | **20 ms** (50 Hz), one row per tick |
| Physics | 5 ms × 4 substeps per tick |
| Reference | 631 frames at 50 fps, **one frame per tick**: 12.62 s of frames, a 12.60 s span from the first frame to the last. The lab deploy advances it by wall clock, `frame = round(elapsed·50)`, which gives the same result when no tick overruns. |
| Start hold (play reset) | Frame 0 is observed on **ticks 0..49**. Ticks 0..48 have `ref_step` (motion `time_steps`) < 0: the HOLD, `hold = True`. **Tick 49** shows frame 0 with `ref_step = 0`, which is the deploy's first POLICY tick (t_s = 0.98 s). Frame k is shown at **tick 49 + k** (t_s = 0.98 + 0.02·k). 680 ticks in total. |
| Clip end | The last row has `ref_step = 630` (frame 630, tick 679). `reference_end` fires during that tick's step. |
| Source time | `source_s = source_frame/50 − 1.84` = seconds of the Wuji clip_002 after the 1.84 s trim (`source_frame` 92 = first frame of the v3n clip). Frame 0 is at **0.818 s** and frame 630 at **11.30 s**. `source_frame` is `source_frame_for_training` from `training/sim2real_20261130_v3/reports/v3n8_clip_002_preparation.npz` (copy in this release: `../overlay/tasks/pen_spin/training/sim2real_20261130_v3/reports/v3n8_clip_002_preparation.npz`); v3n8 frame i = v3n frame i + 64. The reference was retimed and plays slower than the source, so source time advances by **0.30–1.00 source frames per tick**. Use `source_s` only to compare with the "source t" printed on the eval videos or with `../demonstration/`. There is no lab recording of this motion. |

**Row semantics.** Row k is one policy tick:

- **State columns** (`qpos*`, `qvel*`, `pen_*`, `palm_*`, `ref_*`, `pos_err_cm`, `axis_err_deg`) are the simulator state at **t_s = 0.02·k**, the instant observation k is computed.
- **`obs_*`** columns are observation k.
- **`action_raw`, `residual`, `joint_target`** are what the policy commands at that tick.
- **`servo_ctrl`, push forces and `eval_*`** describe the 20 ms of physics that follow.

This matches a lab deploy log row: the pen sample is taken, `qpos`/`qvel` are read, the policy infers, and `target` is sent.

## Align a `penspin_deploy --log` with a trace

The deploy writes its `--log` file in `penspin_deploy/__main__.py` from `loop.Log` (branch `share-penspin-handoff-20261201`). It is an `.npz` with one row per HOLD/POLICY tick, every key float64:

- `t` (s, controller clock);
- `state` (2 = HOLD, 3 = POLICY, 4 = DONE, which is the last tick);
- `frame` (clip frame, 0 during HOLD);
- `qpos`, `qvel` (T×16, rad and rad/s, policy order);
- `pen_obs` (T×7, palm-frame `[x, y, z, qw, qx, qy, qz]`);
- `pen_age` (control ticks, float);
- `raw`, `target` (T×16);
- `compute_ms`;
- `pen_true` (T×7, NaN on the real hand);
- `abort_reason`, only when the run was stopped.

### Which logs can be aligned

**Only logs from a deploy bundle exported from task `OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR` are meaningful here**, that is, after item **M1** in `../docs/POLICY_IO.md` is fixed: apply `../overlay/`, then export the bundle from `../policy/model_10000.pt` with the v3n8 task and without the recipe override, so that its clip_002 is the 631-frame v3n8 clip. With any other bundle, for example the earlier `clip002_004_dr_scratch` with its 658-frame clip_002, the lab `frame` index points into a different motion, and a frame-by-frame comparison with these traces means nothing.

`align_lab_log.py` checks this before it aligns anything:

- **Clip (M1).** Every logged `frame` must lie in 0..630, and a completed run must end (DONE) on frame 630. Otherwise it prints `WARNING [clip, M1]: ...` and names the frame it found.
- **Start pose.** The median lab `qpos` over the first 5 HOLD ticks (0.1 s; `--hold-pose-ticks`) must be within 5 deg (`--hold-pose-tol-deg`) of reference frame 0 for every joint. Otherwise it prints `WARNING [start pose]: ...` with each joint over the tolerance and its offset. Such an offset means the hand was not at the v3n8 start pose when HOLD began: a different clip (M1), a different joint-angle convention or calibration (M3), or an ease to the first pose that did not finish. This check also covers a run that stops before frame 631, where the clip check cannot see a longer clip. The median over the whole HOLD is not a usable test, because the policy already moves the hand during the hold: in `nominal_seed7` the whole-HOLD median is up to 30 deg from frame 0, while the median of the first 5 ticks is within 0.15 deg.

If a check fails, the tool writes nothing and exits with status 3. `--force` aligns anyway and records the failures under `input_checks` in `PREFIX_summary.json`. Log frames outside 0..630 then get no sim row and no reference; they are never clipped onto the v3n8 clip.

**M2 does not block the alignment.** If the deploy still clamps targets to the bundle `ctrl_range_rad` (M2 in `../docs/POLICY_IO.md` not fixed), the input checks pass and the training-rule check (below) reports the clamp difference: `targets_outside_command_range` > 0 and a non-zero `target_lab_minus_training_rule_deg`, at most the width difference between the two ranges (1 deg for `hard_range_rad`, up to 19.1 deg for the MJCF ctrlrange). The synthetic test reproduces this case (3875 targets outside the command range, 1.0 deg). The rest of the comparison stays valid, but the lab policy then drives the hand into states the simulated policy never reached.

Example, with `<...>` as placeholders:

```bash
# lab run with a bundle exported from the v3n8 task (M1 fixed), logging every tick
python -m penspin_deploy <BUNDLE_V3N8> --clip clip_002 --hand real --pen camera --log <LOG_DIR>/spin_002_run1.npz
# from this rollouts/ folder: align it with the nominal trace and plot
python tools/align_lab_log.py <LOG_DIR>/spin_002_run1.npz --plot --out-prefix <OUT_DIR>/run1
```

### With the tool (recommended)

```bash
# from this rollouts/ folder; any python with numpy (the deploy venv works); --plot needs matplotlib
python tools/align_lab_log.py <LOG_DIR>/spin_002_YYYYmmdd_HHMMSS.npz                     # vs nominal_seed7.npz
python tools/align_lab_log.py LOG.npz --trace stress_seed4.npz --plot                     # vs a stress run
python tools/align_lab_log.py LOG.npz --hold-align end --out-prefix <OUT_DIR>/run1        # align the HOLD at its end
python tools/align_lab_log.py LOG.npz --hold-pose-tol-deg 8                               # looser start-pose check
python tools/align_lab_log.py LOG.npz --force                                             # align despite failed checks
```

**How it aligns.** By reference frame, never by wall clock:

- POLICY and DONE rows: lab `frame == f` ↔ trace row with `ref_step == f` (tick 49 + f).
- HOLD rows: counted from the HOLD start (default: lab HOLD tick j ↔ trace row j, j < 49) or, with `--hold-align end`, from the HOLD end (the last lab HOLD tick ↔ trace row 48). The lab hold length depends on when the operator presses Enter. The sim hold is exactly 49 ticks, so lab HOLD ticks beyond that are reported as unmatched. During fine-tuning the hold length was random, 0.5–3.0 s in 40 % of resets (`../policy/params/env.yaml`), so a lab hold of 0.5–3 s (ideally ≈ 1 s, as in eval) stays in distribution.
- The reference (pen pose, axis points, joints) comes by frame from `--ref-trace`. The default is `nominal_seed7.npz`, which covers all 631 frames, so lab ticks past the end of a failed `--trace` still get reference metrics.

**What it compares**, per lab tick and summarised separately for HOLD and POLICY. Medians, p95 and maxima go to `PREFIX_summary.json`; every tick goes to `PREFIX_aligned.csv` / `.npz`.

- **Pen observation.** It compares the lab `pen_obs` with the sim camera-model pose `cam_pose_palm` (what the sim policy saw) and with the reference of the frame:
  - palm-frame position difference (cm, and the median xyz offset in mm, which estimates a constant bias);
  - shaft-direction angle (deg);
  - the policy input itself, the bounded axis points, as the max abs difference in mm.

  Quaternion components are never compared. It also counts ticks whose shaft is reversed relative to the reference (> 120 deg, a likely A_top/A_bottom swap). With `pen_true` (twin logs), it adds obs-vs-true and true-vs-reference errors.
- **Pen age.** It compares the lab `pen_age` (ms: min, mean, p01..p99, max, share > 80 ms, share ≥ 150 ms) with the trace's `cam_age_ticks` (see the camera model below).
- **Joints.** Per joint, it reports lab `qpos` − trace `qpos_meas` (the median during HOLD estimates a calibration offset) and lab `qpos` − reference, plus the `qvel` RMS difference.
- **Raw actions and targets.** It reports lab − sim `raw` and lab − sim `target`, how often lab targets fall outside or on the profile command range, and how often the residual clip is hit. It also runs a **training-rule check**. This recomputes `ref + EMA_0.5(clip(0.5·raw, ±0.6))`, clamped to the command range, from the lab's own `raw` (EMA reset at HOLD entry), and compares it with the logged `target`. A non-zero difference means the deploy processes or clamps actions differently from training, for example when it clamps to the bundle `ctrl_range_rad` instead of `command_range_rad`.
- **Timing.** It reports the tick period distribution, ticks over 25 ms, skipped and repeated frames, extra ticks on the last frame, clip time against frame time, and `compute_ms`.
- **Lab tracking.** It reports the first POLICY tick where the observed pen is more than 5 cm or 60 deg from the reference (frame and source time), and the medians before it.

`--plot` writes `PREFIX_pen.png` (pen xyz, errors to the reference, axis-point difference, age histogram, per-joint offsets and target differences) and `PREFIX_joints.png` (16 joints: reference, sim, lab qpos, lab target, command range). The time axis is time from the first POLICY tick; the sim uses t_s − 0.98.

**Testing status.** `align_lab_log.py` has been tested **only on synthetic logs**; it has not seen a real lab log yet. `tools/test_align_lab_log.py` builds the logs in the deploy's exact format, using the deploy's own `Log` and `ActionMap` classes when given `--deploy-src`. It replays `nominal_seed7` on an emulated deploy wall clock (absolute deadlines, backlog dropped) and injects these deviations:

- a 1.5 s HOLD;
- a 45 ms stall that skips a frame;
- a 15 fps camera with 45 ms latency;
- a +3 mm pen bias;
- random quaternion signs;
- joint offsets thumb_mcp +2 deg and index_pip −1 deg;
- raw-action noise;
- a hard-range clamp.

The tool recovers each one: offsets exact to 0.01 deg, bias 3.2 mm, ages 47–107 ms with mean 77 ms, the skipped frame, 3875 targets outside the command range with a 1.0 deg rule difference, and zero difference with the correct clamp. Both synthetic logs pass the input checks (frames 0..630, start pose within 2.1 deg of frame 0). The test then edits copies of the first log, and the tool must refuse each one with exit status 3, write nothing, and align it with `--force`:

- frames stretched to 0..657, as from the old 658-frame clip_002 (also run as a subprocess, to check the real exit status);
- frames squeezed to 0..600, so that the run completes on frame 600 (a clip of the wrong length);
- thumb_pip +8 deg on every row, a hand that is not at the v3n8 start pose (it passes with `--hold-pose-tol-deg 10`);
- the unedited log with `--hold-pose-ticks 0` (whole HOLD), which fails because the policy moves the hand during the hold.

Run it with:

```bash
python -B tools/test_align_lab_log.py --deploy-src <TEAM_REPO>/tasks/pen_spin/deploy   # or without: local replica
```

Caveats for real logs:

- `pen_age` is a **lower bound** of the true age. `penspin_deploy` dates a frame after `cv2.read()` returns, so exposure, readout and USB/driver time are missing. It is also taken when the sample is read, before the joint read and inference.
- A twin run (`--hand twin`) uses `SimPenCamera`, which samples every tick with no 15 Hz hold. `--pen-model lag` logs `pen_age = 1` on every tick, so twin logs do not reproduce this policy's 15 Hz camera model.
- `--replay` logs have `raw = 0`.
- `--pen reference` logs have `pen_age = 0` and `pen_obs` = the reference.

### By hand

| Lab log field | Trace column | Notes |
|---|---|---|
| `frame` | `ref_frame` (`ref_step` when ≥ 0) | v3n8 clip only: the deploy bundle's clip_002 must be exported from the v3n8 reference (631 frames, M1). A frame above 630, or a DONE row on any frame other than 630, means it was not. |
| `state` 2 / 3 / 4 | `hold` True / False / last row | the `ref_step = 0` tick (tick 49) is the first POLICY tick |
| `t − t(first POLICY tick)` | `clip_time_s` = `t_s − 0.98` | wall clock; equals `0.02·frame` when no tick overruns |
| `qpos` (rad, policy order) | `qpos_meas` = `obs_joint_pos` (nominal) | stress: `obs_joint_pos` includes ±0.015 rad noise. `qpos_meas_ticks` gives the raw servo reading. |
| `qvel` (rad/s) | `qvel_meas` = `obs_joint_vel / 0.25` | training uses the exact MuJoCo velocity, not a finite difference |
| `pen_obs` (palm `[x,y,z,qw,qx,qy,qz]`) | `cam_pose_palm` | compare positions and shaft axes; the true pen is `pen_pos_palm` / `pen_quat_palm` |
| `pen_age` (control ticks, lower bound) | `cam_age_ticks` | see the camera model below |
| `raw` | `action_raw` | ONNX/actor output, before scale |
| `target` (rad) | `joint_target` | `joint_target_ticks` = servo ticks |
| `pen_true` (twin only) | `pen_pos_palm`, `pen_quat_palm` | |

## What the policy observes (127-D, raw, before its normaliser)

The layout was read from the observation manager at runtime and checked against the command and action buffers every tick:

| Slice | Term | Content |
|---|---|---|
| 0:16 | `motion` (joint_pos_ref) | reference joint angles of the current frame (rad) |
| 16:22 | `motion` (pen_axis_points_ref) | bounded reference pen axis points, palm frame |
| 22:73 | `motion` (link_pos_ref) | reference positions of 17 links in the palm frame (m), `meta['link_names']` |
| 73:89 | `joint_pos` | measured joint angles (rad) − default (0) |
| 89:105 | `joint_vel` | **0.25 ×** measured joint velocity (rad/s) |
| 105:111 | `object_pose` | camera-model pen axis points (bounded, palm frame) |
| 111:127 | `last_action` | previous `action_raw` (zeros after reset) |

This is the same layout as `penspin_deploy/control.py` (`[motion command (73) | q (16) | qdot*0.25 (16) | pen axis points (6) | last raw action (16)]`).

**Camera model** (`StereoCaptureCameraModel`) as it ran:

- **Capture:** at **15 Hz** (period 66.7 ms = 3.33 ticks) with a random phase. Between captures the last value is held.
- **Latency:** each capture reads the pen pose from **1 tick** (20 ms) earlier (`lag_ticks = 1`).
- **Resulting age:** the observed pen pose is **1, 2, 3 or 4 ticks old (20–80 ms, mean ≈ 44 ms)**, in the proportions 30 % / 30 % / 30 % / 10 %. The nominal trace has 204/204/203/68 ticks, plus age 0 once, at reset. `cam_age_ticks` records the age per tick.
- **Nominal:** no bias, noise or dropout.
- **Stress (training):** per-episode bias of ±8 mm per axis and up to ±0.05 rad (2.9 deg) of rotation; per-capture jitter of ±2 mm and ±0.015 rad (0.86 deg); dropout bursts (enter 0.03, continue 0.78, at most 40 ticks = 0.8 s). In the stress traces the age reaches 14 ticks (seed 3) and 16 ticks (seed 4).
- **Recorded in the traces:** `cam_meas_err_pos_m` / `cam_meas_err_rot_deg` (bias plus jitter only), `cam_total_err_pos_m` (also latency and hold), and `meta['episode_constants']['camera_bias_*']`.
- **Size of the effect, nominal:** latency plus hold alone put the observed pen 0.6 mm (median) and 2.7 mm (p95) away from the true current pen. Tick to tick, the simulated pen's shaft turns at up to ≈ 480 deg/s (p99 ≈ 240 deg/s). The reference itself turns at most 170 deg/s (`../demonstration/`).

**Latency budget on the real camera.** The derivation follows `../docs/POLICY_IO.md` section 2.4. Let D be the end-to-end latency from exposure until the pose is usable at a control tick. A free-running camera at f Hz, sampled by the 50 Hz loop, delivers ages spread over **D to D + 1000/f ms** (mean D + 500/f). The trained band is 20–80 ms with a mean of 44 ms. **At 15 Hz**, keeping the maximum ≤ 80 ms needs **D ≤ 13.3 ms**, and matching the 44 ms mean needs **D ≈ 10.7 ms**. In terms of extra latency L = D − 20 ms beyond the modelled 20 ms, that is L ≤ −6.7 ms: there is no room for any. Every extra 20 ms shifts the whole band by one tick. At 15 Hz the band (66.7 ms) is wider than the trained one (60 ms). **At 30 Hz**: D ≤ 46.7 ms for the maximum and D ≈ 27.3 ms for the mean. Example: D = 45 ms at 15 Hz gives 45–112 ms, mean ≈ 78 ms; this is the synthetic test case above. Measure D once end to end (blinking LED or clock test), because the logged `pen_age` is only a lower bound.

**Joint observation noise (stress only):** uniform ±0.015 rad on `joint_pos` and ±0.05 rad/s on the velocity before the 0.25 scale, recorded per tick as `obs_noise_joint_pos` / `obs_noise_joint_vel`. Stress also randomizes the encoder calibration per joint (`profile.json`):

- scale ±2 % (ring_abd ±3.3 %, ring_pip ±2.6 %);
- offset ±1.5 deg for most joints, up to ±2.2 deg for thumb_pip, ±3.1 deg for thumb_mcp and ±5.5 deg for thumb_dip.

`qpos` is the physical angle and `qpos_meas` is what the encoder reports. Both are in the trace, and the per-episode values are in `meta['episode_constants']`.

## What the policy commands

`target = ref_qpos[frame] + EMA_0.5(clip(0.5·raw, −0.6, 0.6))`, clamped to the profile **`command_range_rad`** (lab usable range minus 1 deg), **not** the MJCF ctrlrange. The EMA state is reset at reset. In stress, a masked joint keeps its previous target. The simulated servo then:

1. rounds to integer ticks, `round((target − offset_rad)/rad_per_tick)`, as in `joint_target_ticks`;
2. applies a **pure delay of 45 ms** nominal (30–70 ms in stress; 30 ms for seed 4, 35 ms for seed 3);
3. follows a trapezoid profile at 1900 ticks/s and 5000 ticks/s² (±15 % / ±20 % in stress), with a 3-tick deadband and 5-tick backlash.

`servo_ctrl` is the resulting MuJoCo setpoint at the end of each tick.

The policy uses large residuals: in nominal the median |residual| is 0.32 rad, and the ±0.6 clip of 0.5·raw is hit on 29 % of joint-ticks. Many targets **sit on the command limit**: 34 % of all joint-ticks in nominal. Per joint: ring_mcp 99.9 %, thumb_dip 97 %, index_pip 81 %, pinky_pip 73 %, ring_abd 73 %, middle_pip 37 %, index_abd 25 %, middle_mcp 23 %, ring_pip 21 % (`summary.json`, tolerance 1e-5 rad). **The reference itself sits on the clamp boundary for some joints**, for example index_pip at its lower bound on ~30 % of the 631 frames and ring_mcp at its upper bound on ~57 % (within 1e-6 rad, float32 rounding). It never goes beyond the clamp. The lab-side clamp and the joint calibration therefore directly decide what is commanded.

## Columns

### npz keys

All arrays have T rows, where T is the number of ticks. Units and frames are repeated in `columns` inside each npz.

| key | shape | units | frame | meaning |
|---|---|---|---|---|
| `step` | T | - | - | control step index k since reset; one row per policy tick (50 Hz) |
| `t_s` | T | s | - | k·0.02: time since reset when observation k was computed and action k issued |
| `ref_step` | T | ticks | - | motion command `time_steps` at tick k: −49..−1 during the start hold (ticks 0..48), then 0..630; reference frame = clamp(ref_step, 0, 630) |
| `ref_frame` | T | frame | - | reference frame used at tick k in the v3n8 clip (631 frames, 50 fps); the lab deploy log calls it `frame` |
| `ref_frame_v3n` | T | frame | - | the same frame indexed in the full v3n clip (ref_frame + 64) |
| `hold` | T | bool | - | ref_step < 0: the start hold of frame 0 (lab HOLD state) |
| `source_frame` | T | frame | - | frame of the Wuji clip_002 (50 Hz; float because of the retiming) that ref_frame was retargeted from; not a lab recording |
| `source_s` | T | s | - | source_frame/50 − 1.84: source seconds after the 1.84 s clip2 trim (0.818 … 11.30) |
| `source_raw_s` | T | s | - | source_frame/50: seconds since the first frame of the Wuji clip_002 (untrimmed) |
| `clip_time_s` | T | s | - | ref_frame·0.02: time along the retimed v3n8 reference (lab: elapsed since POLICY start) |
| `obs_raw` | T×127 | mixed | - | full policy observation as fed to the actor, before its empirical normaliser |
| `obs_motion` | T×73 | mixed | joint / palm | obs term `motion`: the next three keys concatenated |
| `obs_motion_joint_pos_ref` | T×16 | rad | joint | reference joint angles of ref_frame |
| `obs_motion_pen_axis_points_ref` | T×6 | m (tanh-bounded) | palm | reference pen axis points, `[p+xyz, p−xyz]`, 0.15·tanh(c/0.15) |
| `obs_motion_link_pos_ref` | T×17×3 | m | palm | reference positions of 17 hand links (`meta['link_names']`) |
| `obs_joint_pos` | T×16 | rad | joint | obs term `joint_pos`: measured joint angle (− default 0); stress adds ±0.015 rad noise |
| `obs_joint_vel` | T×16 | rad/s × 0.25 | joint | obs term `joint_vel`: 0.25 × (measured velocity + stress noise ±0.05 rad/s) |
| `obs_object_pose` | T×6 | m (tanh-bounded) | palm | obs term `object_pose`: camera-model axis points of `cam_pose_palm` |
| `obs_last_action` | T×16 | - | joint | obs term `last_action`: `action_raw` of the previous tick |
| `obs_true_pen_axis_points` | T×6 | m (tanh-bounded) | palm | not a policy input: the same 6 values from the true current pen pose |
| `cam_new_capture` | T | bool | - | the 15 Hz camera model took a new capture at this tick |
| `cam_capture_age_ticks` | T | ticks | - | age of the frame used by the latest capture when it was taken (lag 1, plus dropout hold in stress) |
| `cam_age_ticks` | T | ticks | - | age of the pen pose in the observation at tick k (×20 ms); compare lab `pen_age` (a lower bound) |
| `cam_pose_palm` | T×7 | m, quat wxyz | palm | pen pose `[x,y,z,qw,qx,qy,qz]` the camera model measured for the frame on hand; compare lab `pen_obs` |
| `cam_dropout` | T | bool | - | stress: the camera model is in a dropout burst |
| `cam_meas_err_pos_m` | T×3 | m | palm | `cam_pose_palm` minus the true pen position at the tick the frame was taken (bias + jitter) |
| `cam_meas_err_rot_deg` | T | deg | - | rotation between `cam_pose_palm` and the true pen orientation at that tick |
| `cam_total_err_pos_m` | T×3 | m | palm | `cam_pose_palm` minus the true current pen position (bias + jitter + latency + hold) |
| `obs_noise_joint_pos` | T×16 | rad | joint | noise in `obs_joint_pos` (0 in nominal) |
| `obs_noise_joint_vel` | T×16 | rad/s | joint | noise in the velocity before the 0.25 scale (0 in nominal) |
| `qpos` | T×16 | rad | joint | true MuJoCo joint angle |
| `qpos_meas` | T×16 | rad | joint | angle as the encoders report it through the nominal tick→rad mapping (= `qpos` in nominal) |
| `qpos_meas_ticks` | T×16 | ticks (float) | joint | (qpos_meas − offset_rad)/rad_per_tick: the raw servo reading this corresponds to |
| `qvel` | T×16 | rad/s | joint | true MuJoCo joint velocity |
| `qvel_meas` | T×16 | rad/s | joint | qvel / calibration scale (the policy's velocity before noise and scale) |
| `palm_pos_w`, `palm_quat_w` | T×3, T×4 | m, quat wxyz | world | `right_palm_link` pose (constant: fixed mount) |
| `pen_pos_w`, `pen_quat_w` | T×3, T×4 | m, quat wxyz | world | pen pose (shaft midpoint, +X toward A_top) |
| `pen_pos_palm`, `pen_quat_palm` | T×3, T×4 | m, quat wxyz | palm | pen pose in the palm frame (what the camera model measures) |
| `pen_axis_palm` | T×3 | unit | palm | pen shaft direction (+X, toward A_top) |
| `ref_pen_pos_palm`, `ref_pen_quat_palm`, `ref_pen_axis_palm` | T×3, T×4, T×3 | m, quat wxyz, unit | palm | reference pen pose and shaft direction of ref_frame |
| `ref_pen_pos_w`, `ref_pen_quat_w` | T×3, T×4 | m, quat wxyz | world | reference pen pose mapped through the fixed palm mount |
| `ref_joint_pos` | T×16 | rad | joint | reference joint angles (the residual is added to these) |
| `pos_err_cm` | T | cm | palm | norm(pen_pos_palm − ref_pen_pos_palm) at tick k (the lab `score()` definition) |
| `axis_err_deg` | T | deg | palm | angle between `pen_axis_palm` and `ref_pen_axis_palm` at tick k |
| `rot_err_deg` | T | deg | palm | full rotation error including the uncontrolled roll about the shaft (informational; large values are normal) |
| `eval_pos_err_cm`, `eval_axis_err_deg` | T | cm, deg | palm | the metrics of `eval_ckpts3.py` (internal, not shipped; provenance only): right after the tick's 20 ms of physics, against the frame shown in that tick (kinematics one 5 ms substep stale, as in training) |
| `eval_fail` | T | bool | - | eval_pos_err_cm > 5 or eval_axis_err_deg ≥ 60 (the training failure terminations) |
| `action_raw` | T×16 | - | joint | policy output (deterministic mean), before scale (lab `raw`) |
| `residual` | T×16 | rad | joint | EMA_0.5(clip(0.5·raw, ±0.6)) |
| `joint_target` | T×16 | rad | joint | target sent to the servos = ref + residual, clamped to the command range (lab `target`) |
| `joint_target_ticks` | T×16 | ticks (int) | joint | quantized target, as the simulated servo uses it |
| `action_mask` | T×16 | bool | joint | stress: joint frozen at its previous target |
| `servo_ctrl` | T×16 | rad | joint | simulated servo setpoint at the end of the tick (after delay, speed/acceleration limits, deadband, backlash, calibration) |
| `pen_push_force_w`, `pen_push_torque_w` | T×3 | N, N·m | world | external wrench on the pen during this tick's physics (stress) |
| `pen_push_active` | T | bool | - | pen push active during this tick |
| `tip_push_force_w` | T×5×3 | N | world | external force on each distal link (`meta['distal_links']`: thumb link4, fingers 2–5 link3) |
| `tip_push_active`, `tip_push_count` | T×5, T | bool, count | - | fingertip pushes active during this tick |

Also stored: `columns` (JSON per key) and `meta` (JSON). `meta` contains:

- the run summary;
- the checkpoint name, iteration and sha256, `policy_label`, and `checkpoint_run`, the training-run directory `carc_checkpoints/runpod/2026-12-03_10-32-53_ftA` (internal, not shipped; provenance only);
- the reference name and description;
- timing, conventions (including the gravity vector and the quaternion-sign note), `observation_layout`, `motion_layout`, `link_names`, `distal_links`;
- action and camera parameters and failure thresholds;
- `joints` (the table above);
- `episode_constants`, which holds the DR draw of the episode: pen length, diameter and mass; servo delay, calibration, speed and acceleration limits and backlash; and the camera bias.

### CSV columns (138)

- `step, t_s, ref_step, ref_frame, hold, source_s, clip_time_s`
- Pen and reference poses, one column per component: `<key>_x/_y/_z` for vectors and `<key>_w/_x/_y/_z` for quaternions. Keys: `pen_pos_w`, `pen_quat_w`, `pen_pos_palm`, `pen_quat_palm`, `pen_axis_palm`, `ref_pen_pos_palm`, `ref_pen_quat_palm`, `ref_pen_axis_palm`, `ref_pen_pos_w`, `ref_pen_quat_w`.
- `cam_pose_palm_x/_y/_z/_qw/_qx/_qy/_qz, cam_new_capture, cam_age_ticks`
- `pos_err_cm, axis_err_deg, rot_err_deg, eval_pos_err_cm, eval_axis_err_deg, eval_fail, pen_push_active, tip_push_count`
- Joint columns, 16 each, named `<quantity>_<unit>.<training_joint>.<lab_joint>`, for example `joint_target_rad.right_finger2_joint3.index_pip`. Quantities: `qpos_meas_rad`, `qvel_meas_rad_s`, `ref_joint_pos_rad`, `joint_target_rad`, `action_raw_1`.

Booleans are written as 0/1. Every other value is in the units above, with 7 significant digits.

### summary.json

- `policy`: the label, checkpoint and sha256, and `checkpoint_run` (internal, not shipped; provenance only).
- `trace_files`: the files that were written.
- `stress_selection`: the scanned seeds, the rule, the selected seeds and the outcome per seed.
- `definitions`: how each field is defined.
- `runs`: one entry per run.

`outcome` is one of `success`, `failed_in_hold` (first failure at `ref_step < 0`), `failed_tracking` (first failure at `ref_step ≥ 0`) or `ended:<terms>`. **Tracking median** (`median_eval_pos_err_cm_tracked` / `median_eval_axis_err_deg_tracked`) is the median of `eval_pos_err_cm` / `eval_axis_err_deg` over the POLICY ticks (`ref_step ≥ 0`) before the first 5 cm / 60 deg failure. That means right after each tick's physics, against the frame shown in that tick; for a success, all 631 ticks 49..679. `../docs/` uses the same definition for its nominal 1.88 cm / 5.59 deg.

## Mismatches and risks against the lab deployment guide

These come from comparing the traces with `tasks/pen_spin/deploy` and `perception` on branch `share-penspin-handoff-20261201`.

1. **Joint angle convention.** `penspin_deploy/joint_map.py` converts orca_core degrees with `offset = MJCF qpos0` and sign +1. Its own note says this "still has to be confirmed on the hand". This policy was trained on the **2026-11-30 measured mapping**, `qpos_rad = rad_per_tick·ticks + offset_rad` (table above). The two conventions must give the same radians. To check, compare the lab `qpos` at the start pose with `qpos_meas` at frame 0, or compare raw ticks with `qpos_meas_ticks`. `align_lab_log.py` reports the per-joint HOLD offset. The sim2real notes warn that saved "neutral" ticks are *not* q = 0: pinky_abd ≈ 32 deg, middle_pip ≈ 39 deg, thumb_abd ≈ −52 deg.
2. **Target clamp.** `ActionMap.clamp` clips to the bundle `ctrl_range_rad`. Training clips to the profile **`command_range_rad`** (lab usable range minus 1 deg), and in this task the MJCF ctrlrange is the hard range. A third of the targets sit on a limit, and the reference itself sits on the boundary for some joints. So the bundle must carry `command_range_rad`; otherwise targets go up to 1 deg past anything the policy ever sent. `align_lab_log.py` flags this through its training-rule check.
3. **Joint velocity.** Training observes the exact MuJoCo velocity, plus ±0.05 rad/s uniform noise in stress, and **no encoder quantization**. The deploy computes a finite difference at 50 Hz through a 100 Hz low-pass (almost a pass-through). One encoder tick (0.0017–0.0022 rad) per 20 ms is ≈ 0.1 rad/s, about twice the trained noise bound. In nominal, |velocity| has a median of 0.12 rad/s and a p99 of 2.2 rad/s. Compare lab `qvel` with `qvel_meas` during the hold, where the trace is near zero.
4. **Pen pose age.** Training sees a pose 20–80 ms old (15 Hz, 1-tick lag, mean ≈ 44 ms; in stress, dropouts up to 0.8 s). The deploy aborts at 150 ms (`--pen-timeout-ms`, 7.5 ticks). The real end-to-end latency is not measured yet (`profile.json`: "end-to-end latency has not been measured"). The logged `pen_age` is a **lower bound** (timestamp after `cv2.read()`), so measure D separately (see the latency budget above). At 15 Hz only D ≤ 13.3 ms keeps every age within the trained band; at 30 Hz, D ≤ 46.7 ms. An age consistently above 4 ticks (80 ms) means more latency than the policy was trained for.
5. **Pen frame.** The observer publishes palm-frame `[x, y, z, qw, qx, qy, qz]` with the origin at the shaft midpoint and +X toward A_top, the same as `cam_pose_palm`. Check three things:
   - A_top and A_bottom are not swapped (a 180 deg shaft error; the ends are not symmetric).
   - The wrist-tag `pos_in_palm` / `quat_in_palm` really express `right_palm_link`.
   - Any position offset is small: it shows up directly in `obs_object_pose`, and stress training covered a constant bias of only ±8 mm and 2.9 deg.
6. **Mount orientation.** Gravity in the training palm frame is (0.0383, −0.9750, 0.2188): palm +Y is 12.8 deg from vertical-up and the fingers point 12.6 deg below horizontal. The deploy README says "palm facing up" and `--wrist-deg 0`. Measure the real tilt and compare.
7. **Clip.** The lab `frame` index lines up with these traces only if the deploy bundle's clip_002 is the **v3n8 reference (Wuji clip_002 retargeted)**: 631 frames, starting at source 0.818 s. The earlier bundle `clip002_004_dr_scratch` uses a different, 658-frame clip_002, with a different trim and timing. `align_lab_log.py` refuses a log whose frames go past 630, whose run completes on another frame, or whose HOLD does not start at the v3n8 start pose (see [Which logs can be aligned](#which-logs-can-be-aligned)).
8. **Start hold.** Training and eval hold frame 0 for 1.0 s; fine-tuning used 0.5–3.0 s holds. At HOLD entry the deploy resets the EMA, the velocity estimate and the last action, which matches the training reset. The HOLD → POLICY handover, with frame 0 on the first POLICY tick, matches `ref_step = 0` (tick 49).
9. **Matches (checked):** observation layout and widths (73/16/16/6/16); `last_action` = previous raw output; action scale 0.5, clip ±0.6, EMA α 0.5; pen axis-point mapping (radius 0.10 m, tanh scale 0.15 m, +X point first); palm frame = `right_palm_link`; quaternion order wxyz; 20 ms control period.

## How the traces were checked

`make_traces.py` asserts the following on every tick:

- the 127-D observation splits exactly into the observation manager's terms;
- `motion` equals the command's joint reference, bounded axis points and link positions;
- `last_action` equals the previous `action_raw`;
- recomputing the bounded axis points from `cam_pose_palm` reproduces `obs_object_pose` (≤ 1e-5);
- the palm stays at the fixed mount;
- the recorded termination-time reference step matches the tick;
- after the run, the applied push wrenches agree with the event terms' flags (`_phase_active`, `_active`, as `record_stress.py` reads them; internal, not shipped; provenance only);
- the checkpoint sha256 is recorded and compared with the released one; only a match is labelled "ftA 10000" in the plots and `meta['policy_label']`.

`tools/verify_traces.py` re-checks all three traces independently in numpy (`ALL OK`). Its checks and residuals:

- palm-frame poses from world poses: ≤ 1e-7 m, ≤ 3e-5 deg;
- world reference poses from palm poses;
- shaft axes and `pos_err_cm` (≤ 1e-6 cm);
- `axis_err_deg` (≤ 0.02 deg: the simulator computes it with a float32 arccos);
- the observation concatenation and layout, all three bounded-axis-point terms (≤ 2e-8), `last_action`, and the joint observation noise terms;
- the EMA residual recursion and the clamped target (≤ 7e-8 rad);
- `ref_step = step − 49`, `ref_frame`, `hold`, `source_s = source_frame/50 − 1.84`, `qpos_meas_ticks`;
- the CSV export against the npz.

Determinism: the three kept traces came out bit-identical in three generations. Two were complete scans; the third ran only stress seeds 4 and 3 and nominal seed 7, in that order and without the scan.

`../docs/golden_trace_play.npz`, written separately by `../docs/tools/dump_io.py` for the same checkpoint, matches `nominal_seed7.npz` bit for bit. That covers observations, raw actions, EMA residuals, targets, servo ctrl, joint angles and velocities, camera ages, ref steps and eval errors; it was checked on 2026-12-03.

## Regenerate

The commands below run from the root of the internal working layout `<HANDOFF>`, which holds this folder under `release/` next to `orcahand_training_workspace/`. That workspace is the team training workspace (`training_workspace.tar.gz` of `handoff_20261201`) with `../overlay/` applied, as `../README.md` describes. Default paths are resolved relative to `tools/make_traces.py`. In the team repository, or any other layout, pass `--wuji-root` and `--reports` explicitly. This needs the handoff venv with mjlab 1.6, rsl_rl 5.4.2, torch, mujoco and matplotlib. It runs on CPU and takes about 2 minutes for the nominal run plus the 10-seed scan.

```bash
python release/policy_ftA10000_20261203/rollouts/tools/make_traces.py
# options:
#   --ckpt PATH            default ../policy/model_10000.pt (byte-identical to the training-run file
#                          carc_checkpoints/runpod/2026-12-03_10-32-53_ftA/model_10000.pt, sha256 3c7d7c4b...;
#                          internal, not shipped; provenance only)
#   --runs nominal:7       explicit mode:seed runs, always written
#   --stress-scan 1-10     stress seeds to scan ("A-B", "A,B,C" or "none"); keeps the lowest success and the lowest
#                          tracking failure and deletes stale stress_seed<N>.* files
#   --wuji-root PATH       default <HANDOFF>/orcahand_training_workspace/tasks/reorient/wuji-mjlab
#   --reports PATH         default <HANDOFF>/orcahand_training_workspace/tasks/pen_spin/training/sim2real_20261130_v3/reports
#   --out DIR  --tail-s 1.0  --no-plots
python release/policy_ftA10000_20261203/rollouts/tools/verify_traces.py
```

The published files were generated with `--ckpt carc_checkpoints/runpod/2026-12-03_10-32-53_ftA/model_10000.pt` (internal, not shipped; provenance only), which has the same sha256 as the release copy `../policy/model_10000.pt`, so the default `--ckpt` reproduces them. `MPLCONFIGDIR` and `WARP_CACHE_PATH` default to subfolders of the system temp directory. Outside the handoff layout, pass `--wuji-root` and `--reports`; they are needed for the task registration, the v3n8 data and the source-frame tables. A different checkpoint is labelled "NOT the released ftA 10000" in the plots and the meta.

## History

An earlier version of this folder was made for an internal ftA 9500 build (never published). It contained `stress_seed3` (success) and `stress_seed2` (failure at source 5.68 s), picked by hand to match that build's stress video. For ftA 10000 the stress traces are selected by the rule above. Seed outcomes differ between checkpoints, so `stress_seed2` was removed and `stress_seed3` is now the tracking failure.
