# Pen-spin policy ftA 10000 — 2026-12-03

[中文说明](README.zh-CN.md)

This is the current best OrcaHand v1 pen-spinning policy, packaged so the team can check **whether the lab's current perception and joint readings match what the policy observes and expects** before any hardware run. It covers frames, units, quaternion and axis conventions, update rate, latency, joint order and timing.

Status: the policy has been evaluated in **simulation only**. It has not run on the real hand. The team's deploy tooling on `share-penspin-handoff-20261201` needs the changes listed under [Before a hardware run](#before-a-hardware-run) before it can run this policy.

## The policy

| | |
|---|---|
| Checkpoint | [`policy/model_10000.pt`](policy/model_10000.pt), run `2026-12-03_10-32-53_ftA`, iteration 10000, sha256 `3c7d7c4bbecdd21e93290f3510800684c30964e917c884420fe4d1709ac216dd` |
| Exports | TorchScript, ONNX (opset 13, `obs[1,127] → actions[1,16]`, same convention as the team's `export_bundle.py`) and plain numpy. Each was checked against the original policy; see [`policy/`](policy/README.md). |
| Task | `OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR` (mjlab 1.6, rsl_rl 5.4.2 PPO, residual on top of the reference joint targets) |
| Training | v3n, iterations 0–7500, trained from scratch on clip2 starting at its first frame. Then "ftA", iterations 7500–10000: fine-tuned on the same clip starting at source 0.8 s, with start-hold probability 0.4 and 4096 envs. (0.8 s is the requested start; the nearest v3n frame, 64, is at 0.818 s.) The task code, rewards, domain randomization, measured servo model and 15 Hz camera model are unchanged from the team handoff. |
| Reference it tracks | **the v3n8 reference (Wuji clip_002 retargeted)**. Source: the Wuji official pen-spin dataset, clip `02_continuous_single_axis/clip_002` (MediaPipe hand landmarks plus pen pose, 658 frames at 50 Hz). It was retargeted to OrcaHand v1 and refitted to the joint ranges measured on the lab hand on 2026-11-30. V3 "v3n" variant: trimmed at 1.84 s and retimed ×1.228 to the measured servo speed and acceleration budget. It was then sliced at source 0.818 s, giving 631 frames. "20261130" is the date of the hardware measurements; **the lab did not record this motion**. Full provenance: [`demonstration/`](demonstration/README.md). |

### Why this checkpoint (simulation, clip started at source 0.8 s)

| Test | ftA 10000 | v3n 7500 (before fine-tuning) |
|---|---|---|
| Nominal (play config: nominal servo, no randomization, noiseless 15 Hz camera) | completes the clip; median pen error 1.88 cm / 5.6° | completes the clip |
| Randomization only (training physics randomization and observation noise; no pushes, action masking or reset noise), 1024 episodes | **89.6 % ± 1.9** success; start-hold failures 0.1 % | 78.1 % |
| Stress (the above plus full-strength pen pushes, fingertip pushes, action masking and reset noise), 2048 episodes | **47.0 %** [44.9, 49.2] success | 38.7 % |

- Success means reaching the end of the reference without the pen centre leaving 5 cm or the shaft axis leaving 60° in the palm frame, after a 1 s start hold.
- ftA 10000 is tied for best on the stress test with ftA 9000 and ft0 8500, within noise, and in the best group without pushes. It had the fewest start-hold failures under stress (34.4 %), and 0.1 % without pushes. It also comes before a small training instability at iteration 10147.
- Per-checkpoint tables for all fine-tuning runs are in [`eval/`](eval/README.md).

Where it fails:
- Under stress, about 35 % of episodes lose the pen during the 1 s start hold. These failures are driven by the pushes; without pushes the rate is 0.1 %.
- Most other failures fall at source 5.75–7.0 s, during a fast shaft rotation, and are mostly shaft-axis errors.

Videos: [`videos/ftA10000_nominal_start0.8s.mp4`](videos/ftA10000_nominal_start0.8s.mp4) (its very last frame shows the automatic reset to the start pose, not the end of the clip), and [`videos/ftA10000_stress_seeds1-4_start0.8s.mp4`](videos/ftA10000_stress_seeds1-4_start0.8s.mp4). The stress video shows four consecutive, unselected stress episodes: start-hold failure, start-hold failure, failure at 6.10 s, success.

## Contents

| Folder | What it is for |
|---|---|
| [`docs/`](docs/README.md) | **Start here.** [`POLICY_IO.md`](docs/POLICY_IO.md) is the exact input/output spec, verified against the running environment: the 127-D observation, the 16-D action and how it becomes joint targets, frames, units, joint order, timing, camera model and latency budget. It also compares each item with the team deploy guide, and gives a step-by-step perception check (section 8). Also here: `policy_io.json` (machine-readable), `golden_trace_play.npz` (one nominal episode with every intermediate value), `reference_command_v3n8_clip_002.npz`, and a numpy-only reference observation builder (`tools/obs_builder_reference.py`). |
| [`policy/`](policy/README.md) | The checkpoint and its run parameters; TorchScript, ONNX and numpy exports with test vectors; the export verification; an input-sensitivity table. |
| [`rollouts/`](rollouts/README.md) | Per-tick simulation traces (50 Hz): one nominal episode, plus one stress success and one stress failure, chosen by a stated rule from seeds 1–10. Each has every observation term, the action, targets, joints, and the pen pose in world and palm frames, with CSV, NPZ and plots. [`tools/align_lab_log.py`](rollouts/tools/align_lab_log.py) aligns a `penspin_deploy --log` file with a trace and compares the pen observation, pen age, joints, raw actions and targets. |
| [`demonstration/`](demonstration/README.md) | The reference the policy tracks. It has a flat per-frame CSV/NPZ (joint targets, pen pose in world and palm frames, source time), every intermediate stage from the original Wuji clip onward, and the time mapping. |
| [`overlay/`](overlay/README.md) | 14 files that let the team training workspace (`share-penspin-handoff-20261201`) build `OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR`. Includes `apply_overlay.sh` and a smoke test. Tested end to end: the patched team workspace reproduces this release's traces bit for bit. |
| [`eval/`](eval/README.md) | Large-sample evaluation summaries for all fine-tuning checkpoints. |
| [`videos/`](videos/) | Nominal and stress videos of ftA 10000. |

## Checking the lab perception: where to start

1. **Read the spec.** Read [`docs/POLICY_IO.md`](docs/POLICY_IO.md) sections 0–2 for what perception must deliver, then section 8 for the step-by-step check.
2. **Compare the start pose.**
   - Put the hand at v3n8 reference frame 0: command row 0 of the `ticks_*` columns of [`demonstration/demonstration_v3n8.csv`](demonstration/demonstration_v3n8.csv), or `docs/policy_io.json → start_pose.reference_qpos_frame0_rad` mapped through `joint_mapping.json`. **Do not use the start (EASE) pose of the existing `clip002_004_dr_scratch` bundle**: its frame 0 differs from v3n8 frame 0 by up to 38° (middle_pip; thumb_abd 35.5°).
   - Put the pen in the start grasp and compare the perceived pen pose in the palm frame with the `pen_palm_*` columns of that CSV row (or `start_pose` in `policy_io.json`). Compare the shaft axis or the rotation, never the quaternion components (their sign differs between files).
   - Pass criterion: centre within 1–2 cm; A_top direction ≈ (0.912, −0.065, 0.405) in the palm frame, and never reversed. The result depends on the palm-frame calibration (M6).
3. **Compare a logged run.** Only logs from a bundle exported from `OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR` (after M1) are meaningful; a log from the existing bundle tracks a different clip. If M2 is not fixed, the tool's training-rule check will report the clamp difference. Align the log against `rollouts/nominal_seed7.npz`:
   ```bash
   python -B rollouts/tools/align_lab_log.py <spin_log>.npz --plot --out-prefix <dir>/run1
   ```
   The tool compares, frame by frame, the pen observation, pen age, joint positions, raw actions and targets against what the policy saw in simulation, and refuses logs whose frames or start pose do not match the v3n8 reference (`--force` overrides). It has been tested only on synthetic logs in the deploy's exact format.
4. **Check the parts the simulation cannot tell you.** These are the end-to-end camera latency, the palm-frame calibration chain, the hand's tilt relative to gravity, and the joint-angle convention. They are listed below.

## Conventions at a glance

All of these were verified against the running code; details are in `docs/POLICY_IO.md`.

- **Control and reference timing.**
  - Control runs at 50 Hz (0.02 s = 4 × 0.005 s physics).
  - The reference has 631 frames at 50 fps, one frame per tick: 12.62 s of frames, a 12.60 s span.
  - On reset, frame 0 is observed on ticks 0–49. Ticks 0–48 are the start hold (HOLD); tick 49 is frame 0, the deploy's first POLICY tick. Frame k is at tick 49 + k, for 680 ticks in total.
  - Source time after the 1.84 s trim = source_frame/50 − 1.84. It is 0.818 s at frame 0 and 11.30 s at frame 630, advancing 0.30–1.00 source frames per tick.
- **Observation.** 127 float32 values, raw (the normalizer is inside the network):
  - `motion` [0:73]: reference only.
  - `joint_pos` [73:89]: absolute MuJoCo qpos, `qpos = rad_per_tick·ticks + offset_rad` from the lab `joint_mapping.json`.
  - `joint_vel` [89:105]: × 0.25.
  - `object_pose` [105:111]: the pen, from perception.
  - `last_action` [111:127]: the previous raw output.
- **Pen observation.**
  - It is two points ±0.10 m along the pen +X axis (toward the A_top head) from the shaft midpoint, in the `right_palm_link` frame. Each coordinate is mapped by 0.15·tanh(c/0.15), with the +X point first.
  - Roll about the shaft is not observed. **Swapping the pen's ends is not symmetric**; it is a 180° error.
- **Camera model in training.**
  - It is 15 Hz sample-and-hold plus a 1-tick lag, so the observed pose is 20–80 ms old (mean 44 ms).
  - Training adds a per-episode bias (±8 mm, ±0.05 rad), per-capture jitter (±2 mm, ±0.015 rad) and dropouts.
  - Measured end to end at 15 Hz, the latency from exposure to the control tick must be ≤ 13.3 ms to stay inside the trained ages; at 30 Hz, ≤ 46.7 ms. The deploy's logged `pen_age` is a lower bound of the true age.
- **Action.**
  - `target = reference_qpos[frame] + EMA_0.5(clip(0.5·raw, ±0.6))`, clamped to the profile `command_range_rad` (lab usable range minus 1°), **not** the MJCF ctrlrange.
  - The clamp is active on every nominal tick.
- **Joint order** (actions and joint observations):
  - `right_finger1_joint1..4` (thumb mcp, abd, pip, dip), then for fingers 2–5 `joint2` (abd), `joint1` (mcp), `joint3` (pip).
  - Servo IDs in that order: 13, 14, 16, 15, 3, 2, 1, 4, 9, 8, 12, 10, 11, 5, 7, 6.
- **Frames and quaternions.**
  - Quaternions are (w, x, y, z), scalar first, Hamilton. The sign is not canonical across files.
  - The palm frame is the MuJoCo body `right_palm_link`: +X from the thumb/index side toward the pinky, +Y out of the palm (the side the fingers curl toward), +Z toward the fingertips (`docs/POLICY_IO.md` section 1.2). In training, gravity in the palm frame is (0.0383, −0.9750, 0.2188): palm +Y is 12.8° from vertical-up, and the fingers (palm +Z) point 12.6° below horizontal.
  - The team's pen tag frame (`pen_tags.json`) has +Z toward A_top; the policy's pen frame has +X toward A_top. The deploy's `POLICY_IN_TAG` converts between them.
- **Joint map.** `joint_mapping.json` is in the team training workspace at `orcahand_training_workspace/tasks/pen_spin/orcahand_sim2real_info_20261130/joint_mapping/joint_mapping.json`. The same coefficients are in `docs/policy_io.json → joints[].lab_rad_per_tick / lab_offset_rad`.

## Before a hardware run

The comparison with the team deploy guide (`docs/POLICY_IO.md` section 7) found these gaps. None is fixed in this release; they are for the team to decide.

| ID | Severity | Gap |
|---|---|---|
| M1 | high | **Bundle and clip.** `deploy/export_bundle.py` forces the old recipe (`orcahand_v1_continuous_single_axis__clip_00X.json`, task `…Continuous002004_DR`). The existing bundle `clip002_004_dr_scratch` uses a different, 658-frame clip_002. This policy needs a bundle exported from the v3n8 task, after applying `overlay/`, without the recipe override. |
| M2 | high | **Target clamp.** The deploy clamps to the MJCF ctrlrange, which is wider than the training clamp by up to 19.1° (thumb_mcp lower) and 15.6° (ring_abd upper). This policy was trained with `command_range_rad`, and the clamp binds on about a third of joint-ticks. |
| M3 | high | **Joint angle convention.** The deploy converts through orca_core degrees plus the MJCF qpos0 offset; its own docs say this is unconfirmed on the hand. The policy was trained on `joint_mapping.json`. The two need to be checked to agree within about 1°. |
| M4 | medium | **Hand orientation.** Training has the fingers 12.6° below horizontal. The deploy guide's `--wrist-deg 0` and the lab's "palm up, flat" measurement say nothing about gravity. |
| M5 | medium | **Pen latency.** It has never been measured end to end. The logged `pen_age` excludes exposure, USB and driver time. |
| M6 | medium | **Palm-frame calibration chain.** `wrist_tag.yaml` is still a placeholder. The guide uses AprilTag 0, while the lab uses tag 320 plus a wrist-hinge model. The error must be well inside ±8 mm / 0.05 rad (2.9°). |
| M7–M12 | medium/low | Hold length (training held frame 0 for 0.5–3 s), start tolerance, joint-velocity estimate, actuator delay, contract camera fields, and frame index under wall-clock skips. See section 7. |

## Rebuilding the task from the team repo

Run this in a scratch directory outside the git checkout. `<repo>` is your clone of this same repository (back2-thebasic/Orcahand-Safe-Assembly); `<release>` is this folder.

```bash
git -C <repo> fetch origin
git -C <repo> show origin/share-penspin-handoff-20261201:tasks/pen_spin/training/handoff_20261201/training_workspace.tar.gz > training_workspace.tar.gz
tar -xzf training_workspace.tar.gz
bash <release>/overlay/apply_overlay.sh orcahand_training_workspace
python -B <release>/overlay/smoke_test.py --workspace orcahand_training_workspace
```

Use the Python environment the team handoff describes (Python 3.11, torch 2.7.1, mjlab 1.6.0, mujoco 3.11.0, warp-lang 1.19.0, rsl-rl-lib 5.4.2). Details and the test log are in [`overlay/README.md`](overlay/README.md).

## Verification and integrity

- [`VERIFICATION.md`](VERIFICATION.md) is the independent check of the whole package.
- Each folder also has its own verification: `policy/EXPORT_VERIFICATION.md`, `docs/POLICY_IO.md` section 6, `rollouts/tools/verify_traces.py`, `demonstration/verification.json`, `overlay/TEST_LOG.md`.
- `policy/`, `docs/`, `rollouts/`, `demonstration/` and `overlay/` each have a `SHA256SUMS`. `eval/` and `videos/` are covered by the top-level files.
- [`SHA256SUMS`](SHA256SUMS) covers every file except itself; [`MANIFEST.json`](MANIFEST.json) covers every file except itself and `SHA256SUMS`.
- Run Python tools with `python -B` so that no `__pycache__` is written into the package.
- Verify with: `shasum -a 256 -c SHA256SUMS`.

Everything was generated and checked on macOS arm64 (CPU). Linux and CUDA were not tested for the release scripts.

## Known issues

- **Training instability.** Occasional numerically exploding episodes caused value-loss blow-ups and policy collapses in the fine-tuning runs. ftA collapsed at iteration 11666 and recovered. ft0 collapsed at 11760 and ftB2k at 13219, and neither recovered (ftB2k also collapsed at 9962 and recovered). ftA 10000 comes before ftA's collapse. The likely mechanism: the `action_rate` penalty is computed on the raw policy output, and the training config does not bound it (`clip_actions: null` in `policy/params/agent.yaml`). At ftA's collapse (iteration 11666) the logged `Episode_Reward/action_rate` was −7526 (normally about −1) and the mean episode reward was −2.86e6. The value loss reached 3.7e12. Worth fixing before further training: bound the raw actions (`agent.clip_actions`), clip rewards, drop unstable episodes from value targets, or keep the best checkpoint.
- **'unstable' termination.** When the pen is lost, the physics often also trips the `unstable` termination (speed limits) in the same step. The evaluation counts these episodes as failures.
- **Pen centre-of-mass randomization.** The pen COM randomization in the task configuration is overwritten by a later mass/inertia event, so the policy never saw COM offsets. This is a training-side issue, found while generating the traces.
- **Licence.** The Wuji clip and the data derived from it (`demonstration/`, `overlay/`, `docs/`, `rollouts/`) are Apache-2.0; the dataset's LICENSE and NOTICE are under `demonstration/reference/tasks/pen_spin/data/official/`. The wuji-mjlab files in `overlay/` are Apache-2.0, two of them modified (see `overlay/README.md`, `overlay/LICENSE.wuji-mjlab`, `overlay/NOTICE.wuji-mjlab`).
