# docs: the policy's input/output interface

This folder documents what the **ftA 10000** pen-spin policy reads and writes, so you can check whether the lab's perception and joint readings line up with it. The checkpoint is [`../policy/model_10000.pt`](../policy/model_10000.pt), sha256 `3c7d7c4bbecdd21e93290f3510800684c30964e917c884420fe4d1709ac216dd`. It is byte-identical to the training-run file `carc_checkpoints/runpod/2026-12-03_10-32-53_ftA/model_10000.pt` (internal, not shipped; provenance only). Every number here was measured on the running mjlab environment for task `OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR`.

The policy tracks **the v3n8 reference (Wuji clip_002 retargeted)**. That is the Wuji official pen-spin clip `02_continuous_single_axis/clip_002`, retargeted to OrcaHand v1, refitted to the joint ranges measured on the lab hand on 2026-11-30, retimed (v3n) and started at source 0.818 s after the trim. It is not a lab recording. "20261130" is the date of the hardware measurements.

**Start with [POLICY_IO.md](POLICY_IO.md).** Its section 0 is a one-page summary of what perception must deliver. Its header also gives the evaluation figures behind the choice of ftA 10000.

| File | What it is |
|---|---|
| [POLICY_IO.md](POLICY_IO.md) | Human-readable spec: frames, units, quaternion order and sign, the 127-D observation layout, camera rate, latency budget and noise, joint order and lab mapping, the action formula and clamp, timing and the start pose, a list of mismatches with the team deployment guide, and a checklist |
| [policy_io.json](policy_io.json) | The same spec in machine-readable form |
| `golden_trace_play.npz` | One full nominal play rollout of ftA 10000 (680 ticks at 50 Hz). It holds the inputs a real system supplies (`frame`, `time_step`, `qpos`, `qvel`, `pen_pose_palm_observed`), the outputs (`raw`, `ema`, `target`) and the 127-D `obs`. Its `notes` entry describes every key. |
| `reference_command_v3n8_clip_002.npz` | The reference for each of the 631 frames: the 73-value `command`, `reference_qpos`, the palm-frame pen pose `object_pose_local` (wxyz) and the link positions. It is checkpoint independent and unchanged from the one made for an internal ftA 9500 build (never published). |
| `tools/obs_builder_reference.py` | A numpy-only implementation of observation building and action processing. Run `python3 -B tools/obs_builder_reference.py` with any python that has numpy; it should print PASS |
| `tools/dump_io.py` | Rebuilds `tools/dump_io_runtime.json` and `golden_trace_play.npz` from the running environment (mjlab, CPU), and checks that `reference_command_v3n8_clip_002.npz` is unchanged. By default it reads `../policy/model_10000.pt`. Outside the handoff layout, pass the workspace argument `--wuji-mjlab` (POLICY_IO.md section 9). Its docstring has usage. |
| `tools/build_policy_io.py` | Builds `policy_io.json` from `tools/dump_io_runtime.json` and `tools/deploy_guide_comparison.json` |
| `tools/deploy_guide_comparison.json` | Mismatches between this policy and the team deployment guide (`origin/share-penspin-handoff-20261201`) |
| `SHA256SUMS` | Checksums of every file here: `shasum -a 256 -c SHA256SUMS` |

Key conventions:
- **Pen pose.** It is expressed in `right_palm_link`, with a scalar-first (w, x, y, z) Hamilton quaternion. The sign is not canonical across the release's folders, so compare rotations or shaft axes, not components.
- **Pen observation.** The pen origin is its geometric centre, and pen +X points toward the A_top head. The policy observes the two shaft points at ±0.10 m, each coordinate mapped by 0.15·tanh(c/0.15), +X point first. Roll about the shaft is unobserved. Swapping the ends is not symmetric.
- **Joints.** Joint angles are MuJoCo qpos from the lab `joint_mapping.json` (2026-11-30 map). Joint names are the short lab names (`thumb_mcp`, …), which `joint_mapping.json` spells `right_thumb_mcp`, ….
- **Timing.** The control loop runs at 50 Hz, and the reference advances one frame per tick: 631 frames, 12.62 s of frames, a 12.60 s span. On a play reset, frame 0 is observed on ticks 0..49. Ticks 0..48 are HOLD (time_steps < 0), and tick 49 is the first POLICY tick.
- **Pen latency.** The pen observation is a 15 Hz sample-and-hold with an age of 20 to 80 ms (mean 44 ms). At 15 Hz a real camera stays in that band only if its exposure-to-usable latency is ≤ 13.3 ms; at 30 Hz, ≤ 46.7 ms. The deploy's logged `pen_age` is a lower bound of the true age.
- **Gravity.** Gravity in the palm frame is (0.0383, −0.9750, 0.2188): palm +Y is 12.8° from vertical-up, and the fingers point 12.6° below horizontal.
- **Target clamp.** Joint targets are clamped to the profile `command_range_rad` (lab usable range minus 1°), not the MJCF ctrlrange. The clamp binds on every tick of nominal play.
