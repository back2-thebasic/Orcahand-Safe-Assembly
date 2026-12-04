# Independent verification of the ftA 10000 release (2026-12-03)

This is an independent re-check of this package, done by running code on 2026-12-03. It was written after the
package was assembled. Where possible it uses its own scripts instead of the package's own tools. The package's tools
were run as a second, separate check.

**Overall result: PASS (5 of 5 checks).** The released files are the ftA 10000 checkpoint. The three exports
reproduce its actions. A closed-loop play episode driven by the released TorchScript reproduces
`rollouts/nominal_seed7.npz` bit for bit and completes the clip. The overlay turns a fresh copy of the team workspace
into the training code, byte for byte. Every number quoted in the READMEs matches the raw evaluation data.

| # | Check | Result | Key numbers |
|---|---|---|---|
| 1 | Checksums, MANIFEST, checkpoint identity | **PASS** | 108/108 top-level + 94/94 sub-folder sha256 OK; MANIFEST 107/107 entries match (bytes and sha256); `policy/model_10000.pt` byte-identical to the training-run file |
| 2 | Exports on logged raw observations | **PASS** | max \|error\| ≤ 3.8e-6 (TorchScript), ≤ 3.6e-6 (ONNX), ≤ 3.6e-6 (numpy) on 2448 logged ticks; TorchScript at batch size 1 is exact (0.0) |
| 3 | Closed loop, play env, seed 7, released TorchScript | **PASS** | 680 ticks, ends by `reference_end` at frame 630; observations and actions identical to the trace (max \|diff\| 0.0) |
| 4 | Overlay on a fresh team workspace | **PASS** | 12 added + 2 replaced; 640/640 snapshot files identical; smoke test 6/6 PASS (twice) |
| 5 | Quoted numbers vs ground truth | **PASS** | all quoted figures reproduced from the raw per-episode results and from replays (table below) |

## Environment

- Hardware and OS: Apple silicon (arm64), macOS 15.6.1, CPU only. Nothing was run on a GPU, on Linux or on CUDA.
- Simulation and torch: the handoff Python environment. Python 3.11.16, torch 2.7.1, mjlab 1.6.0, mujoco 3.11.0,
  mujoco-warp 3.11.0, warp-lang 1.19.0, rsl-rl-lib 5.4.2, numpy 2.4.6.
- ONNX: a separate environment with Python 3.12.8, onnxruntime 1.32.0 (CPUExecutionProvider, 1 thread) and numpy 2.5.5.
- Team repo, read only: branch `origin/share-penspin-handoff-20261201`, commit `a91c8794`. Its `training_workspace.tar.gz`
  has sha256 `b96ca00b46b136fa7d323c79833844048869d4815f2f6f6917193f362e5d8b76`.
- Ground truth used:
  - the training-run checkpoint `2026-12-03_10-32-53_ftA/model_10000.pt` (sha256 `3c7d7c4b…ac216dd`) and its `params/`;
  - the raw large-sample evaluation outputs: the summaries, the per-episode JSON results and the logs of the GPU runs;
  - the run's TensorBoard log.
- Package state checked: `SHA256SUMS` with 108 entries, sha256 `b7c9f05e275fe81c54a09674a7f72ac317697327dae1910f5c7a8c89971c83d1`,
  and `MANIFEST.json`, sha256 `c6d218055881b47bf2707db942f4b2dcc9fb4d837a6a4499cf217c9d60d98b6e`. Both were generated
  before this file was added, so neither lists `VERIFICATION.md`.

## 1. Checksums, MANIFEST and checkpoint — PASS

- **Checksums:** `shasum -a 256 -c SHA256SUMS` at the top level gives 108/108 OK. The same command in every folder
  that has a `SHA256SUMS` gives `demonstration/` 31/31, `docs/` 10/10, `overlay/` 20/20, `policy/` 15/15 and `rollouts/` 18/18.
  - The top-level `SHA256SUMS` lists every file except itself.
  - `demonstration/SHA256SUMS` leaves out `demonstration/README.md`, as its README says.
  - `eval/` and `videos/` have no folder-level `SHA256SUMS`; the top-level file covers them.
- **MANIFEST:** `MANIFEST.json` has 107 `files` entries. Each one matches the file on disk in byte count and sha256,
  and its hash agrees with `SHA256SUMS`. Together they cover every file except `MANIFEST.json` and `SHA256SUMS`
  themselves. The `evaluation` block (0.47, 0.896, baseline 0.387 and 0.781) matches the summaries.
- **Checkpoint:** `policy/model_10000.pt` is byte-identical (`cmp`) to the training-run file, sha256
  `3c7d7c4bbecdd21e93290f3510800684c30964e917c884420fe4d1709ac216dd`, `iter` = 10000. `policy/params/agent.yaml` and
  `env.yaml` are byte-identical to the run's `params/`.

## 2. Exports on the logged raw observations — PASS

**Method.** All 127-D raw observations were taken from the four logged files and fed to each export, and the
outputs were compared with the logged raw actions.
- Two references were used: the logged raw actions, and an independent float32 forward pass written for this check
  from the ground-truth checkpoint's `actor_state_dict`: `(obs − mean)/(std + 0.01)`, then
  127→1024→512→256→32 with ELU, keeping the first 16 outputs.
- `policy/actor_weights.npz` equals the checkpoint's normaliser and the four layers exactly (max \|diff\| 0).
- The ONNX file has opset 13, input `obs` [1,127] and output `actions` [1,16], and its metadata names checkpoint sha256
  `3c7d7c4b…`.

**Results.** Each cell is the max \|export − logged raw action\| over all rows.

| File (rows) | TorchScript, batched | TorchScript, batch 1 | ONNX (onnxruntime) | numpy float32 (`run_policy_numpy.py`) | checkpoint reference, float32 |
|---|---|---|---|---|---|
| `rollouts/nominal_seed7.npz` (680) | 3.6e-6 | **0.0** | 3.6e-6 | 3.6e-6 | 3.6e-6 |
| `rollouts/stress_seed3.npz` (408) | 3.8e-6 | **0.0** | 3.3e-6 | 3.3e-6 | 3.3e-6 |
| `rollouts/stress_seed4.npz` (680) | 2.9e-6 | **0.0** | 3.3e-6 | 3.3e-6 | 2.9e-6 |
| `docs/golden_trace_play.npz` (680) | 3.6e-6 | **0.0** | 3.6e-6 | 3.6e-6 | 3.6e-6 |
| `policy/test_vectors.npz` (1704, including out-of-distribution rows) | 1.1e-4 | **0.0** | 9.9e-5 | 9.9e-5 | 9.9e-5 |

- The logged actions are as large as 7.0 on the traces and 78.7 on the test vectors, so these errors are float32
  rounding.
- Against the independent checkpoint forward pass, the exports differ by at most 1.9e-6 on the traces (ONNX 9.5e-7,
  numpy 9.5e-7, TorchScript 1.9e-6).
- On the traces, each tick's `last_action` block equals the previous tick's logged action exactly, and it is 0 on
  tick 0.
- `golden_trace_play.npz` and `nominal_seed7.npz` hold the same episode: observations, actions and targets are identical.
  Rows 0–679 of `test_vectors.npz` are the same episode too.
- The package's own self-tests reproduce the numbers in `policy/README.md`: `run_policy_numpy.py test_vectors.npz` and
  `check_onnx.py` both give 3.576e-06 on the episode rows and 9.918e-05 overall.

## 3. Closed loop: play env, seed 7, driven by the released TorchScript — PASS

**Method.** The script was written independently of `make_traces.py` and `smoke_test.py`.
- It built the play config of `OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR` (`prepare_task_cfgs(..., play=True)`,
  1 env, seed 7, CPU, terminations left as the play config sets them).
- It drove the env with `policy/actor_torchscript.pt` for the whole episode.
- At every tick it also evaluated the rsl_rl inference policy, loaded from the ground-truth checkpoint, on the same
  observation.

**Results:**

- The episode ran 680 ticks and ended at tick 679 by `reference_end`, with `time_steps` running from −49 to 630.
  The trajectory length is 631 frames, `step_dt` is 0.02 s and the physics step is 0.005 s.
- Against `rollouts/nominal_seed7.npz`, all 680 × 127 observations and all 680 × 16 actions are bit-identical
  (max \|diff\| 0.0 in every observation block); `ref_step` matches too.
- At every tick, TorchScript and the rsl_rl inference policy differ by 0.0.
- The clip completes. A separate replay checked failure with its own numpy quaternion maths (pen centre > 5 cm or
  shaft axis ≥ 60° in the palm frame, evaluated when the termination manager runs). It found no failure tick. The
  median errors over the 631 POLICY ticks are **1.88 cm / 5.589°**, the same as `rollouts/summary.json`.

## 4. Overlay on a fresh team workspace — PASS

**Method.** These are the README steps, run in an empty scratch directory:

1. `git show origin/share-penspin-handoff-20261201:tasks/pen_spin/training/handoff_20261201/training_workspace.tar.gz`,
   giving sha256 `b96ca00b…5d8b76` as documented.
2. `tar -xzf`.
3. The team's `verify_handoff.py`, before the overlay.
4. `apply_overlay.sh --check`, then `apply_overlay.sh`, then `apply_overlay.sh` again to test idempotence.
5. `smoke_test.py --workspace …`.

No git fetch was done, and the team repo was not modified.

**Results:**

- **Team check:** `verify_handoff.py` reported "Verified 1221 files" before the overlay.
- **Dry run:** `--check` planned 12 additions and 2 replacements and changed nothing.
- **Apply:** it reported "applied: 12 added, 2 replaced". The cross-check against `demonstration/reference/` found
  "12 identical, 0 different".
- **Training snapshot:** 640 identical, 0 missing, 0 different. Exit status 0.
- **Re-apply:** a second run changed nothing (14 unchanged) and still matched the snapshot.
- **`smoke_test.py`, default arguments** (checkpoint, compare `rollouts/nominal_seed7.npz`): import, handoff, config,
  data, episode and compare all PASS.
  - handoff: 1219 files as shipped plus the 2 replaced.
  - config: the training config with the ftA override is identical to `params/env.yaml` (3900 lines). Without the
    override, it differs only in `first_frame_hold_prob` (0.4 vs 0.15).
  - episode: 680 ticks, ended by `reference_end`, 0 ticks over 5 cm / 60°.
  - compare: obs and action max \|diff\| 0.0 over 680 ticks.
- **`smoke_test.py --torchscript policy/actor_torchscript.pt --same-policy --compare docs/golden_trace_play.npz`:**
  all 6 checks PASS, with obs and action max \|diff\| 0.0 over 680 ticks.
- **Stress traces from the fresh workspace:** stress seeds 3 and 4 were replayed with the released TorchScript and
  this check's own stress loop. Both reproduce `rollouts/stress_seed3.npz` (408 ticks) and `stress_seed4.npz`
  (680 ticks) with obs and action max \|diff\| 0.0.

## 5. Quoted numbers vs ground truth — PASS

`eval/stress_2048ep_summary.txt` and `eval/dr_only_1024ep_summary.txt` are byte-identical to the ground-truth
summaries. Most figures below were also recomputed from the raw per-episode JSON results. Those are GPU runs on task
`…v3n_Clip2_DR` with start frame 64, which is the first frame of v3n8.

| Quoted (README.md, README.zh-CN.md, eval/README.md, policy/README.md, overlay/README.md) | Ground truth / recomputed | OK |
|---|---|---|
| Stress, ftA 10000: 47.0 % [44.9, 49.2] (2048 episodes) | 963/2048 = 0.4702; Wilson 95 % CI [0.4487, 0.4919] | yes |
| Stress, v3n 7500: 38.7 % | 793/2048 = 0.3872 | yes |
| Stress tie: ftA 9000 and ft0 8500 also at 47.0 % | 963/2048 each | yes |
| Stress improvement over v3n 7500 is significant | paired: 340 wins, 170 losses; exact McNemar p = 4.2e-14 (summary: 7.2e-14) | yes |
| About 35 % of stress episodes fail in the start hold | holdF 0.344 (704/2048), the lowest of the 36 checkpoints | yes |
| Randomization only, ftA 10000: 89.6 % ± 1.9; start-hold failures 0.1 % | 917/1024 = 0.8955, ±1.96·SE = 0.0187; hold failures 0.001 | yes |
| Randomization only, v3n 7500: 78.1 % | 800/1024 = 0.7812 | yes |
| Other failures mostly at source 5.75–7.0 s, mostly shaft-axis | of 381 stress tracking failures, 61 % fall at 5.75–7.0 s and 65 % are axis failures | yes |
| Nominal: completes the clip; median pen error 1.88 cm / 5.6° | replay: success, 1.88 cm / 5.589° (check 3) | yes |
| v3n 7500 nominal: completes the clip | replay of `init_v3n_7500/model_7500.pt`, same play env, seed 7: 680 ticks, `reference_end`, no failure (1.79 cm / 6.16°) | yes |
| Stress video: start-hold failure, start-hold failure, failure at 6.10 s, success | frames read from `videos/ftA10000_stress_seeds1-4_start0.8s.mp4`: banners "FAILED (hold)", "FAILED (hold)", "FAILED (6.10 s)", "SUCCESS", label "ftA 10000"; 1414 frames = 67 + 59 + 408 + 680 replayed ticks + 4 × 50 result frames | yes |
| Seed scan, stress seeds 1–10 (`rollouts/README.md` table, `summary.json`) | independent replay, see below: all 10 outcomes, failure ticks, frames, source times, reasons and medians identical | yes |
| Training instability: ftA event at 10147, ftA collapse at 11666 then recovery, ft0 at 11760, ftB2k at 9962 (recovered) and 13219 | TensorBoard `Loss/value` spikes: ftA 2.9e11 at 10147, 3.7e12 at 11666 (mean reward −2.9e6), recovered to 28.6 by 12330; ft0 3.8e12 at 11760; ftB2k 1.1e12 at 9962 and 1.4e13 at 13219 | yes |
| Timing: 680 ticks, 49 hold ticks, 631 frames, source 0.818 → 11.30 s, 0.30–1.00 source frames per tick | closed loop, check 3; trace: 0.8178 s, 11.30 s, 0.301–1.000 | yes |
| Camera age 20–80 ms, mean 44 ms | nominal trace: ages 20/40/60/80 ms on POLICY ticks, mean 43.9 ms | yes |
| Gravity in the palm frame (0.0383, −0.9750, 0.2188); 12.8° and 12.6° | from the trace's palm orientation: (0.0383, −0.9750, 0.2188); 12.8° and 12.6° | yes |
| Target clamp active on every nominal tick, about a third of joint-ticks | 680/680 ticks have at least one joint on `command_range_rad`; share 0.3403; 0 targets outside it | yes |
| M2: deploy ctrlrange wider by up to 19.1° (thumb_mcp lower) and 15.6° (ring_abd upper) | `docs/policy_io.json`, MJCF original range vs `target_clamp_range_rad`: 19.1° and 15.6° | yes |
| Servo IDs 13, 14, 16, 15, 3, 2, 1, 4, 9, 8, 12, 10, 11, 5, 7, 6 | `docs/policy_io.json` joint table, same order | yes |
| ONNX opset 13, same convention as the team `export_bundle.py` | the ONNX file has opset 13; the team's `onnx_export._ONNX_OPSET_VERSION` is 13, with input `obs` and output `actions` | yes |
| Sensitivity table (`policy/README.md`) | `python sensitivity.py` reprints the same values | yes |

The numbers in `README.md` and `README.zh-CN.md` agree with each other.

### Stress seed scan, re-run independently

The replay used the stress configuration described in `rollouts/tools/make_traces.py`: training config, full
disturbance curriculum, uniform sampling, a 1 s hold, failure terminations removed and a 1 s tail. It was driven by
the released TorchScript, and failures were detected with its own numpy maths.

| seed | outcome | first failure: tick / frame / source s / reason | median error (tracked) |
|---|---|---|---|
| 1 | failed in hold | 17 / hold / 0.818 / position | – |
| 2 | failed in hold | 48 / hold / 0.818 / position (env then ends: `unstable`) | – |
| 3 | failed tracking | 401 / 352 / 6.102 / axis (`unstable`) | 2.548 cm / 8.509° |
| 4 | success | – | 2.104 cm / 6.947° |
| 5 | failed in hold | 17 / hold / 0.818 / axis | – |
| 6 | failed tracking | 398 / 349 / 6.067 / position (`unstable`) | 1.981 cm / 6.546° |
| 7 | success | – | 1.816 cm / 5.182° |
| 8 | success | – | 1.984 cm / 6.494° |
| 9 | failed in hold | 19 / hold / 0.818 / axis | – |
| 10 | failed tracking | 453 / 404 / 6.945 / axis (`unstable`) | 2.205 cm / 7.789° |

Totals: 3 successes, 4 hold failures and 3 tracking failures. This matches `rollouts/summary.json` and the
`rollouts/README.md` table, and the selection rule picks seeds 4 and 3. Stress seeds 3 and 4 reproduce the trace files
bit for bit (obs and action max \|diff\| 0.0).

## Other package self-tests run

- `docs/tools/obs_builder_reference.py` (numpy only): PASS. It rebuilds the observation from the golden trace to
  within 1.2e-7 and the target to within 1.2e-7 rad.
- `rollouts/tools/test_align_lab_log.py`: ALL PASS. These are synthetic logs only.
- `rollouts/tools/verify_traces.py`: ALL OK.

## Observations

These are not failures.

- **TorchScript batch size.** TorchScript is bit-identical to the logged actions only at batch size 1, which is how
  the env loop and the deploy call it. Run on a whole batch at once, its results differ from the logged actions by up
  to 3.8e-6 on the traces (1.1e-4 on the out-of-distribution test vectors). That is float32 summation order, not a
  model difference.
- **Last frame of the nominal video.** The last frame of `videos/ftA10000_nominal_start0.8s.mp4` (frame 680) shows the
  env after its automatic reset ("holding start pose, 0.0 cm / 0 deg"). The frame before it shows the end of the clip
  ("source t=11.30 s").
- **Bytecode caches.** Running the package's Python tools with a normal interpreter can create `__pycache__/`
  directories inside the package. For example, `test_align_lab_log.py` imports `align_lab_log.py`. They were removed
  after this check. Do not commit them.

## Not tested

- **Hardware and deployment.** Nothing ran on the real hand. The team deploy tooling (`penspin_deploy`,
  `export_bundle.py`) was not run. The deploy-side gaps M1–M12 were not tested beyond the number checks above.
  `align_lab_log.py` has been tested only on synthetic logs.
- **Platforms.** Linux, CUDA and GPU physics were not tested. The large-sample evaluations (2048 and 1024 episodes per
  checkpoint) were not re-run; they were checked against their raw per-episode outputs and logs only.
- **Re-generation and training.** Training was not reproduced. The package's generators were not re-run, because they
  write into the package: `export_policy.py`, `verify_export.py`, `make_traces.py`, `dump_io.py`,
  `build_policy_io.py` and `export_demonstration.py`. Checks 2–4 replace them with independent scripts.
- **Demonstration provenance.** The chain from the Wuji clip to v3n8 (`demonstration/verification.json`) was not
  re-derived. The overlay copies of the v3n8 data are byte-identical to `demonstration/reference/`.
- **Videos.** Video content was checked from sampled frames and frame counts only.
- **`docs/POLICY_IO.md`.** It was checked only where it overlaps the items above.

## Changes after this verification, and re-check (2026-12-03, before the follow-up commit)

This verification also ran a privacy and documentation audit. It found one real problem: `policy/actor_torchscript.pt` contained 11 `*.py.debug_pkl` members, which TorchScript writes by default. They held the absolute path of the exporting machine. The audit also found documentation gaps. Changes made afterwards:

- **`policy/actor_torchscript.pt`**
  - Rewritten without the `debug_pkl` members. Every other zip member is byte-identical.
  - The new sha256 is `0a748320b9457b47ba2cfc04f731fefde63d4db43664cfe054a4ea7c972b9f1c`.
  - Its outputs are bit-identical to the previous file at batch 1, max |diff| = 0.0 on all 1704 `test_vectors` rows.
  - `policy/export_policy.py` now strips these members right after `torch.jit.save`, so a re-export reproduces the file byte for byte.
  - The first commit on this branch (7bfec38) still contains the old file.
- **`rollouts/tools/align_lab_log.py`** refuses a log before aligning it (exit 3, `--force` overrides) in two cases:
  - its frames are not the v3n8 clip (0..630, DONE on frame 630);
  - its start pose differs from v3n8 frame 0 by more than 5° on any joint (median of the first 5 HOLD ticks).
- **Documentation**:
  - The start-pose procedure now warns that the old `clip002_004_dr_scratch` start pose differs from v3n8 frame 0 by up to 38°, and gives a pass criterion.
  - The alignment step now says a log must come from a v3n8-exported bundle (M1).
  - The latency bounds read 13.3 / 46.7 ms everywhere, and M6 reads ±8 mm / 0.05 rad (2.9°) everywhere.
  - The internal ftA 9500 build is described as never published.
  - Files that are not shipped are labelled as provenance only.
  - The collapse mechanism is described: an unbounded raw action in the `action_rate` penalty.
- **Licence**: `overlay/LICENSE.wuji-mjlab` and `overlay/NOTICE.wuji-mjlab` were added, and the modified wuji-mjlab files are named in `overlay/README.md`.
- **`.gitignore`** added for `__pycache__/`, `*.pyc` and `.DS_Store`.

Re-check of the changed package (macOS arm64, CPU):

| Check | Result |
|---|---|
| Privacy scan of every file and of every member of every zip-format file (`.pt`, `.npz`), decompressed, for local paths, user names, hosts and IPs | 0 hits. The only exception is the known `/Users/su/…` path in two upstream files, copied byte-identically from the team branch. |
| Sub-folder `SHA256SUMS` | policy 15/15, docs 10/10, rollouts 18/18, demonstration 31/31, overlay 22/22 OK |
| TorchScript, batch 1, on `test_vectors.npz` | max \|diff\| 0.0 |
| onnxruntime 1.32.0 and numpy on `test_vectors.npz` | max \|diff\| 9.9e-05 (episode rows ≤ 3.6e-06) |
| `docs/tools/obs_builder_reference.py` | PASS |
| `rollouts/tools/test_align_lab_log.py`, including the new input checks | ALL PASS |
| Relative links in all package READMEs | none broken |
| The same package copied to the lab machine (Linux, onnxruntime 1.23.2, numpy 2.2.6) before these fixes | ONNX max \|diff\| 6.1e-05, numpy 7.6e-05, `obs_builder_reference.py` PASS. The ONNX file is unchanged by the fixes. |

The top-level `SHA256SUMS` and `MANIFEST.json` were regenerated after these changes.
