# Policy: ftA iteration 10000 (exported)

The OrcaHand v1 pen-spin actor released in this package, exported so it can run outside mjlab / rsl_rl.

- **Checkpoint:** `model_10000.pt` of run `ftA` (iteration 10000), sha256
  `3c7d7c4bbecdd21e93290f3510800684c30964e917c884420fe4d1709ac216dd`, a byte-identical copy of the checkpoint in the run
  directory `carc_checkpoints/runpod/2026-12-03_10-32-53_ftA/` (internal, not shipped; provenance only). rsl_rl 5.4.2
  PPO, a residual policy that tracks **the v3n8 reference (Wuji clip_002 retargeted)**.
- **History:** trained from scratch for 7500 iterations on `OrcaHandV1_PenSpin_Lab20261130v3n_Clip2_DR` (v3n 7500), then
  fine-tuned for 2500 iterations (7500 -> 10000) on **`OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR`** with
  `first_frame_hold_prob=0.4` (start holds of 0.5-3.0 s; training resets only). Use the v3n8 task and the v3n8
  reference with this policy. An internal ftA 9500 build (never published) exported `model_9500.pt` of the same run;
  nothing here comes from that checkpoint.
- **The reference is not a lab recording.** It is the Wuji official pen-spin dataset clip
  `02_continuous_single_axis/clip_002` (MediaPipe hand landmarks + pen pose, 658 frames at 50 Hz) retargeted to
  OrcaHand v1, refitted to the joint ranges measured on the lab hand on 2026-11-30 (the "20261130" in the task names is
  that measurement date), V3 "v3n" variant (trimmed at source frame 92 = 1.84 s, retimed x1.228 to the measured servo
  speed/acceleration budget, 695 frames), then sliced at v3n frame 64 (source 0.818 s after the trim) = "v3n8"
  (631 frames). Details and per-frame tables: [`../demonstration/README.md`](../demonstration/README.md).
- **Exports verified** against `runner.get_inference_policy()` on a fresh ftA 10000 play-config episode and 1024
  random/perturbed inputs: TorchScript is bit-identical when called one row at a time (batch 1); batched calls differ
  by float32 summation order (<= 3.8e-6 on episodes, 1.1e-4 on perturbed vectors). onnxruntime and numpy agree to
  float32 rounding (max 3.6e-6 on the episode, 9.9e-5 on absurd out-of-distribution inputs). Details:
  [EXPORT_VERIFICATION.md](EXPORT_VERIFICATION.md).

## Why ftA 10000

Large-sample GPU evaluation from source 0.8 s (summaries in [`../eval/`](../eval/)):

- **Stress test** (full DR + disturbances, 2048 episodes): success **47.0 % [44.9, 49.2]**, tied best with ftA 9000 and
  ft0 8500; v3n 7500 (before fine-tuning): 38.7 %.
- **DR only, no disturbances** (1024 episodes): **89.6 % +/- 1.9** (best group, start-hold failures 0.1 %);
  v3n 7500: 78.1 %.
- **Nominal play:** completes the clip.
- **Where it fails:** failures cluster in the 1 s start hold under pushes (~35 % of stress episodes, mostly
  disturbance-driven) and at source 5.75-7.0 s (fast shaft rotation, mostly shaft-axis errors).
- **Known training issue:** occasional numerically exploding episodes caused value-loss blow-ups and policy collapses.
  ftA had a minor event at iteration 10147 and collapsed at 11666, then recovered; ft0 collapsed at 11760 and ftB2k at
  13219, and neither recovered (ftB2k also collapsed at 9962 and recovered). ftA 10000 precedes ftA's collapse.
  Likely mechanism and suggested fixes: [`../README.md`](../README.md), "Known issues". When the pen is lost, the
  physics often also trips the `unstable` termination in the same step.

## Files

| File | What it is |
|---|---|
| `model_10000.pt` | Original rsl_rl checkpoint, byte-identical copy of `carc_checkpoints/runpod/2026-12-03_10-32-53_ftA/model_10000.pt` (internal, not shipped; provenance only). Contains actor, critic, optimizer state (iteration 10000). |
| `params/agent.yaml`, `params/env.yaml` | The run's own config dump, byte-identical copies (the same files as for every checkpoint of run ftA). `env.yaml` is the **training** config (DR, noise, `first_frame_hold_prob=0.4`); the play config differs (no DR, noise or disturbances). |
| `actor_torchscript.pt` | TorchScript actor, `forward(obs[B,127]) -> action[B,16]`, any batch size, normaliser included. Needs only `torch`. The `*.debug_pkl` records that `torch.jit.save` writes (source ranges with the exporting machine's file paths) are removed; `torch.jit.load` does not need them. |
| `actor.onnx` | ONNX actor (opset 13), input `obs` float32 `[1,127]`, output `actions` float32 `[1,16]`, normaliser included. Same I/O names, shape and opset as the lab's deploy `policy.onnx`. Metadata props name the checkpoint (`policy`, `checkpoint`, `checkpoint_iteration` = 10000, `checkpoint_sha256`) and summarise task, I/O and post-processing; `checkpoint` gives the training path `carc_checkpoints/runpod/2026-12-03_10-32-53_ftA/model_10000.pt` (internal, not shipped; provenance only), which is `model_10000.pt` here. |
| `actor_weights.npz` | All actor weights and the normaliser statistics as float32 arrays, plus `policy`, `checkpoint_iteration`, `checkpoint_sha256` (see below). |
| `run_policy_numpy.py` | numpy-only forward pass (`load_weights`, `forward`) and a CLI that runs on a `.npz` of observations. |
| `check_onnx.py` | Runs `actor.onnx` with onnxruntime on a `.npz` of observations, prints the model's metadata and compares with expected actions (warns if the `.npz` came from another checkpoint). |
| `test_vectors.npz` | 1704 `obs` -> `action` pairs from the real ftA 10000 inference policy (rows 0-679 = one play-config episode, seed 7, in time order; then 1024 random/perturbed rows). |
| `EXPORT_VERIFICATION.md`, `verification_results.json` | Verification report and its numbers. |
| `export_policy.py`, `verify_export.py` | How the exports and the verification were produced (training venv, `python -B`). Both default to `--ckpt model_10000.pt` in this directory; they also need the team training workspace's wuji-mjlab (`--wuji-src` / `--wuji-mjlab`, see [Re-running the export](#re-running-the-export)). |
| `sensitivity.py` | numpy-only, single-step sensitivity of the action to perception errors (table below). |
| `SHA256SUMS` | sha256 of every file in this directory; check with `shasum -a 256 -c SHA256SUMS`. |

sha256 of the main files (all files: `SHA256SUMS`):

| file | sha256 |
|---|---|
| `model_10000.pt` | `3c7d7c4bbecdd21e93290f3510800684c30964e917c884420fe4d1709ac216dd` |
| `params/agent.yaml` | `4c80e6d7093f8c8ae6b1b1c0722fd7304ac0db29f2cd03af601d218cbe196bba` |
| `params/env.yaml` | `2f885248e8ed7806441253b4270b9d791298b354106d80f8ccde760c68118819` |
| `actor_torchscript.pt` | `0a748320b9457b47ba2cfc04f731fefde63d4db43664cfe054a4ea7c972b9f1c` |
| `actor.onnx` | `974e6e43f59c495ccff9ad4f97c9d6c0e354127673f5595b24c26cb462f2bdd1` |
| `actor_weights.npz` | `0e0cfc5d6a82c7e89b9f560a16168eb464f3e47160f2b9d717a4985d615ad5e2` |
| `test_vectors.npz` | `9d1bf6de045a2596c4159f6b538f085cbc8a53dacae9586556bad418cf98211d` |

`export_policy.py` reproduces `actor.onnx` and `actor_weights.npz` byte for byte. It also reproduces
`actor_torchscript.pt` byte for byte in the environment that exported it, with `wuji_mjlab` importable: it pins
`PYTHONHASHSEED` (which sets the order of the TorchScript `Final` constants) and strips the `*.debug_pkl` records
right after `torch.jit.save`.
Elsewhere only the 40-byte `.data/serialization_id` record can differ (PyTorch derives it from the platform's string
hash and from the debug records before they are stripped); the outputs are bit-identical. Re-running
`verify_export.py` in the same environment rewrites `test_vectors.npz` byte for byte.

### Re-running the export

Use the training venv (torch 2.7.1, rsl_rl 5.4.2, mjlab, onnx; see [`../README.md`](../README.md)). Both scripts
default to `--ckpt model_10000.pt` in this folder. They also need `<wuji-mjlab>` =
`<scratch>/orcahand_training_workspace/tasks/reorient/wuji-mjlab`, the team training workspace extracted and
overlaid as in [`../README.md`](../README.md), "Rebuilding the task from the team repo". They find it without a flag
when `orcahand_training_workspace/` is in the current directory; otherwise pass `--wuji-src <wuji-mjlab>/src`
(`export_policy.py`) and `--wuji-mjlab <wuji-mjlab>` (`verify_export.py`). `export_policy.py` writes into this folder
by default; `--out` sends the files elsewhere.

```bash
cd <scratch>    # the directory that holds orcahand_training_workspace/
MPLCONFIGDIR=<TMP>/mpl WARP_CACHE_PATH=<TMP>/warp python -B <release>/policy/export_policy.py --out <TMP>/reexport
shasum -a 256 <TMP>/reexport/actor* <release>/policy/actor*
# checks the exports in <release>/policy and rewrites test_vectors.npz, EXPORT_VERIFICATION.md and
# verification_results.json there
MPLCONFIGDIR=<TMP>/mpl WARP_CACHE_PATH=<TMP>/warp python -B <release>/policy/verify_export.py --ort-python <python with onnxruntime>
```

## Interface

**Input: the RAW policy observation**, 127 float32 values, exactly in the order and units of
[`../docs/POLICY_IO.md`](../docs/POLICY_IO.md), which is the authoritative spec. Do **not** normalise it yourself: all
three exports contain the normaliser. The blocks, as the observation manager concatenates them (verified on the
running env):

| slice | term | dims | content (summary; see POLICY_IO.md) |
|---|---|---|---|
| `[0:73]` | `motion` | 73 | reference for the current frame: 16 joint positions, 6 bounded pen shaft points, 17 link positions x 3 |
| `[73:89]` | `joint_pos` | 16 | measured joint positions, rad, MuJoCo qpos convention; `default_joint_pos` = 0, so these are absolute qpos |
| `[89:105]` | `joint_vel` | 16 | joint velocities, rad/s, **times 0.25** |
| `[105:111]` | `object_pose` | 6 | observed pen: two shaft points at +/-0.10 m along pen +X (toward A_top) from the shaft midpoint, in the `right_palm_link` frame, m, each coordinate mapped `0.15 * tanh(c / 0.15)`, **+X point first**; produced by the camera model (below) |
| `[111:127]` | `last_action` | 16 | this policy's previous raw output (zeros after reset) |

Roll of the pen about its shaft is unobserved. Swapping the pen ends is **not** symmetric: it exchanges the two points
and changes the action completely (sensitivity table below).

**Output: the raw residual action**, 16 float32 values, the policy mean (deterministic). It is **not** a joint
target and it is not clipped or squashed. Joint order (same order for the action and for both joint blocks of the
observation):

| i | training joint | lab joint | servo ID |
|---|---|---|---|
| 0 | `right_finger1_joint1` | `thumb_mcp` | 13 |
| 1 | `right_finger1_joint2` | `thumb_abd` | 14 |
| 2 | `right_finger1_joint3` | `thumb_pip` | 16 |
| 3 | `right_finger1_joint4` | `thumb_dip` | 15 |
| 4 | `right_finger2_joint2` | `index_abd` | 3 |
| 5 | `right_finger2_joint1` | `index_mcp` | 2 |
| 6 | `right_finger2_joint3` | `index_pip` | 1 |
| 7 | `right_finger3_joint2` | `middle_abd` | 4 |
| 8 | `right_finger3_joint1` | `middle_mcp` | 9 |
| 9 | `right_finger3_joint3` | `middle_pip` | 8 |
| 10 | `right_finger4_joint2` | `ring_abd` | 12 |
| 11 | `right_finger4_joint1` | `ring_mcp` | 10 |
| 12 | `right_finger4_joint3` | `ring_pip` | 11 |
| 13 | `right_finger5_joint2` | `pinky_abd` | 5 |
| 14 | `right_finger5_joint1` | `pinky_mcp` | 7 |
| 15 | `right_finger5_joint3` | `pinky_pip` | 6 |

That is `right_finger1_joint1..4` (thumb mcp, abd, pip, dip), then for fingers 2..5 `joint2` (abd), `joint1` (mcp),
`joint3` (pip). The "lab joint" name is the orca_core joint id; in the lab `joint_mapping.json` the same joint carries
a `right_` prefix (`thumb_mcp` = `right_thumb_mcp`). Joint readings and commands convert with the 2026-11-30 map in
`joint_mapping.json` / `profile.json`: `qpos_rad = rad_per_tick * ticks + offset_rad` (per-joint values in
[`../docs/POLICY_IO.md`](../docs/POLICY_IO.md) section 3).

**Rate and timing:** one inference per control tick, 50 Hz (0.02 s = 4 x 0.005 s physics steps). The policy is
stateless (plain MLP, no history); all memory is in the `last_action` input and the post-processing EMA. The reference
has 631 frames at 50 fps, one frame per tick (12.62 s of frames; 12.60 s from the first to the last frame). After a
play reset frame 0 is observed on ticks 0..49: ticks 0..48 have `time_steps` < 0 (HOLD), tick 49 shows frame 0 with
`time_steps` 0 (= the deploy's first POLICY tick), frame k is shown at tick 49+k, 680 ticks in total. Source frames
advance 0.30-1.00 per tick; source time after the trim = `source_frame / 50 - 1.84` (0.818 s at frame 0, 11.30 s at
frame 630).

**Post-processing (outside the network; exact definition in [`../docs/POLICY_IO.md`](../docs/POLICY_IO.md)):**

```
residual  = clip(0.5 * action, -0.6, +0.6)                 # rad
processed = 0.5 * residual + 0.5 * processed_prev          # EMA, 0 at episode start / HOLD entry
target    = ref_qpos[frame] + processed                    # frame = the frame in this tick's observation
target    = clip(target, command_range_rad)                # profile command_range_rad, NOT the MJCF ctrlrange
```

`command_range_rad` is the lab usable range minus 1 deg on each side (`target_clamp_range_rad` in
`../docs/policy_io.json`). The reference sits **on** the clamp boundary for some joints (index_pip at the lower bound
on ~30 % of frames, ring_mcp at the upper bound on ~57 %); it never goes below or above it. The next observation's
`last_action` is the raw `action`, not `processed`.

**Pen observation timing (camera model in training and play):** 15 Hz sample-and-hold with random phase plus a 1-tick
(20 ms) lag, so the observed pen pose is 20-80 ms old (mean ~44 ms) in play; in this episode the pen value changes
on 30 % of the tracking ticks. Training adds bias, jitter and dropouts (`params/env.yaml`,
`observations.policy.terms.object_pose.params`: `bias_position_m` +/-0.008, `bias_orientation_rad` +/-0.05,
`noise_position_m` +/-0.002, `noise_orientation_rad` +/-0.015, `lag_ticks` (1, 1), `capture_hz` 15,
`dropout_enter_prob` 0.03); play and the verification episode set bias, noise and dropout to zero and keep the lag
and the 15 Hz capture. The full camera and joint timing model and the latency budget are in
[`../docs/POLICY_IO.md`](../docs/POLICY_IO.md) section 2.4.

**Other conventions** (only needed when you build the observation from a pose): quaternions are (w, x, y, z), scalar
first, Hamilton. Their sign is not canonical across the package's files (rollouts store w >= 0, the demonstration
and the docs keep the raw sign; 97 of the 631 reference frames have w < 0), so compare rotations or shaft axes,
never quaternion components. Gravity in the training palm frame (`right_palm_link`) is (0.0383, -0.9750, 0.2188):
palm +Y is 12.8 deg from vertical-up and the fingers (palm +Z) point 12.6 deg below horizontal.

### What is inside the network

`action = MLP((obs - obs_mean) / (obs_std + 0.01))[:16]`

- Normaliser: rsl_rl `EmpiricalNormalization`, frozen; `eps = 0.01`; no clipping of the normalised values.
- MLP: Linear(127,1024) ELU, Linear(1024,512) ELU, Linear(512,256) ELU, Linear(256,32); ELU alpha = 1.
- Head: the 32 outputs are `[mean(16), std_raw(16)]`; inference uses the mean only. (`std = softplus(std_raw) + 0.2`
  is the training exploration noise and is not part of the deployed policy.)

`actor_weights.npz` keys: `obs_mean`, `obs_std` (= sqrt(`obs_var`), the one the normaliser uses), `obs_var`,
`obs_count`, `obs_eps`, `w0,b0 … w3,b3` (PyTorch layout, `y = x @ w.T + b`; `w3` is 32 x 256, rows 0-15 = mean),
`obs_dim`, `action_dim`, `activation`, `elu_alpha`, `min_std`, `note`, `policy`, `checkpoint_iteration`,
`checkpoint_sha256`.

## Usage

```python
import numpy as np
obs = np.zeros(127, np.float32)   # RAW observation, order and units of ../docs/POLICY_IO.md
```

TorchScript (needs only `torch`):

```python
import torch
policy = torch.jit.load('actor_torchscript.pt')
with torch.inference_mode():
    action = policy(torch.from_numpy(obs)[None])[0].numpy()        # (16,)
```

ONNX (needs `onnxruntime`; the model has a fixed batch of 1):

```python
import onnxruntime as ort
sess = ort.InferenceSession('actor.onnx', providers=['CPUExecutionProvider'])
print(sess.get_modelmeta().custom_metadata_map['checkpoint_sha256'])  # 3c7d7c4b... = ftA 10000
action = sess.run(['actions'], {'obs': obs.reshape(1, 127)})[0][0]  # (16,)
```

numpy only:

```python
from run_policy_numpy import load_weights, forward
W = load_weights('actor_weights.npz')
action = forward(obs, W)            # (16,); also accepts (N, 127) -> (N, 16)
```

Self-tests (each prints the policy it loaded and the max difference against the inference policy's actions):

```bash
python -B run_policy_numpy.py test_vectors.npz     # numpy only
python -B check_onnx.py                            # numpy + onnxruntime
python -B run_policy_numpy.py my_obs.npz --key obs --out my_actions.npz   # your own (N,127) observations
```

Expected: max |diff| 3.6e-06 on the episode rows and 9.9e-05 overall for both (numbers in `EXPORT_VERIFICATION.md`).

## Using it to check perception alignment

`test_vectors.npz` holds what the policy saw and did in simulation: `obs` (N,127), `action` (N,16), `source`,
`episode_rows` (= 680; rows `[0, 680)` are one nominal play-config episode, seed 7, in time order, one row per tick),
`episode_time_step` (reference `time_steps` per episode row: -49..-1 on ticks 0..48, then 0..630 on ticks 49..679),
`hold_steps` (= 49), `obs_term_names`, `obs_term_dims`, `policy`, `checkpoint_sha256`. The episode was run with the
same play config and seed as `../rollouts/nominal_seed7.npz`, which logs the true joint and pen states per tick.

A quick way to see what a perception discrepancy does to the policy: take an episode row, replace the block your
pipeline produces (e.g. `object_pose` `[105:111]` or `joint_pos` `[73:89]`) with the value you get from the lab
pipeline for the same physical state, and compare actions:

```python
d = np.load('test_vectors.npz'); W = load_weights('actor_weights.npz')
k = 300; obs = d['obs'][k].copy()
obs[105:111] = my_pen_axis_points        # same convention as POLICY_IO.md
print(np.abs(forward(obs, W) - d['action'][k]).max())
```

Scale of the inputs the network is sensitive to (the normaliser std; an input error of one std is a large error):

| block | normaliser std per element |
|---|---|
| `object_pose` (pen shaft points, m) | 0.065, 0.024, 0.051, 0.068, 0.028, 0.054 (x, y, z of the +0.10 m point, then of the -0.10 m point) |
| `joint_pos` (rad) | 0.023 .. 0.60 (median 0.24) |
| `joint_vel` (rad/s x 0.25) | 0.027 .. 0.21 |
| `last_action` | 0.36 .. 1.52 |
| `motion` | 0 .. 0.45; **6 elements have std 0** (`motion[22:28]`, constant link positions) and 27 have std < 1e-3 |

So a 1 cm pen position error is 0.15 to 0.42 std per shaft-point coordinate. The `motion` elements with ~0 std are
divided by `eps = 0.01` only, so they must come from the v3n8 reference data exactly as in training (any change is
amplified 100x; `../docs/reference_command_v3n8_clip_002.npz` holds all 73 values per frame); they are reference
data, not perception.

**Single-step sensitivity** (`python -B sensitivity.py`, numpy only): one synthetic error applied to every one of the
631 tracking rows of the episode (`time_steps` >= 0), change of the raw action, and the steady-state change of the
joint target it implies (the EMA converges to `clip(0.5 * raw, +/-0.6)`, so this is
`|clip(0.5 * raw') - clip(0.5 * raw)|`, before the command-range clamp). Each cell is the max over the 16 joints,
then the median or p95 over rows. This is an open-loop measure, not a closed-loop tolerance: it shows which
observation errors move the action and by how much.

| perception error | d(raw action): median | p95 | d(joint target): median | p95 |
|---|---|---|---|---|
| pen shifted 5 mm along palm x / y / z | 0.044 / 0.034 / 0.036 | 0.078 / 0.071 / 0.056 | 1.2 / 0.8 / 0.9 deg | 2.0 / 1.7 / 1.4 deg |
| pen shifted 10 mm along palm x / y / z | 0.088 / 0.070 / 0.071 | 0.155 / 0.146 / 0.115 | 2.3 / 1.5 / 1.8 deg | 4.1 / 3.5 / 2.8 deg |
| pen tilted 5 deg about palm x / y / z (about its centre) | 0.064 / 0.053 / 0.112 | 0.195 / 0.114 / 0.207 | 1.5 / 1.3 / 2.3 deg | 5.0 / 2.7 / 5.3 deg |
| pen tilted 10 deg about palm x / y / z (about its centre) | 0.126 / 0.104 / 0.224 | 0.446 / 0.230 / 0.479 | 3.0 / 2.5 / 4.8 deg | 12.3 / 5.3 / 13.2 deg |
| **pen ends swapped** (+X and -X points exchanged) | **1.724** | **3.271** | **30.2 deg** | **57.2 deg** |
| pen pose 1 / 3 ticks (20 / 60 ms) older | 0.000 / 0.026 | 0.101 / 0.205 | 0.0 / 0.6 deg | 2.4 / 5.3 deg |
| all `joint_pos` +1 deg / +3 deg | 0.060 / 0.187 | 0.126 / 0.352 | 1.5 / 4.7 deg | 2.9 / 8.0 deg |
| `joint_vel` = deploy estimate (backward difference + 100 Hz low-pass), exact / encoder-quantized positions | 0.031 / 0.047 | 0.105 / 0.134 | 0.7 / 1.0 deg | 2.7 / 3.3 deg |
| `joint_vel` all zero (no velocity estimate) | 0.262 | 0.965 | 5.7 deg | 22.9 deg |

Notes: "pen pose N ticks older" uses the `object_pose` block of the row N ticks earlier. With 15 Hz sample-and-hold
the pen value changes on only 30 % of ticks, so a value one tick older is identical on the other ~70 % (median 0).
The deploy-estimate rows reproduce `penspin_deploy.control.VelocityEstimate` on the episode's joint positions,
optionally quantized to encoder ticks with the 2026-11-30 map (`RAD_PER_TICK`, `OFFSET_RAD` in `sensitivity.py`).

## Relation to the lab deploy code

`tasks/pen_spin/deploy` on branch `share-penspin-handoff-20261201` loads `policy.onnx` from a deploy bundle with
`OnnxPolicy` (input `obs` [1,obs_dim], output `actions` [1,16], onnxruntime CPU, 1 thread). `actor.onnx` has the same
I/O and was exported with the same settings as `export_bundle.py`, and its 127-element layout matches the deploy code's
`[motion 73 | joint_pos 16 | joint_vel x 0.25 16 | pen axis points 6 | last raw action 16]`
(`penspin_deploy/control.py:build_observation`). The other bundle files (`contract.json`, clips, parity rollout) are
not in this directory; the v3n8 reference is in [`../demonstration/`](../demonstration/) and
`../docs/reference_command_v3n8_clip_002.npz`. The bundle on the branch (`policies/clip002_004_dr_scratch/deploy`) is
a different, older policy and clip.

Things to fix or check when building a deploy bundle for this policy (file:line on that branch):

1. **`export_bundle.py` forces the old recipe.** `build_env` (`export_bundle.py:55-57`) always adds the override
   `env.commands.motion.recipe_path=.../orcahand_v1_continuous_single_axis__clip_00X.json` (`RECIPE`, line 46), and
   the default task is `OrcaHandV1_PenSpin_Continuous002004_DR` (line 275). Used as is, the bundle's `clip_002` is the
   older 658-frame clip with a different trim and timing, not the v3n8 reference this policy tracks. Export with
   `--task OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR` and **without** the recipe override (the v3n8 task sets its own
   recipe); the bundle's clip command must equal `../docs/reference_command_v3n8_clip_002.npz` (631 frames). The
   v3n8 task itself must be present in your wuji-mjlab checkout (see the package's top-level instructions).
2. **The target clamp must be `command_range_rad`.** `ActionMap.clamp` (`control.py:58-60`) clips to the bundle's
   `ctrl_range_rad`, which `export_bundle.py` fills from the MuJoCo actuator `ctrlrange` (`joint_table`, line 179).
   In the existing bundle that is the original MJCF range, wider than the training clamp by up to 19.1 deg
   (thumb_mcp lower) and 15.6 deg (ring_abd upper); a re-export with the v3n8 task gives the hard range (the v3n8
   model's ctrlrange), still 1 deg (0.01745 rad) wider on each side. Training clamps to the profile
   `command_range_rad` (`MeasuredResidualAction`), and many nominal targets sit on that clamp (per-joint shares in
   `../rollouts/summary.json`), so the deploy must clamp to the same range.
3. **Joint velocity is estimated, not measured.** Training observes the exact MuJoCo joint velocity (divided by the
   calibration scale; U(+/-0.05) rad/s noise in training only, none in play), with no lag and no quantization. The
   deploy's `VelocityEstimate` (`control.py:63-89`) takes a backward difference of the encoder positions at 50 Hz
   through a 100 Hz first-order low-pass (alpha 0.93, nearly a pass-through): about 10 ms of lag, and one encoder tick
   (0.0017-0.0022 rad) per 20 ms is 0.087-0.112 rad/s, about twice the training noise bound. On the nominal episode
   this estimate changes the steady-state targets by 1.0 deg median / 3.3 deg p95 (table above): acceptable. Feeding
   zeros instead (5.7 / 22.9 deg) is not. Keep rad/s in the qpos convention and the x0.25 scale.
4. **Pen age.** The trained age is 20-80 ms (mean ~44 ms) in play. `penspin_deploy`'s logged `pen_age` (control ticks,
   `pen_camera.py:29`) is a **lower bound** of the true age: the capture timestamp is taken after `cv2.read()`
   returns (`perception/pen_perception/camera.py:77-78`), so exposure, USB and driver time are excluded. Measure the
   end-to-end age once (LED or timestamp test) before trusting it.
5. **Reset and start.** At HOLD entry the deploy resets the EMA, the velocity estimate and `last_action`, like the
   training reset; its first POLICY tick shows frame 0 (= tick 49 here).
