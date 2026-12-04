# Overlay: build the ftA 10000 task in the team training workspace

The team repo's training workspace (repository `back2-thebasic/Orcahand-Safe-Assembly`, the same repository this
release is published in; branch `origin/share-penspin-handoff-20261201`, file
`tasks/pen_spin/training/handoff_20261201/training_workspace.tar.gz`, sha256 `b96ca00b46b136fa…`) predates the
policy in this release. It cannot build the task the policy was trained on,
**`OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR`**, and it lacks the source-time map that the release's scripts
read. This folder adds exactly what is missing. After `apply_overlay.sh`, the workspace's
`tasks/reorient/wuji-mjlab` tree (code, assets, the measured 2026-11-30 hardware profile and the data this policy
needs; 640 files) is byte-identical to the same files in the workspace bundle that trained the policy. A play episode run from it
reproduces the release's traces bit for bit (see `TEST_LOG.md`).

| Policy | Value |
|---|---|
| Checkpoint | `model_10000.pt` of run `2026-12-03_10-32-53_ftA` (`../policy/model_10000.pt`), sha256 `3c7d7c4bbecdd21e93290f3510800684c30964e917c884420fe4d1709ac216dd` |
| Task | `OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR`, recipe `lab20261130_v3n8_clip2.json` → `orcahand_v1_lab20261130_v3n8/clip_002` (sha256 `b2367333…`) |
| Training | fine-tuned from v3n 7500 with the command-line override `env.commands.motion.first_frame_hold_prob=0.4` (see below) |

The reference is **the v3n8 reference (Wuji clip_002 retargeted)**. It is the Wuji official pen-spin dataset clip
`02_continuous_single_axis/clip_002` (MediaPipe hand landmarks plus pen pose, 658 frames at 50 Hz), retargeted to
OrcaHand v1 and refitted to the joint ranges measured on the lab hand on 2026-11-30. It uses the V3 "v3n" variant:
trimmed at source frame 92 = 1.84 s, retimed ×1.228 to the measured servo speed and acceleration budget, 695
frames. The clip was then sliced at v3n frame 64 (source 0.818 s after the trim), giving "v3n8" with 631 frames.
"20261130" in the names is the date of the lab hardware measurements. The lab did not record this motion.

## 1. What the team workspace is missing

The team tarball already has every training-code file of this policy, except the task registration and
`pyproject.toml`. It is the same environment code, MDP terms (measured servo, 15 Hz camera model, residual
action), assets, `profile.json` and scripts. Verified file by file: 640 of 640 files are identical after the overlay.
What it lacks came later in the project (the "V3 speed ladder" and the late start):

| Group | Files (workspace-relative) | Action | Why |
|---|---|---|---|
| task-registration | `tasks/reorient/wuji-mjlab/src/wuji_mjlab/tasks/pen_spin/config/orcahand_v1_lab20261130/__init__.py` | replace | The team version registers only the V1 and V2 lab tasks. This version adds a loop that registers `OrcaHandV1_PenSpin_Lab20261130<version>_<Clip2/Clip4/Clip2Clip4>_DR` for each of v3o, v3n, v3d, v3s and v3n8 whose `data/sim2real_20261130_<version>/references.json` and recipe are present. `env_cfgs.py` already accepts `version=`, so no other code change is needed. |
| packaging | `tasks/reorient/wuji-mjlab/pyproject.toml` | replace | Adds the package-data globs `tasks/pen_spin/data/sim2real_20261130_*/…`. This matters only for a non-editable `pip install`. Editable installs and `sys.path` use do not need it. |
| v3n8-reference | `…/pen_spin/data/recipe/lab20261130_v3n8_clip2.json`, `…/pen_spin/data/sim2real_20261130_v3n8/references.json`, `…/clips/orcahand_v1_lab20261130_v3n8/index.json`, `…/clip_002.npz` | add | The task's data. The loader verifies the clip's sha256 against `index.json`. `references.json` sets the episode length and triggers the registration. |
| source-time-map | `tasks/pen_spin/training/sim2real_20261130_v3/reports/v3n8_clip_002_preparation.npz`, `…/v3n_clip_002_preparation.npz` | add | `source_frame_for_training` maps each reference frame to the source frame. `rollouts/tools/make_traces.py` (`--reports`) reads both and checks that v3n8 is a suffix of v3n. |
| v3n-parent | `…/pen_spin/data/recipe/lab20261130_v3n_clip2.json`, `…/data/sim2real_20261130_v3n/` (`references.json`, `index.json`, `clip_002.npz`, `clip_004.npz`), `tasks/pen_spin/training/sim2real_20261130_v3/make_late_start.py` | add | Not needed to run the policy. They register `OrcaHandV1_PenSpin_Lab20261130v3n_Clip2_DR`, the from-scratch task of the v3n 7500 starting point (the ftA 10000 evaluation compares against v3n 7500). `make_late_start.py --src v3n --dst v3n8 --start-s 0.8` regenerates the v3n8 files from v3n byte for byte (tested). `clip_004.npz` is included because `index.json` lists it and the loader hash-checks every clip of a group. |

Paths with `…` are under `tasks/reorient/wuji-mjlab/src/wuji_mjlab/tasks/pen_spin/data` or the directories named in
the same row. `OVERLAY_FILES.tsv` gives the exact list with sizes and sha256. Every overlay file is a byte-identical
copy from the training bundle. The 12 added files are also byte-identical to the copies in
`../demonstration/reference/`, and `apply_overlay.sh` re-checks this. The overlay is self-contained (14 files,
550 KB), so it works without the rest of the release.

Not included because this policy does not need them: the v3o, v3d and v3s variants and the v3n clip4 recipes, the
V3 generator `prepare_v3.py` and its audit and cache (a copy of `prepare_v3.py` is in
`../demonstration/reference/tasks/pen_spin/training/sim2real_20261130_v3/`), the v3n 7500 starting checkpoint and
training logs.

## 2. Files in this folder

| File | What it is |
|---|---|
| `tasks/…` | The 14 overlay files at their workspace-relative paths. |
| `OVERLAY_FILES.tsv` | One row per overlay file: action (`add`/`replace`), group, sha256, bytes, and the team-tarball sha256 of a replaced file. |
| `apply_overlay.sh` | Installs the overlay into a workspace root. It is idempotent and prints every change (section 3). |
| `training_snapshot_wuji-mjlab.sha256` | sha256 of all 640 files under `tasks/reorient/wuji-mjlab` (logs, caches, v3o/v3d/v3s excluded) in the workspace bundle that trained ftA (`cloud/penspin_bundle.tar.gz`, internal, not shipped; provenance only; packed 2026-12-03 02:20 PST, about 13 min before run `2026-12-03_10-32-53_ftA` started; the run name is UTC). `apply_overlay.sh` checks the patched workspace against it. |
| `smoke_test.py` | Builds the task from a workspace, loads the released actor and runs one nominal episode (section 3). |
| `TEST_LOG.md` | Transcript of the end-to-end test on fresh extractions of the team tarball. |
| `LICENSE.wuji-mjlab`, `NOTICE.wuji-mjlab` | Byte-identical copies of wuji-mjlab's `LICENSE` (Apache License 2.0) and `NOTICE` (the same files are at `tasks/reorient/wuji-mjlab/` in the team tarball). See section 7. |
| `SHA256SUMS` | sha256 of every file in this folder except `SHA256SUMS` itself (`shasum -a 256 -c SHA256SUMS`). |

## 3. Use it

Paths below are placeholders; quote any path that contains spaces.

- `<repo>`: your clone of `back2-thebasic/Orcahand-Safe-Assembly`. This is the same clone this release folder came
  from: the team workspace is on another branch of the same repository, so there is no second repo to clone.
- `<release>`: this release folder, `<repo>/tasks/pen_spin/training/policy_ftA10000_20261203` on branch
  `share-penspin-policy-20261203`.
- `<scratch>`: an empty directory **outside** the git checkout. The 78 MB tarball, the extracted workspace
  (about 1,200 files), the Python caches of the workspace and any `--save`/`--out` files go there, so `<repo>`
  stays clean.

```bash
# 0. Work in a scratch directory outside the git checkout
mkdir -p <scratch> && cd <scratch>

# 1. The team workspace (read-only use of <repo>: `git show` writes the blob to stdout, nothing is checked out)
git -C <repo> fetch origin   # a --single-branch clone needs: git -C <repo> fetch origin share-penspin-handoff-20261201:refs/remotes/origin/share-penspin-handoff-20261201
git -C <repo> show origin/share-penspin-handoff-20261201:tasks/pen_spin/training/handoff_20261201/training_workspace.tar.gz > training_workspace.tar.gz
shasum -a 256 training_workspace.tar.gz   # b96ca00b46b136fa7d323c79833844048869d4815f2f6f6917193f362e5d8b76
tar -xzf training_workspace.tar.gz         # -> <scratch>/orcahand_training_workspace/
(cd orcahand_training_workspace && python verify_handoff.py)   # team check; run it BEFORE the overlay (see below)

# 2. The overlay (writes only inside <scratch>/orcahand_training_workspace)
bash <release>/overlay/apply_overlay.sh --check orcahand_training_workspace   # dry run
bash <release>/overlay/apply_overlay.sh orcahand_training_workspace           # apply (safe to repeat)

# 3. Smoke test (CPU, about 1 min; run from <scratch>, so a --save file also lands there)
python <release>/overlay/smoke_test.py --workspace orcahand_training_workspace
```

`apply_overlay.sh [--check] [--force] [--no-verify] <workspace_root>` works as follows:

- It checks the overlay payload against `OVERLAY_FILES.tsv`. Then it plans every file before writing anything.
  - Missing → `add`.
  - Already the overlay's bytes → `unchanged`.
  - A replaced file that still holds the team-tarball bytes → `replace`.
  - Anything else → `CONFLICT`. The script stops without changing anything. `--force` replaces such files after
    backing each one up to `<file>.pre-overlay`.
- It never writes outside the 14 listed paths.
- It then compares the result with `training_snapshot_wuji-mjlab.sha256`. Exit 0 means byte-identical. Exit 3 means
  files are missing or different, and the script lists them.

Python environment: the one the team handoff describes (Python 3.11, torch 2.7.1, mjlab 1.6.0, mujoco 3.11.0,
warp-lang 1.19.0, rsl-rl-lib 5.4.2; `tasks/reorient/wuji-mjlab/requirements-orcahand-train.txt`). If wuji-mjlab
is pip-installed in that environment, install it editable (`pip install --no-deps -e tasks/reorient/wuji-mjlab`).
A non-editable install must be reinstalled after the overlay. `smoke_test.py` and the release scripts do not need
an install: they put `<workspace>/tasks/reorient/wuji-mjlab/src` first on `sys.path`. `smoke_test.py` checks that
every `wuji_mjlab` module came from that workspace.

`smoke_test.py --workspace <ws> [--ckpt ../policy/model_10000.pt | --torchscript ../policy/actor_torchscript.pt
--same-policy] [--seed 7] [--compare ../rollouts/nominal_seed7.npz | ../docs/golden_trace_play.npz | none]
[--env-yaml ../policy/params/env.yaml | none] [--save run.npz]` prints PASS, FAIL or SKIP for each check:

| Check | What it checks |
|---|---|
| import | `wuji_mjlab` is imported from `<ws>` and the task is registered. |
| handoff | Every file in the team's `HANDOFF_MANIFEST.json` is as shipped, except the 2 files the overlay replaced. |
| config | The training env config built here, with the ftA override, equals the run's `params/env.yaml` line for line. The only exception is the absolute workspace prefix. |
| data | The 631-frame v3n8 clip is loaded from `<ws>`. |
| episode | One play episode: ticks 0..48 hold frame 0 (time_steps < 0); tick 49 shows frame 0 with time_steps 0, which is the deploy's first POLICY tick; frame k is at tick 49+k. The run must end after 680 ticks by `reference_end`, with no failure termination. |
| compare | The tick-0 observation equals the trace's (it does not depend on the policy). If the trace was made with the same checkpoint, or `--same-policy` is given, all 680 observations and actions must match too. |

The release's own scripts run against the patched workspace with these arguments:

| Script | How to point it at the workspace | Tested here |
|---|---|---|
| `../rollouts/tools/make_traces.py` | `--wuji-root <ws>/tasks/reorient/wuji-mjlab --reports <ws>/tasks/pen_spin/training/sim2real_20261130_v3/reports --out <dir>` | yes: `nominal_seed7`, `stress_seed3` and `stress_seed4` identical to `../rollouts/` (max abs diff 0) |
| `../docs/tools/dump_io.py` | `--wuji-mjlab <ws>/tasks/reorient/wuji-mjlab` (or run with that working directory), `--out <dir>`; `--ckpt` defaults to `../policy/model_10000.pt` | yes: golden trace identical to `../docs/golden_trace_play.npz`; the reference command was rebuilt with identical arrays |
| `../policy/verify_export.py`, `../policy/export_policy.py` | `--wuji-mjlab <ws>/tasks/reorient/wuji-mjlab` (verify), `--wuji-src <ws>/tasks/reorient/wuji-mjlab/src --out <dir>` (export) | not run: `verify_export.py` writes next to itself, and `export_policy.py` writes to `../policy/` unless `--out` is given |
| `../demonstration/tools/export_demonstration.py` | run with the working directory `<ws>/tasks/reorient/wuji-mjlab`; it reads the clip from `../demonstration/reference/` | not run: it writes into `../demonstration/` |
| `../rollouts/tools/align_lab_log.py` | does not need the workspace (numpy only) | n/a |

## 4. Training with this task

`params/env.yaml` of the run equals the task's training config plus one command-line override, the one tag `ftA`
uses in `cloud/run_ft.sh` (internal, not shipped; provenance only). With it, 40% of training resets hold frame 0 for 0.5–3.0 s; the task default is 15%:

```bash
cd <ws>/tasks/reorient/wuji-mjlab
python scripts/train/train_rsl_rl.py --task OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR \
  env.commands.motion.first_frame_hold_prob=0.4 [agent.resume=True agent.load_run=<dir> agent.load_checkpoint=model_<n>.pt]
```

`smoke_test.py`'s config check shows that this single line is the only difference. The play config sets its own
hold (probability 1.0, exactly 1.0 s), and so do the stress runs of `make_traces.py` and the GPU evaluation scripts (internal, not shipped; provenance
only).
The override therefore changes neither the play episode nor the release's traces. The launcher
also sets three fields at run time: `seed` (= agent seed 42) and `scene.terrain.num_envs` / `env_spacing`, which
mjlab copies from `scene`. ftA started from `init_v3n_7500/model_7500.pt` (internal, not shipped; provenance only), which was trained from
scratch on `OrcaHandV1_PenSpin_Lab20261130v3n_Clip2_DR`. The released checkpoint is ftA's iteration 10000, after
2,500 fine-tuning iterations. Large GPU evaluations from source 0.8 s:

- Stress test (full DR plus disturbances, 2048 episodes): ftA 10000 reached 47.0% [44.9, 49.2], against 38.7% for
  v3n 7500.
- DR only (1024 episodes): ftA 10000 reached 89.6% ± 1.9, against 78.1% for v3n 7500.

The numbers come from `../eval/stress_2048ep_summary.txt` and `../eval/dr_only_1024ep_summary.txt` and were not
re-measured here.

## 5. Differences between the team repo and what trained ftA 10000

1. **Missing from the team tarball** (supplied by this overlay): the V3 and late-start task registration, the
   `pyproject.toml` globs, the v3n8 and v3n data and recipes, the two preparation reports and `make_late_start.py`.
   With these added, `tasks/reorient/wuji-mjlab` matches the training bundle in all 640 files.
2. **Not in any file**: the ftA override `first_frame_hold_prob=0.4` (task default 0.15). It affects training
   only (section 4).
3. **The team's `verify_handoff.py` fails after the overlay**, by design: it stops at the first file the overlay
   replaces (`Mismatch: tasks/reorient/wuji-mjlab/pyproject.toml`). Run it before applying the overlay. Afterwards,
   use `smoke_test.py`'s `handoff` check: 1,219 files as shipped plus the 2 replaced ones.
4. **Stale status text in the team tarball**: `README_HANDOFF.md` and `HANDOFF_MANIFEST.json` say "candidate
   references only; no training started". That was true on 2026-12-01. This policy was trained afterwards.
5. **Platform**: ftA was trained on RunPod (Linux, CUDA builds torch 2.7.1+cu126 and warp-lang 1.19.0+cu12,
   mujoco 3.11.0, mjlab 1.6.0, rsl-rl-lib 5.4.2; `cloud/setup_pod.sh`, internal, not shipped; provenance only). Its evaluation ran on GPU. The smoke test
   and the release traces are CPU runs (macOS arm64). They reproduce each other exactly, but GPU and CPU physics
   are not bit-identical.
6. **Deploy tooling on the team branch is set up for an older policy.** As it stands, it would not export a correct
   bundle for this one. This overlay does not touch it.
   - `tasks/pen_spin/policies/clip002_004_dr_scratch/deploy/contract.json` was exported for task
     `OrcaHandV1_PenSpin_Continuous002004_DR` (the pre-lab task).
   - `tasks/pen_spin/deploy/export_bundle.py` defaults to that task and forces
     `recipe_path=…/orcahand_v1_continuous_single_axis__<clip>.json`. That is the original-timing clip, not the
     v3n8 reference, and its clip group is not under the lab task's `clips_root`, so it would not load the v3n8
     clip.
   - The script writes `joints.ctrl_range_rad` from the MJCF actuator ctrlrange. For the lab task that is the
     measured hard range. This policy's targets are clamped to `profile.json` `command_range_rad`, which is the
     usable range minus 1° on each side.
   - Use the release's `../policy/` exports and `../docs/POLICY_IO.md` instead.

## 6. Verify this folder

```bash
cd <release>/overlay && shasum -a 256 -c SHA256SUMS
```

## 7. Licence

wuji-mjlab (`tasks/reorient/wuji-mjlab`) is licensed under the Apache License 2.0. `LICENSE.wuji-mjlab` and
`NOTICE.wuji-mjlab` in this folder are byte-identical copies of its `LICENSE` and `NOTICE`.

`pyproject.toml` and `config/.../__init__.py` are modified files of wuji-mjlab (Apache-2.0); `pyproject.toml` adds
3 package-data globs, `__init__.py` adds the V3/v3n8 registration loop. Their full paths are
`tasks/reorient/wuji-mjlab/pyproject.toml` and
`tasks/reorient/wuji-mjlab/src/wuji_mjlab/tasks/pen_spin/config/orcahand_v1_lab20261130/__init__.py`. Compared
with the team tarball's copies (sha256 in the `team_tarball_sha256` column of `OVERLAY_FILES.tsv`),
`pyproject.toml` only adds the 3 globs and `__init__.py` only adds the loop and its `from pathlib import Path`
import. The two files carry no change notice of their own because they must stay byte-identical to the training
bundle (`apply_overlay.sh` checks them against `training_snapshot_wuji-mjlab.sha256`); this section is that notice.

