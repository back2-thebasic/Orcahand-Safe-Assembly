# Latest clip4 V2 update — 2026-12-01

[中文说明](README.zh-CN.md)

Apply this small update **after extracting the original `training_workspace.tar.gz`**. It contains the latest clip4 reference in both runtime and tool-side locations, updated catalogs, generation code and report, and an updated workspace manifest. Clip2 is unchanged. The original 74 MiB archive is retained as the base; downloading that archive alone does not include this update.

From the `handoff_20261201` directory, run:

```bash
# Check the update and the extracted workspace; does not modify files.
python3 updates/clip4_v2_20261201/apply_update.py ./orcahand_training_workspace --check
# Apply the checked files. No training is run.
python3 updates/clip4_v2_20261201/apply_update.py ./orcahand_training_workspace
# Verify the resulting workspace against its updated manifest.
python3 orcahand_training_workspace/verify_handoff.py
```

Use a fresh extraction if existing source/data have been edited. The updater checks dependencies and refuses unexpected file contents before writing. Reapplying the same update is supported.

In a compatible environment, inspect the updated clip:

```bash
cd orcahand_training_workspace
python tasks/pen_spin/training/sim2real_20261130_v2/view_reference.py --clip clip_004 --check
# macOS GUI: use mjpython; Linux GUI: use python with a display.
mjpython tasks/pen_spin/training/sim2real_20261130_v2/view_reference.py --clip clip_004 --speed 1
```

The latest generation report records 846 frames / 16.90 s, maximum interfinger penetration 0.962 mm and pen/hand penetration 2.994 mm, within the original 1 mm / 3 mm geometric tolerances. It also records reference speed up to 1.274 times and acceleration up to 12.959 times nominal motor limits. Geometry repair does not establish dynamic feasibility. No new dynamics audit or RL training was run. Historical review files apply to the previous clip4 hash, not this updated clip. The registered V2 training task still selects clip2; this update does not add a clip4 training task.

Latest clip4 SHA256: `8b3ee114d5621ec2da443d4532c62b1123b1f24021b449b1a0527a048d858e53`.
