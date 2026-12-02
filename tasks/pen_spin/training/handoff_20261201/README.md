# Pen-spin training handoff — 2026-12-01

[中文交接与上传说明](README.zh-CN.md)

**Latest clip4 V2:** apply [the incremental update](updates/clip4_v2_20261201/README.md) after extracting the base archive. The base archive and the original notes below remain frozen; the update includes repaired clip4 geometry, current code/report, catalogs and workspace manifest. Earlier clip4 dynamics reviews concern the old reference. Read the update for current limitations.

This snapshot contains the modified training code, prepared V1/V2 references, measured hardware profile, source demonstrations, MuJoCo models/meshes, generation tools, and review evidence.

Status: candidate references only. V2 clip2 still exceeds nominal reference acceleration; V2 clip4 also has speed/acceleration and penetration issues. No new policy has been trained. Read the Chinese comparison report before starting experiments.

Extract into a new workspace, then verify:

```bash
tar -xzf training_workspace.tar.gz
cd orcahand_training_workspace
python3 verify_handoff.py
```

Use an existing compatible Python 3.11 training environment. Dependency requirements are in tasks/reorient/wuji-mjlab/requirements-orcahand-train.txt; tested package versions are in HANDOFF_MANIFEST.json. Linux CUDA compatibility must be checked on the training machine. No virtual environment or driver is bundled.

Install the included source as editable (no training):

```bash
python -m pip install --no-deps -e tasks/reorient/wuji-mjlab
python tasks/pen_spin/training/sim2real_20261130_v2/view_reference.py --clip both --check
```

For a native macOS window use mjpython in the activated environment:

```bash
mjpython tasks/pen_spin/training/sim2real_20261130_v2/view_reference.py --clip both --speed 1
```

On Linux with a local display use python instead of mjpython. A headless SSH session should use --check or an appropriate display setup.

Main entry points:

- Candidate V2 task: OrcaHandV1_PenSpin_Lab20261130v2_Clip2_DR. PPO/rewards/DR inherit the previous configuration. No V2 clip4/joint task is registered.
- Runtime data: tasks/reorient/wuji-mjlab/src/wuji_mjlab/tasks/pen_spin/data/sim2real_20261130_v2/.
- V2 generator: tasks/pen_spin/training/sim2real_20261130_v2/prepare_v2.py. Running it changes generated references; it does not train a policy.
- V2 review: tasks/pen_spin/training/sim2real_20261130_v2/review_20261201/COMPARISON.zh-CN.md.
- V1 readiness: tasks/pen_spin/training/sim2real_20261130/demonstration_readiness.json.

V2 generation depends on V1 geometry and tools; retain the extracted tree. The data/ directory beside the V2 generator is a partial copied snapshot containing only clip2; the runtime directory above contains both clips.

Legacy policy weights and videos are not included. The legacy compiled scene and contract are included because reference viewing/generation uses them. The archive has no nested Git repository; upstream LICENSE/NOTICE files are retained. New training outputs and later demonstration edits belong to the teammate's workspace, not this frozen archive.
