# Applied update: clip4 V2 — 2026-12-01

The clip4 V2 data, generator and catalogs have been updated. Both runtime and tool-side copies now contain clip4 with SHA256 8b3ee114d5621ec2da443d4532c62b1123b1f24021b449b1a0527a048d858e53. Clip2 is unchanged.

The latest generation report records maximum finger penetration 0.962 mm and pen/hand penetration 2.994 mm (within the original 1 mm / 3 mm geometry tolerances). It also records reference speed 1.274 times and acceleration 12.959 times nominal limits. No new dynamics audit or RL training was run for this update. Earlier review_20261201 reports concern the previous clip4 hash and remain historical evidence, not validation of this new clip4. The registered V2 training task still selects clip2 only.

The original frozen handoff notes follow for context; their old clip4 results and partial tool-side data description predate this update.

---

# Pen-spin training handoff — 2026-12-01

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
