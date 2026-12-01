# Handoff verification — 2026-12-01

Verified on macOS with the existing Python 3.11 environment. The archive was extracted to a new workspace, separate from the original source directories.

- Archive SHA256 matched `SHA256SUMS`.
- All 1,221 manifest entries passed file size and SHA256 verification.
- V2 reference viewer `--clip both --check` passed: clip2 has 658 frames / 13.14 s; clip4 has 846 frames / 16.90 s. Sampled forward-kinematics errors were below 5e-8 m.
- Imports were explicitly directed to the extracted source. Both V1 and V2 clip2 environment configurations resolved their recipes and verified reference hashes using paths inside the extracted workspace.
- The included measured hand model compiled: 16 position coordinates and 16 actuators.

These checks establish file integrity, loading, configuration resolution and model asset completeness for the checked paths. They do not establish dynamic feasibility, successful policy behavior, or Linux/CUDA compatibility. No RL training was started. Read the included demonstration reviews before beginning experiments.
