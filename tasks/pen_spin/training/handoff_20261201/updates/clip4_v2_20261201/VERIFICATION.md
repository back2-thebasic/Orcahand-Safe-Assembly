# Update verification — 2026-12-01

- Compared the live source files with the original handoff manifest. Seven previously included files changed; the tool-side clip4 copy is newly added. Clip2 and measured profiles are unchanged.
- Both latest clip4 NPZ copies match the generator report: SHA256 `8b3ee114d5621ec2da443d4532c62b1123b1f24021b449b1a0527a048d858e53`.
- Applied the update to the independently extracted original workspace, separate from the live source tree. Pre-application validation passed, and the resulting 1,223 manifest entries passed file size/SHA256 verification.
- Post-application viewer `--clip both --check` passed: clip2 658 frames / 13.14 s; clip4 846 frames / 16.90 s; sampled FK errors below 5e-8 m.
- Rechecked the already updated workspace successfully. Dry-run checks do not write workspace files.

No generator was rerun, no live source reference was modified, no new dynamics audit was performed and no RL training was started. Penetration and speed/acceleration values in the README are attributed to the latest generation report; they are not new independent dynamics-validation results.
