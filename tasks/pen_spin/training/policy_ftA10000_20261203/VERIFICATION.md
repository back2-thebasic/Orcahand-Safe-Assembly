# Release verification — 2026-12-03

The final independent check of the whole package is being completed and will replace this file in a follow-up commit on this branch.

Already included, and each run on macOS arm64 (CPU) when the files were generated:

- `policy/EXPORT_VERIFICATION.md`: TorchScript, ONNX (onnxruntime 1.32) and numpy exports compared against the original policy on 1704 observation vectors. TorchScript at batch 1 is bit-identical; the others agree to within 1e-4.
- `docs/POLICY_IO.md` section 6: every observation term recomputed independently from raw MuJoCo state and from the reference clip, for a full nominal episode (worst difference 1.2e-7).
- `rollouts/tools/verify_traces.py`: an independent numpy re-check of every trace. The traces are bit-identical across four generations.
- `demonstration/verification.json`: the reference conventions checked against the running environment.
- `overlay/TEST_LOG.md`: the overlay applied to a fresh extraction of the team training workspace. It reproduces this release's traces bit for bit.
- `SHA256SUMS` at the top level and in each folder: `shasum -a 256 -c SHA256SUMS`.
