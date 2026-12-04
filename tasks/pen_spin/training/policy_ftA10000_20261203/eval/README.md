# Evaluation summaries (2026-12-03)

These summaries cover every 500-iteration checkpoint of the three fine-tuning runs, plus the starting point v3n 7500. They were used to choose ftA 10000. All episodes start the clip at source 0.8 s, which is v3n frame 64, the first frame of the v3n8 reference, after a 1.0 s hold at that pose. Episodes ran on a GPU (RTX 3080) with a CUDA build of the same simulator.

Runs:

| Run | Settings | Hardware |
|---|---|---|
| ft0 | task defaults (start-hold probability 0.15, residual clip 0.6), 4096 envs | A40 |
| ftA | start-hold probability 0.4, 4096 envs | A40 |
| ftB2k | start-hold probability 0.4, residual clip 0.8, 2048 envs | RTX 3080 |

All runs started from v3n 7500 and trained on the v3n8 task.

How an episode is scored:
- Failure is checked when the termination manager runs. It is the pen centre leaving 5 cm, or the shaft axis leaving 60°, in the palm frame.
- A failure during the 1 s hold is reported as `holdF`.
- Success means reaching the end of the reference without a failure.

| File | Test | Episodes per checkpoint |
|---|---|---|
| `stress_2048ep_summary.txt` | **Stress**: training configuration with physics randomization, observation noise and the disturbance curriculum at full strength (pen pushes, fingertip pushes, action masking, reset noise). | 2 seeds (31, 32) × 1024 = 2048 |
| `dr_only_1024ep_summary.txt` | **Randomization only**: the same configuration with the disturbance curriculum held at 0 (no pushes, masking or reset noise). | seed 41 × 1024 |

Columns in the stress file:
- success with its Wilson 95 % CI;
- `holdF`, the start-hold failure rate;
- success among episodes that survived the hold, with its CI;
- mean progress through the clip;
- the per-seed success rate.

The stress file also lists paired McNemar comparisons. These pair the same seed and the same env index. Each checkpoint is compared with its run's 7500 reference: for ft0 and ftA that is v3n 7500 with the task default residual clip; for ftB2k it is the same weights scored with clip 0.8. Each is also compared with the best checkpoint.

How to read the numbers:
- **Stress success.** The top group is ft0 8500, ftA 9000 and ftA 10000, all at 47.0 %. v3n 7500 scores 38.7 %, and the improvement over it is significant for all three (paired McNemar p ≤ 3e-13; ftA 10000: p = 7e-14).
- **Randomization only.** ftA 10000 scores 89.6 %, the same as the best within noise. Its start-hold failure rate is 0.1 %. v3n 7500 scores 78.1 %.
- **Broken checkpoints.** ft0 12000 and ftB2k 13500, 14000 and 14100 score 0 %; they sit in training collapses. ft0 12300 and ftB2k 10000 are degraded.
- **Paired statistics.** Paired statistics are valid only between results from the same device, seed and env count. Simulations on the CPU and the GPU with the same seed draw different random streams.
