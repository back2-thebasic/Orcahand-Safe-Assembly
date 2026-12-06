# PenSpin simulation

Watch the [demo recording](demo_video.mov) or run the **ftA 10000** policy in MuJoCo. The policy runs on the CPU and tracks the **v3n8 clip_002** reference.

Run these commands from the repository root in a separate Python 3.11 environment. This demo uses a different MuJoCo version from the other demos.

```bash
python -m pip install -r videos/PenSpin/requirements.txt
mjpython videos/PenSpin/play.py
```

On Linux, use `python` in place of `mjpython`. The viewer loads its scene from `tasks/pen_spin/training/handoff_20261201/training_workspace.tar.gz` in the same repository.

To check one simulated episode without opening a window, run the following command.

```bash
python videos/PenSpin/play.py --headless
```
