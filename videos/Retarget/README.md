# Retarget playback

Watch the [demo recording](demo_video.mov) or open the synchronized MuJoCo playback. The viewer shows **Ours (Retarget 04)** on the left, the recorded **MediaPipe hand landmarks** in the middle, and **Baseline** on the right.

Run these commands from the repository root in a Python environment for this demo.

```bash
python -m pip install -r videos/Retarget/requirements.txt
mjpython videos/Retarget/play.py
```

On Linux, use `python` in place of `mjpython`. The default is **Safety OFF**. Add `--safety on` to replay **Safety ON**. Press **Space** to pause or resume, **Left/Right** to step through frames, and **R** to restart.
