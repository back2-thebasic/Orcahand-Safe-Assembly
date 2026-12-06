# Safety Layer simulation playback

The default recording uses a **3 mm minimum safety distance** for the Safety Layer. MuJoCo shows **Safety ON** on the left and **Safety OFF** on the right. Both hands received the same nominal commands. Each label shows the measured minimum clearance at the current frame.

## Run the viewer

From the repository root, install the playback dependencies in your Python environment.

```bash
python -m pip install -r videos/SafetyLayer/requirements.txt
```

On macOS, launch the viewer with `mjpython`. On Linux, use `python` in place of `mjpython` in the commands below.

```bash
mjpython videos/SafetyLayer/play.py
```

The viewer starts with the `intentional_collision` scenario. Press **Space** to pause or resume, **Left/Right** to step through frames, and **R** to restart the current scenario.

## Switch scenarios

Close the viewer and relaunch it with `--case` followed by the scenario name.

```bash
mjpython videos/SafetyLayer/play.py --case index_middle_crossing
```

- Basic poses — `open`, `fist`, `spread`
- Pinch motions — `thumb_index_pinch`, `thumb_middle_pinch`
- Synthetic tests — `intentional_collision`, `index_middle_crossing`, `assembly_like_synthetic`, `adaptive_analytical_replay`
- Recorded teleoperation — `retarget-session-01`, `retarget-session-02`, `retarget-session-03`

Add `--distance-mm 5` to view the original 5 mm recording for the same scenario.

```bash
mjpython videos/SafetyLayer/play.py --case index_middle_crossing --distance-mm 5
```
