import argparse
from pathlib import Path
from queue import Empty, SimpleQueue
import time

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parent
CASES = {
    'intentional_collision': (290, 15),
    'index_middle_crossing': (80, 5),
    'thumb_index_pinch': (110, 10),
    'thumb_middle_pinch': (110, 10),
    'open': (80, 5),
    'fist': (80, 5),
    'spread': (80, 5),
    'assembly_like_synthetic': (80, 5),
    'adaptive_analytical_replay': (80, 5),
    'retarget-session-01': (80, 5),
    'retarget-session-02': (80, 5),
    'retarget-session-03': (80, 5),
}
MODES = ('off', 'on')
COLORS = ((1.0, 0.64, 0.43, 1.0), (0.61, 0.84, 1.0, 1.0))


def build_scene(azimuth):
    spec = mujoco.MjSpec.from_file(str(ROOT / 'model/scene.xml'))
    angle = np.deg2rad(azimuth)
    screen_right = np.array([np.sin(angle), -np.cos(angle), 0.0])
    for mode, offset in zip(MODES, (0.115, -0.115)):
        hand = mujoco.MjSpec.from_file(str(ROOT / 'model/right.xml'))
        frame = spec.worldbody.add_frame(pos=offset * screen_right)
        spec.attach(hand, prefix=f'{mode}_', frame=frame)
    model = spec.compile()
    for geom in range(model.ngeom):
        body = model.body(int(model.geom_bodyid[geom])).name.partition('_')[2]
        if not body.startswith(('right_palm', 'right_thumb', 'right_index',
                                'right_middle', 'right_ring', 'right_pinky')):
            model.geom_rgba[geom, 3] = 0
            model.geom_matid[geom] = -1
        if model.geom_group[geom] == 2 and body.startswith(('right_index', 'right_middle')):
            model.geom_matid[geom] = -1
            model.geom_rgba[geom] = ((0.24, 0.53, 0.74, 1) if body.startswith('right_index')
                                     else (0.85, 0.50, 0.26, 1))
    return model, screen_right


def apply_frame(model, data, addresses, qpos):
    data.qpos[addresses] = qpos
    mujoco.mj_forward(model, data)


def draw_labels(scene, positions, clearance):
    scene.ngeom = 0
    for mode, position, value, color in zip(MODES, positions, clearance, COLORS):
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LABEL, np.zeros(3), position,
                            np.eye(3).ravel(), np.asarray(color))
        geom.label = f'{mode.upper()}  {1000 * value:.2f} mm'
        scene.ngeom += 1


def show(model, data, addresses, qpos, times, clearance, screen_right, args):
    from mujoco import viewer

    start = int(np.clip(np.searchsorted(times, args.start), 0, len(times) - 1))
    frame, paused = start, False
    deadline = time.monotonic()
    keys = SimpleQueue()
    apply_frame(model, data, addresses, qpos[frame])
    palms = np.array([data.body(f'{mode}_right_palm').xpos for mode in MODES])
    label_positions = palms + [0, 0, 0.19] - 0.045 * screen_right
    print('Left: Safety ON | Right: Safety OFF | Labels show measured clearance.')
    print('Space pause/resume | Left/right step | R restart')
    with viewer.launch_passive(model, data, key_callback=keys.put) as view:
        with view.lock():
            view.cam.azimuth, view.cam.elevation = CASES[args.case]
            view.cam.distance = 0.55
            view.cam.lookat[:] = palms.mean(axis=0) + [0, 0, 0.085]
        view.set_texts((None, None, f'{args.case.replace("_", " ")}\nTarget clearance: {args.distance_mm:g} mm', ''))
        while view.is_running():
            while True:
                try:
                    key = keys.get_nowait()
                except Empty:
                    break
                if key == 32:
                    paused = not paused
                elif key in (262, 263):
                    step = 1 if key == 262 else -1
                    frame = max(0, min(len(times) - 1, frame + step))
                    paused = True
                elif key == 82:
                    frame, paused = start, False
                deadline = time.monotonic()
            with view.lock():
                apply_frame(model, data, addresses, qpos[frame])
                draw_labels(view.user_scn, label_positions, clearance[frame])
            view.sync()
            now = time.monotonic()
            if not paused and now >= deadline:
                if frame == len(times) - 1:
                    paused = True
                else:
                    deadline = now + (times[frame + 1] - times[frame]) / args.speed
                    frame += 1
            time.sleep(0.005)


def main():
    parser = argparse.ArgumentParser(description='Compare the recorded Safety Layer OFF and ON runs.')
    parser.add_argument('--case', choices=CASES, default='intentional_collision')
    parser.add_argument('--distance-mm', type=float, default=3.0, help='Select a recorded safety distance')
    parser.add_argument('--speed', type=float, default=0.5)
    parser.add_argument('--start', type=float, default=0, help='Start time in simulated seconds')
    parser.add_argument('--headless', action='store_true', help='Check all frames without a window')
    args = parser.parse_args()
    if not np.isfinite(args.speed) or args.speed <= 0 or not np.isfinite(args.start):
        parser.error('--speed must be positive and --start must be finite')
    if not np.isfinite(args.distance_mm) or args.distance_mm <= 0:
        parser.error('--distance-mm must be positive and finite')

    recording = ROOT / 'data' / f'{args.distance_mm:g}mm' / f'{args.case}.npz'
    if not recording.is_file():
        parser.error(f'No {args.distance_mm:g} mm recording for {args.case}; use rebuild.py to generate it')
    with np.load(recording, allow_pickle=False) as archive:
        if not np.isclose(archive['safe_distance'].item(), args.distance_mm / 1000, rtol=0, atol=1e-12):
            raise ValueError(f'Safety distance does not match the recording: {recording}')
        times = archive['times']
        names = archive['joint_names']
        qpos = archive['qpos']
        clearance = archive['clearance']
        collisions = archive['collision'].sum(axis=0)
    model, screen_right = build_scene(CASES[args.case][0])
    data = mujoco.MjData(model)
    addresses = np.array([[model.joint(f'{mode}_{name}').qposadr[0] for name in names] for mode in MODES])
    if args.headless:
        for pose in qpos:
            apply_frame(model, data, addresses, pose)
            np.testing.assert_array_equal(data.qpos[addresses], pose)
        print(f'PASS: {args.case}, {args.distance_mm:g} mm target, {len(times)} matched frames; '
              f'collision frames OFF/ON {collisions[0]}/{collisions[1]}, '
              f'ON minimum {1000 * clearance[:, 1].min():.2f} mm.')
        return
    show(model, data, addresses, qpos, times, clearance, screen_right, args)


if __name__ == '__main__':
    main()
