import argparse
from pathlib import Path
from queue import Empty, SimpleQueue
import time

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parent
HAND_POSITIONS = (-0.28, 0.28)
FINGER_CHAINS = (
    (0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12),
    (0, 13, 14, 15, 16), (0, 17, 18, 19, 20),
)
CONNECTIONS = tuple((a, b) for chain in FINGER_CHAINS for a, b in zip(chain, chain[1:]))
NEUTRAL = np.array([0.65, 0.79, 0.88, 1.0])
TIP_COLORS = {4: np.array([1.0, 0.53, 0.25, 1.0]), 8: np.array([0.32, 0.83, 1.0, 1.0])}
IDENTITY = np.eye(3).ravel()
ZERO = np.zeros(3)


def build_scene():
    scene_path = ROOT / 'model'
    spec = mujoco.MjSpec.from_file(str(scene_path / 'scene.xml'))
    for index, x in enumerate(HAND_POSITIONS):
        hand = mujoco.MjSpec.from_file(str(scene_path / 'right.xml'))
        frame = spec.worldbody.add_frame(pos=[x, 0, 0])
        spec.attach(hand, prefix=f'h{index}_', frame=frame)
    return spec.compile()


def load_replay(safety):
    with np.load(ROOT / 'replay.npz', allow_pickle=False) as replay:
        times = replay['times']
        joint_names = replay['joint_names']
        qpos = replay[f'qpos_{safety}']
        landmarks = replay['landmarks']
    return times, joint_names, qpos, landmarks


def joint_addresses(model, joint_names):
    return np.array([
        [model.joint(f'h{i}_right_{name}').qposadr[0] for name in joint_names]
        for i in range(len(HAND_POSITIONS))
    ])


def prepare_landmarks(data, raw_landmarks):
    label_positions = [data.body(f'h{i}_right_palm').xpos[0] for i in range(len(HAND_POSITIONS))]
    center_x = sum(label_positions) / len(label_positions)
    # Reorient the input into the Z-up scene and center it between the robot palms.
    relative = raw_landmarks - raw_landmarks[:, :1]
    landmarks = -relative[..., [0, 2, 1]] + [0, 0, 0.16]
    x = landmarks[..., 0]
    x += center_x - (x.min(axis=1, keepdims=True) + x.max(axis=1, keepdims=True)) / 2
    return label_positions, center_x, landmarks


def apply_frame(model, data, addresses, qpos):
    data.qpos[addresses] = qpos
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)


def draw_overlays(scene, points, label_positions, center_x, titles):
    for x, title in zip([label_positions[0], center_x, label_positions[1]], titles):
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LABEL, ZERO,
                            np.array([x, 0, 0.40]), IDENTITY, np.ones(4))
        geom.label = title
        scene.ngeom += 1
    cylinder = mujoco.mjtGeom.mjGEOM_CYLINDER
    for first, second in CONNECTIONS:
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, cylinder, ZERO, ZERO, IDENTITY, NEUTRAL)
        mujoco.mjv_connector(geom, cylinder, 0.0025, points[first], points[second])
        scene.ngeom += 1
    for index, point in enumerate(points):
        geom = scene.geoms[scene.ngeom]
        radius = 0.006 if index in TIP_COLORS else 0.004
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, radius),
                            point, IDENTITY, TIP_COLORS.get(index, NEUTRAL))
        scene.ngeom += 1


def configure_camera(camera, center_x):
    camera.azimuth = 90
    camera.elevation = -20
    camera.distance = 1.03
    camera.lookat[:] = [center_x, 0, 0.19]


def replay_titles(safety):
    suffix = ' + Safety' if safety == 'on' else ''
    return ['Ours' + suffix, 'MediaPipe', 'Baseline' + suffix]


def main():
    parser = argparse.ArgumentParser(description='Replay the recorded ORCA Hand retarget comparison.')
    parser.add_argument('--safety', choices=('off', 'on'), default='off')
    parser.add_argument('--start', type=float, default=0.0, help='Start at recorded input time in seconds')
    parser.add_argument('--speed', type=float, default=1.0, help='Playback speed multiplier')
    parser.add_argument('--headless', action='store_true', help='Check all frames without opening a viewer')
    args = parser.parse_args()
    if not np.isfinite(args.speed) or args.speed <= 0 or not np.isfinite(args.start):
        parser.error('--speed must be positive and --start must be finite')

    times, joint_names, qpos, raw_landmarks = load_replay(args.safety)
    model = build_scene()
    data = mujoco.MjData(model)
    addresses = joint_addresses(model, joint_names)
    mujoco.mj_forward(model, data)
    labels, center, landmarks = prepare_landmarks(data, raw_landmarks)
    titles = replay_titles(args.safety)

    if args.headless:
        scene = mujoco.MjvScene(model, maxgeom=100)
        for frame in range(len(times)):
            apply_frame(model, data, addresses, qpos[frame])
            scene.ngeom = 0
            draw_overlays(scene, landmarks[frame], labels, center, titles)
            np.testing.assert_array_equal(data.qpos[addresses], qpos[frame])
        print(f"PASS: {len(times)} synchronized frames ({' | '.join(titles)}).")
        return

    from mujoco import viewer

    start = min(np.searchsorted(times, args.start), len(times) - 1)
    frame = start
    paused = False
    deadline = time.monotonic()
    keys = SimpleQueue()

    print('Space pause/resume, arrows step, R restart.')
    with viewer.launch_passive(model, data, key_callback=keys.put) as view:
        configure_camera(view.cam, center)
        displayed_frame = None
        while view.is_running():
            while True:
                try:
                    key = keys.get_nowait()
                except Empty:
                    break
                if key == 32:
                    paused = not paused
                    deadline = time.monotonic()
                elif key in (262, 263):
                    paused = True
                    step = 1 if key == 262 else -1
                    frame = max(0, min(len(times) - 1, frame + step))
                elif key == 82:
                    frame = start
                    paused = False
                    deadline = time.monotonic()
            with view.lock():
                if frame != displayed_frame:
                    apply_frame(model, data, addresses, qpos[frame])
                    view.user_scn.ngeom = 0
                    draw_overlays(view.user_scn, landmarks[frame], labels, center, titles)
                    displayed_frame = frame
            view.sync()
            now = time.monotonic()
            if not paused and now >= deadline:
                if frame == len(times) - 1:
                    paused = True
                else:
                    deadline = now + (times[frame + 1] - times[frame]) / args.speed
                    frame += 1
            time.sleep(0.005)


if __name__ == '__main__':
    main()
