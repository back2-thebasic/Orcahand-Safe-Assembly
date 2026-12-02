"""v2 references (clip_002 default, or pass clip_004): original timing (the training actuator model enforces speed/acceleration)
and a second supporting finger wherever the 2026-11-30 repair leaves one finger on the pen.

Starts from the measured-range, collision-repaired geometry of sim2real_20261130 and writes a
separate clip group; the 2026-11-30 references and the older references are left untouched.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
V1 = HERE.parent / 'sim2real_20261130'
sys.path.insert(0, str(V1))
import prepare_references as P  # noqa: E402

CLIP = sys.argv[1] if len(sys.argv) > 1 else 'clip_002'
GROUP = 'orcahand_v1_lab20261130_v2'
DATA = P.TRAIN / 'data/sim2real_20261130_v2'
CATALOG = DATA / 'clips' / GROUP
TOUCH_M = 0.002
SECOND_DEPTH_M = 0.0005
SMOOTH_FRAMES = 3.0
# Same simulation tolerances as the 2026-11-30 preflight.
MAX_FINGER_PEN_M, MAX_PEN_HAND_M = 0.001, 0.003
POLISH_WINDOW = math.radians(4)
SPREAD_FRAMES, POLISH_ROUNDS, DELTA_SMOOTH_FRAMES = 6, 10, 1.5
ACC_CAP = 4.0


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finger_of(name):
    return name.split('_')[1]


def main():
    profile = json.loads((P.DATA / 'profile.json').read_text())
    folder = P.TASK / f'data/demo_repair/results/trajectory/02_continuous_single_axis__{CLIP}'
    with np.load(folder / 'reference.npz', allow_pickle=False) as f:
        old = {k: f[k].copy() for k in f.files}
    old_report = json.loads((folder / 'repair.json').read_text())['frames']
    with np.load(V1 / f'{CLIP}_geometry.npz', allow_pickle=False) as f:
        xs = f['xs'].copy()
    lo, hi = np.array([j['command_range_rad'] for j in profile['joints']]).T
    m = mujoco.MjModel.from_xml_path(str(folder / 'scene.xml'))
    for i, lim in enumerate(np.array([j['hard_range_rad'] for j in profile['joints']])):
        m.jnt_range[m.actuator_trnid[i, 0]] = lim
        m.actuator_ctrlrange[i] = lim
    prob = P.Repair(m, lo, hi)
    prob.collision_weight = 20000.
    prob.collision_allowance = 0.00025
    gravity = np.r_[-m.opt.gravity * m.body_mass[prob.pen_body], np.zeros(3)]
    distal = [i for i, n in enumerate(prob.names) if (n.endswith('_ip') and 'thumb' not in n) or n == 'right_thumb_dp']
    frames = len(xs)
    added, before, after = {}, [], []

    def touching(k, x):
        prob.set_frame({}, old['object_pose_w'][k], x[:16], x, wrench=gravity)
        dist, push, _ = prob.pose(x)
        fingers = {finger_of(prob.names[i]) for i in range(len(prob.names)) if dist[i] < TOUCH_M}
        return fingers, dist, push

    desired = []
    for k in range(frames):
        fingers, dist, push = touching(k, xs[k])
        before.append(len(fingers))
        targets = dict()
        for n in old_report[k]['targets']:
            i = prob.names.index(n)
            targets[n] = dict(depth=float(np.clip(-dist[i], 0.0001, 0.0008)), push=push[i].copy())
        desired.append(targets)
        if len(fingers) >= 2:
            after.append(len(fingers))
            continue
        for i in sorted(distal, key=lambda i: dist[i]):
            if len({finger_of(n) for n in targets}) >= 2:
                break
            if finger_of(prob.names[i]) not in {finger_of(n) for n in targets}:
                targets[prob.names[i]] = dict(depth=SECOND_DEPTH_M, push=push[i].copy())
        # Move toward the extra contact gradually: a finger swinging in by 20 deg
        # in one frame sweeps through the pen once the trajectory is smoothed.
        prev = xs[max(added)] if added else xs[k]
        step = np.r_[np.ones(16) * math.radians(4), np.ones(3) * .003, np.ones(3) * math.radians(3)]
        box_lo = np.r_[lo, -np.ones(3) * .03, -np.ones(3) * math.radians(15)]
        box_hi = np.r_[hi, np.ones(3) * .03, np.ones(3) * math.radians(15)]
        prob.set_frame(targets, old['object_pose_w'][k], xs[k][:16], prev, wrench=gravity)
        prob.lower = np.minimum(np.maximum(box_lo, prev - step), box_hi)
        prob.upper = np.maximum(np.minimum(box_hi, prev + step), box_lo)
        prob.lower, prob.upper = np.minimum(prob.lower, prob.upper), np.maximum(prob.lower, prob.upper)
        fit = least_squares(prob.residuals, np.clip(prev, prob.lower, prob.upper),
                            bounds=(prob.lower, prob.upper), diff_step=1e-3, max_nfev=200,
                            ftol=1e-6, xtol=1e-6, gtol=1e-6)
        prob.pose(fit.x)
        if prob.collision_depths().max(initial=0) <= 0.001:
            xs[k] = fit.x
            added[k] = sorted(targets)
        after.append(len(touching(k, xs[k])[0]))
        if k % 25 == 0:
            print(k, '/', frames, 'targets', sorted(targets), 'fingers', after[-1], flush=True)

    # Re-optimised frames sit next to untouched ones; without smoothing the joint
    # acceleration peaks at ~80x the measured nominal.
    q = np.clip(gaussian_filter1d(xs[:, :16], SMOOTH_FRAMES, axis=0, mode='nearest'), lo, hi)
    pen = np.concatenate([old['object_pose_w'][:, :3] + xs[:, 16:19],
                          P.to_wxyz(P.Rotation.from_rotvec(xs[:, 19:22]) * P.to_rot(old['object_pose_w'][:, 3:]))], axis=1)
    def depths(k, x):
        fingers, dist, _ = touching(k, x)
        return fingers, float(prob.collision_depths().max(initial=0)), float(-min(0.0, dist.min()))

    polished = set()
    bump = np.hanning(2 * SPREAD_FRAMES + 3)[1:-1]
    for polish_round in range(POLISH_ROUNDS):
        dq, dpen = np.zeros_like(q), np.zeros((frames, 6))
        for k in range(frames):
            x = np.r_[q[k], xs[k, 16:]]
            _, fp, ph = depths(k, x)
            window_q = POLISH_WINDOW * (1 + 4 * min(1.0, max(0.0, ph - MAX_PEN_HAND_M) / 0.004))
            if fp <= MAX_FINGER_PEN_M and ph <= MAX_PEN_HAND_M:
                continue
            prob.set_frame(desired[k], old['object_pose_w'][k], q[k], x, wrench=gravity)
            prob.lower[:16] = np.maximum(lo, q[k] - window_q)
            prob.upper[:16] = np.minimum(hi, q[k] + window_q)
            prob.lower[16:] = xs[k, 16:] - np.r_[np.ones(3) * .003, np.ones(3) * math.radians(2)]
            prob.upper[16:] = xs[k, 16:] + np.r_[np.ones(3) * .003, np.ones(3) * math.radians(2)]
            fit = least_squares(prob.residuals, np.clip(x, prob.lower, prob.upper), bounds=(prob.lower, prob.upper),
                                diff_step=1e-3, max_nfev=200, ftol=1e-6, xtol=1e-6, gtol=1e-6)
            for j, w in zip(range(k - SPREAD_FRAMES, k + SPREAD_FRAMES + 1), bump):
                if 0 <= j < frames:
                    # Largest correction wins, so overlapping bumps never exceed a single fix.
                    for arr, delta in ((dq, fit.x[:16] - q[k]), (dpen, fit.x[16:] - xs[k, 16:])):
                        arr[j] = np.where(np.abs(w * delta) > np.abs(arr[j]), w * delta, arr[j])
            polished.add(k)
        if not dq.any() and not dpen.any():
            break
        # Neighbouring fixes disagree; smooth them and let the next round finish any residual depth.
        q = np.clip(q + gaussian_filter1d(dq, DELTA_SMOOTH_FRAMES, axis=0, mode='nearest'), lo, hi)
        xs[:, 16:] += gaussian_filter1d(dpen, DELTA_SMOOTH_FRAMES, axis=0, mode='nearest')
    polished = sorted(polished)
    pen = np.concatenate([old['object_pose_w'][:, :3] + xs[:, 16:19],
                          P.to_wxyz(P.Rotation.from_rotvec(xs[:, 19:22]) * P.to_rot(old['object_pose_w'][:, 3:]))], axis=1)
    finger_pen, pen_hand, final = 0.0, 0.0, []
    for k in range(frames):
        fingers, fp, ph = depths(k, np.r_[q[k], xs[k, 16:]])
        final.append(len(fingers))
        finger_pen, pen_hand = max(finger_pen, fp), max(pen_hand, ph)
    dt = float(old['frame_dt'])
    slopes = np.abs([j['rad_per_tick'] for j in profile['joints']])
    # Spikes come from single-frame joint jumps where the second finger closes.
    # Smooth only the offending joint, in a short window, and only as far as the
    # penetration tolerances allow.
    ratio = np.abs(q[2:] - 2 * q[1:-1] + q[:-2]) / (dt ** 2) / (5000 * slopes)
    win = np.hanning(25); win /= win.sum()
    rejected = np.zeros_like(ratio, dtype=bool)
    for _ in range(2000):
        masked = np.where(rejected, 0.0, ratio)
        f, j = np.unravel_index(int(masked.argmax()), masked.shape)
        if masked[f, j] <= ACC_CAP:
            break
        rejected[max(0, f - 2):f + 3, j] = True
        a, b = max(0, f + 1 - 12), min(frames, f + 1 + 13)
        smooth = np.convolve(np.pad(q[:, j], 12, mode='edge'), win, mode='same')[12:-12]
        taper = np.zeros(frames)
        taper[a:b] = np.hanning(2 * 12 + 3)[1:-1][a - (f + 1 - 12):b - (f + 1 - 12)]
        trial = q[:, j] + taper * (smooth - q[:, j])
        worst_fp = worst_ph = 0.0
        for k in range(a, b):
            prob.pen_pos0, prob.pen_rot0 = pen[k, :3], P.to_rot(pen[k, 3:])
            prob.d.qpos[prob.qadr] = q[k]; prob.d.qpos[prob.qadr[j]] = trial[k]
            prob.d.qpos[prob.pen_q:prob.pen_q + 7] = pen[k]
            mujoco.mj_kinematics(m, prob.d)
            dist = prob.dist(prob.d)[0]
            worst_fp = max(worst_fp, float(prob.collision_depths().max(initial=0)))
            worst_ph = max(worst_ph, float(-min(0.0, dist.min())))
        if worst_fp <= MAX_FINGER_PEN_M and worst_ph <= MAX_PEN_HAND_M:
            q[:, j] = trial
            ratio = np.abs(q[2:] - 2 * q[1:-1] + q[:-2]) / (dt ** 2) / (5000 * slopes)
            rejected[:, j] = False
    q = np.clip(q, lo, hi)
    wrist = np.repeat(old['wrist_pose_w'][0:1], frames, axis=0)
    original_names = list(old['link_names'])
    rename = {'right_palm': 'right_palm_link'}
    for i, f in enumerate(('thumb', 'index', 'middle', 'ring', 'pinky'), 1):
        for j, part in enumerate(('mp', 'pp', 'ip', 'dp') if i == 1 else ('mp', 'pp', 'ip'), 1):
            rename[f'right_{f}_{part}'] = f'right_finger{i}_link{j}'
    links = ['right_palm_link'] + [f'right_finger{i}_link{j}' for i in range(1, 6) for j in range(1, 5 if i == 1 else 4)]
    ordered = [original_names.index(next(n for n in original_names if rename.get(n) == key)) for key in links]
    bodyids = [m.body(n).id for n in original_names]
    finger_pen = pen_hand = 0.0
    for k in range(frames):
        prob.pen_pos0, prob.pen_rot0 = pen[k, :3], P.to_rot(pen[k, 3:])
        prob.d.qpos[prob.qadr] = q[k]
        prob.d.qpos[prob.pen_q:prob.pen_q + 7] = pen[k]
        mujoco.mj_kinematics(m, prob.d)
        dist = prob.dist(prob.d)[0]
        fp, ph = float(prob.collision_depths().max(initial=0)), float(-min(0.0, dist.min()))
        finger_pen, pen_hand = max(finger_pen, fp), max(pen_hand, ph)
    linkpos = []
    for row in q:
        prob.d.qpos[prob.qadr] = row
        mujoco.mj_kinematics(m, prob.d)
        linkpos.append(prob.d.xpos[bodyids][ordered].copy())

    vel = np.diff(q, axis=0) / dt
    acc = np.diff(vel, axis=0) / dt
    CATALOG.mkdir(parents=True, exist_ok=True)
    path = CATALOG / f'{CLIP}.npz'
    np.savez_compressed(path, reference_qpos=q.astype(np.float32), wrist_pose_w=wrist.astype(np.float32),
                        object_pose_w=pen.astype(np.float32), link_pos_w=np.array(linkpos, dtype=np.float32))
    entry = dict(clip_id=CLIP, file=path.name, sha256=sha(path))
    index_path, refs_path = CATALOG / 'index.json', DATA / 'references.json'
    entries = {e['clip_id']: e for e in json.loads(index_path.read_text())['clips']} if index_path.is_file() else {}
    entries[CLIP] = entry
    P.write_json(index_path, dict(schema='wuji_pen_spin_clips:1', group_id=GROUP,
        group_name='OrcaHand measured 2026-11-30 v2: original timing, second supporting finger',
        frame_dt=dt, clip_count=len(entries), clips=[entries[c] for c in sorted(entries)]))
    refs = json.loads(refs_path.read_text())['clips'] if refs_path.is_file() else {}
    refs[CLIP] = dict(frames=frames, duration_s=(frames - 1) * dt, time_scale=1.0, sha256=entry['sha256'])
    P.write_json(refs_path, dict(schema='orcahand.lab-references.v1', clips=dict(sorted(refs.items()))))
    report = dict(
        clip=CLIP, frames=frames, duration_s=(frames - 1) * dt,
        source_geometry=str(V1 / f'{CLIP}_geometry.npz'), output_sha256=entry['sha256'],
        single_finger_frames_before=int(sum(b <= 1 for b in before)),
        single_finger_frames_after_reoptimisation=int(sum(a <= 1 for a in after)),
        single_finger_frames_final=int(sum(a <= 1 for a in final)),
        reoptimized_frames=len(added),
        smoothing_sigma_frames=SMOOTH_FRAMES,
        penetration_polished_frames=polished,
        max_interfinger_penetration_mm=1000 * finger_pen,
        max_pen_hand_penetration_mm=1000 * pen_hand,
        max_velocity_ratio_to_nominal_1900=float(np.max(np.abs(vel) / (1900 * slopes))),
        max_acceleration_ratio_to_nominal_5000=float(np.max(np.abs(acc) / (5000 * slopes))),
        added_targets={str(k): v for k, v in added.items()},
    )
    P.write_json(HERE / f'{CLIP}_v2_report.json', report)
    print({k: v for k, v in report.items() if k != 'added_targets'})


if __name__ == '__main__':
    main()
