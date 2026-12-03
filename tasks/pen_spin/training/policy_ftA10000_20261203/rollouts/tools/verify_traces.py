"""Independent numpy re-check of the rollout traces (no mjlab, no torch): frames, axes, errors, observation layout,
action processing, timing and the CSV export.

    python verify_traces.py [../nominal_seed7.npz ../stress_seed*.npz]

Exits with status 1 if any check exceeds its tolerance. Quaternions are compared as rotations (the sign is not
canonical across files).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def quat_mul(a, b):
  aw, ax, ay, az = np.moveaxis(a, -1, 0)
  bw, bx, by, bz = np.moveaxis(b, -1, 0)
  return np.stack((aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                   aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw), axis=-1)


def quat_conj(q):
  return np.concatenate((q[..., :1], -q[..., 1:]), axis=-1)


def quat_apply(q, v):
  w, xyz = q[..., :1], q[..., 1:]
  t = 2.0 * np.cross(xyz, v)
  return v + w * t + np.cross(xyz, t)


def rot_deg(q1, q2):
  """Rotation angle between q1 and q2 via atan2 (arccos near 1 is too coarse for float32 data)."""
  d = quat_mul(quat_conj(q1), q2)
  return np.degrees(2 * np.arctan2(np.linalg.norm(d[..., 1:], axis=-1), np.abs(d[..., 0])))


def bounded(pos, quat):
  tmpl = np.array([[0.10, 0, 0], [-0.10, 0, 0]])
  pts = pos[:, None] + quat_apply(np.repeat(quat[:, None], 2, 1), np.broadcast_to(tmpl, (len(pos), 2, 3)))
  return (0.15 * np.tanh(pts / 0.15)).reshape(len(pos), 6)


def verify(path: Path) -> bool:
  d = np.load(path)
  a = {k: d[k] for k in d.files}
  meta = json.loads(str(a['meta']))
  cols = json.loads(str(a['columns']))
  T = len(a['step'])
  res = {}
  X = np.array([1.0, 0, 0])
  pq, pp = a['palm_quat_w'], a['palm_pos_w']
  res['pen_pos_palm from world (m)'] = np.abs(quat_apply(quat_conj(pq), a['pen_pos_w'] - pp) - a['pen_pos_palm']).max()
  res['pen_quat_palm from world (deg)'] = rot_deg(quat_mul(quat_conj(pq), a['pen_quat_w']), a['pen_quat_palm']).max()
  res['ref_pen_pos_w from palm (m)'] = np.abs(pp + quat_apply(pq, a['ref_pen_pos_palm']) - a['ref_pen_pos_w']).max()
  res['ref_pen_quat_w from palm (deg)'] = rot_deg(quat_mul(pq, a['ref_pen_quat_palm']), a['ref_pen_quat_w']).max()
  res['pen_axis_palm (unit)'] = np.abs(quat_apply(a['pen_quat_palm'], X) - a['pen_axis_palm']).max()
  res['ref_pen_axis_palm (unit)'] = np.abs(quat_apply(a['ref_pen_quat_palm'], X) - a['ref_pen_axis_palm']).max()
  ang = np.degrees(np.arctan2(np.linalg.norm(np.cross(a['pen_axis_palm'], a['ref_pen_axis_palm']), axis=1),
                              np.sum(a['pen_axis_palm'] * a['ref_pen_axis_palm'], 1)))
  res['axis_err_deg (deg)'] = np.abs(ang - a['axis_err_deg']).max()
  res['pos_err_cm (cm)'] = np.abs(np.linalg.norm(a['pen_pos_palm'] - a['ref_pen_pos_palm'], axis=1) * 100
                                  - a['pos_err_cm']).max()
  obs = np.concatenate((a['obs_motion'], a['obs_joint_pos'], a['obs_joint_vel'], a['obs_object_pose'],
                        a['obs_last_action']), 1)
  res['obs_raw = concat of terms'] = np.abs(obs - a['obs_raw']).max()
  mot = np.concatenate((a['obs_motion_joint_pos_ref'], a['obs_motion_pen_axis_points_ref'],
                        a['obs_motion_link_pos_ref'].reshape(T, -1)), 1)
  res['obs_motion = concat of parts'] = np.abs(mot - a['obs_motion']).max()
  lay = [(o['term'], o['start'], o['stop']) for o in meta['observation_layout']]
  res['layout 73/16/16/6/16'] = float(lay != [('motion', 0, 73), ('joint_pos', 73, 89), ('joint_vel', 89, 105),
                                              ('object_pose', 105, 111), ('last_action', 111, 127)])
  res['obs_object_pose = bounded(cam_pose_palm)'] = np.abs(bounded(a['cam_pose_palm'][:, :3], a['cam_pose_palm'][:, 3:])
                                                           - a['obs_object_pose']).max()
  res['axis points ref = bounded(ref pose)'] = np.abs(bounded(a['ref_pen_pos_palm'], a['ref_pen_quat_palm'])
                                                      - a['obs_motion_pen_axis_points_ref']).max()
  res['obs_true_pen_axis_points = bounded(pen pose)'] = np.abs(bounded(a['pen_pos_palm'], a['pen_quat_palm'])
                                                               - a['obs_true_pen_axis_points']).max()
  res['last_action = previous raw'] = max(np.abs(a['obs_last_action'][1:] - a['action_raw'][:-1]).max(),
                                          np.abs(a['obs_last_action'][0]).max())
  res['joint_pos obs = qpos_meas + noise'] = np.abs(a['obs_joint_pos'] - a['qpos_meas'] - a['obs_noise_joint_pos']).max()
  res['joint_vel obs = 0.25 (qvel_meas + noise)'] = np.abs(a['obs_joint_vel'] - 0.25 * (a['qvel_meas']
                                                                                      + a['obs_noise_joint_vel'])).max()
  act = meta['action']
  cmd = np.array([j['command_range_rad'] for j in meta['joints']])
  ema = np.zeros(16)
  ema_err, tgt_err = 0.0, 0.0
  masked = a['action_mask']
  for k in range(T):
    clipped = np.clip(act['scale'] * a['action_raw'][k].astype(np.float64), *act['residual_clip'])
    ema = act['ema_alpha'] * clipped + (1 - act['ema_alpha']) * ema
    free = ~masked[k]
    ema_err = max(ema_err, np.abs(ema[free] - a['residual'][k][free]).max(initial=0))
    tgt = np.clip(a['ref_joint_pos'][k] + a['residual'][k], cmd[:, 0], cmd[:, 1])
    tgt_err = max(tgt_err, np.abs(tgt[free] - a['joint_target'][k][free]).max(initial=0))
    ema = np.where(free, ema, a['residual'][k])
  res['residual = EMA_0.5(clip(0.5 raw, +-0.6)) (unmasked)'] = ema_err
  res['joint_target = clip(ref + residual, command range) (unmasked)'] = tgt_err
  res['t_s = 0.02 step'] = np.abs(a['t_s'] - 0.02 * a['step']).max()
  res['ref_step = step - 49'] = np.abs(a['ref_step'] - (a['step'] - 49)).max()
  res['ref_frame = clip(ref_step, 0, 630)'] = np.abs(a['ref_frame'] - np.clip(a['ref_step'], 0, 630)).max()
  res['hold = ref_step < 0'] = float(np.any(a['hold'] != (a['ref_step'] < 0)))
  res['source_s = source_frame/50 - 1.84'] = np.abs(a['source_s'] - (a['source_frame'] / 50 - 1.84)).max()
  slope = np.array([j['rad_per_tick'] for j in meta['joints']])
  off = np.array([j['offset_rad'] for j in meta['joints']])
  res['qpos_meas_ticks = (qpos_meas - offset)/rad_per_tick'] = np.abs((a['qpos_meas'] - off) / slope
                                                                      - a['qpos_meas_ticks']).max()
  res['columns doc covers every key'] = float(set(cols) != set(a) - {'meta', 'columns'})
  # CSV export round trip (%.7g).
  csv = path.with_suffix('.csv')
  with open(csv) as f:
    header = f.readline().strip().split(',')
  tab = np.loadtxt(csv, delimiter=',', skiprows=1)
  c = {h: tab[:, i] for i, h in enumerate(header)}
  jn = [f"{j['training_joint']}.{j['lab_joint']}" for j in meta['joints']]
  csv_err = max(np.abs(c['pen_pos_palm_x'] - a['pen_pos_palm'][:, 0]).max(),
                np.abs(c['cam_pose_palm_qz'] - a['cam_pose_palm'][:, 6]).max(),
                max(np.abs(c[f'joint_target_rad.{n}'] - a['joint_target'][:, i]).max() for i, n in enumerate(jn)),
                np.abs(c['ref_step'] - a['ref_step']).max(), np.abs(c['cam_age_ticks'] - a['cam_age_ticks']).max())
  res['csv vs npz (%.7g rounding)'] = csv_err
  # axis_err_deg: the simulator computes it in float32 with arccos, ~0.02 deg resolution near 0 deg;
  # qpos_meas_ticks: the script used the servo's float32 slope/intercept, meta holds the float64 profile values.
  tol = {'pen_quat_palm from world (deg)': 1e-3, 'ref_pen_quat_w from palm (deg)': 1e-3, 'axis_err_deg (deg)': 0.05,
         'pos_err_cm (cm)': 1e-4, 'csv vs npz (%.7g rounding)': 1e-5,
         'qpos_meas_ticks = (qpos_meas - offset)/rad_per_tick': 1e-3}
  ok = True
  print(f'== {path.name} ({meta["policy_label"]}, {meta["summary"]["outcome"]}, {T} ticks)')
  for k, v in res.items():
    good = v <= tol.get(k, 2e-6)
    ok &= bool(good)
    print(f"  {'ok ' if good else 'BAD'} {k}: {v:.2e}")
  return ok


if __name__ == '__main__':
  paths = [Path(p) for p in sys.argv[1:]] or sorted(HERE.parent.glob('*_seed*.npz'))
  results = [verify(p) for p in paths]
  print('ALL OK' if all(results) else 'SOME CHECKS FAILED')
  sys.exit(0 if all(results) else 1)
