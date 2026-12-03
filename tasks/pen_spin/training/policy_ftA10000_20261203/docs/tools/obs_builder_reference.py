#!/usr/bin/env python3
"""Numpy-only reference of the ftA 10000 policy interface: observation in, joint target out.

No mjlab / torch needed. It rebuilds the 127-D observation and the joint target from hardware-style
inputs and checks them against the recorded simulation (golden_trace_play.npz, written by dump_io.py):

  python tools/obs_builder_reference.py            # run from the docs/ directory, or pass --docs DIR
                                                   # (any python3 with numpy, e.g. the handoff .venv)

Inputs per control tick (what a real system must supply):
  frame          reference frame index (int, 0..630); see POLICY_IO.md "Timing"
  qpos  (16,)    joint angles, rad, MuJoCo qpos convention, policy joint order
                 (= lab joint_mapping.json: rad_per_tick * ticks + offset_rad)
  qvel  (16,)    joint velocities, rad/s, same order
  pen   (7,)     latest pen pose in the palm frame (right_palm_link): x, y, z [m], qw, qx, qy, qz
                 (scalar first, Hamilton; either sign of q works); origin at the pen's geometric centre
                 (shaft midpoint), body +X points to the A_top head
  last_raw (16,) the policy's previous raw output (zeros on the first tick)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

AXIS_POINT_RADIUS_M = 0.10      # SingleHandTrackingCommandCfg.axis_point_radius_m
TANH_SCALE_M = 0.15             # SingleHandTrackingCommandCfg.object_position_tanh_scale_m
JOINT_VEL_SCALE = 0.25          # policy obs term joint_vel scale
ACTION_SCALE = 0.5              # MeasuredResidualActionCfg.scale
RESIDUAL_CLIP = (-0.6, 0.6)     # MeasuredResidualActionCfg.residual_clip (rad, after scaling)
EMA_ALPHA = 0.5                 # MeasuredResidualActionCfg.alpha
# Target clamp = profile.json command_range_rad (lab usable range intersected with the MJCF range, minus 1 deg),
# in policy joint order. Copied from policy_io.json["joints"][i]["target_clamp_range_rad"].
CLAMP_LO = np.array([-0.5398505214637652, -1.0540649491632796, -0.7769257402019616, -0.835473026127908,
                     -0.9337764781266589, -0.16061926881510694, -0.33081065744993654, -0.4810497827316228,
                     -0.331052959644649, -0.33119958535784, -0.2952269777508755, -0.33131642561116936,
                     -0.3020459976010492, -0.10381647070293346, -0.331293285300992, -0.33134238696516616])
CLAMP_HI = np.array([0.8546477532702259, -0.018433703369108854, 1.20180486397345, 1.3649835550069305,
                     0.22758771142165982, 1.6385319742445736, 1.8279954496475523, 0.6264278546438162,
                     1.5617264566562163, 1.7450710177188642, 0.5337880872317373, 1.50250043267925, 1.7836843837121685,
                     1.058958336092642, 1.6919295558456076, 1.8669108883512795])


def quat_apply(q, v):
  """Rotate v by unit quaternion q = (w, x, y, z)."""
  q, v = np.asarray(q, np.float64), np.asarray(v, np.float64)
  w, u = q[..., :1], q[..., 1:]
  t = 2.0 * np.cross(u, v)
  return v + w * t + np.cross(u, t)


def pen_axis_points_bounded(pen_pose_palm):
  """6 values: the two shaft points at +/-0.10 m along pen +X, palm frame, squashed by 0.15*tanh(x/0.15).

  Order: [p_plus.x, p_plus.y, p_plus.z, p_minus.x, p_minus.y, p_minus.z]; p_plus is on the A_top side.
  Roll about the shaft does not change these values; swapping the two ends does.
  """
  pos, quat = np.asarray(pen_pose_palm[:3], np.float64), np.asarray(pen_pose_palm[3:7], np.float64)
  quat = quat / np.linalg.norm(quat)
  plus = pos + quat_apply(quat, [AXIS_POINT_RADIUS_M, 0.0, 0.0])
  minus = pos + quat_apply(quat, [-AXIS_POINT_RADIUS_M, 0.0, 0.0])
  return TANH_SCALE_M * np.tanh(np.concatenate((plus, minus)) / TANH_SCALE_M)


def build_observation(reference_command_row, qpos, qvel, pen_pose_palm, last_raw):
  """127-D float32 policy input. reference_command_row = reference_command_v3n8_clip_002.npz['command'][frame]."""
  obs = np.concatenate((
    np.asarray(reference_command_row, np.float64),        # [0:73]   motion (reference, frame by frame)
    np.asarray(qpos, np.float64) - 0.0,                   # [73:89]  joint_pos: qpos - default_joint_pos (= 0)
    JOINT_VEL_SCALE * np.asarray(qvel, np.float64),       # [89:105] joint_vel * 0.25
    pen_axis_points_bounded(pen_pose_palm),               # [105:111] object_pose (camera)
    np.asarray(last_raw, np.float64),                     # [111:127] last raw action
  )).astype(np.float32)
  assert obs.shape == (127,)
  return obs


class ActionProcessor:
  """raw policy output (16) -> joint position target (16, rad, MuJoCo qpos convention)."""

  def __init__(self):
    self.ema = np.zeros(16)

  def reset(self):                                       # at the start of HOLD (= env reset)
    self.ema[:] = 0.0

  def __call__(self, raw, reference_qpos_row):
    residual = np.clip(ACTION_SCALE * np.asarray(raw, np.float64), *RESIDUAL_CLIP)
    self.ema = EMA_ALPHA * residual + (1.0 - EMA_ALPHA) * self.ema
    return np.clip(np.asarray(reference_qpos_row, np.float64) + self.ema, CLAMP_LO, CLAMP_HI)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--docs', default=str(Path(__file__).resolve().parents[1]))
  args = ap.parse_args()
  docs = Path(args.docs)
  g = np.load(docs / 'golden_trace_play.npz')
  ref = np.load(docs / 'reference_command_v3n8_clip_002.npz')
  if 'checkpoint' in g.files:
    print('golden trace:', str(g['checkpoint']), 'sha256', str(g['checkpoint_sha256']))
  spec = docs / 'policy_io.json'
  if spec.exists():  # the clamp constants above must equal the spec
    import json
    rng = np.array([j['target_clamp_range_rad'] for j in json.loads(spec.read_text())['joints']])
    assert np.array_equal(rng[:, 0], CLAMP_LO) and np.array_equal(rng[:, 1], CLAMP_HI), 'clamp differs from policy_io.json'
  proc = ActionProcessor()
  last_raw = np.zeros(16)
  worst_obs = np.zeros(5)
  worst_target = 0.0
  slices = [(0, 73), (73, 89), (89, 105), (105, 111), (111, 127)]
  for n in range(len(g['tick'])):
    frame = int(g['frame'][n])
    assert frame == min(max(n - 49, 0), len(ref['command']) - 1)
    obs = build_observation(ref['command'][frame], g['qpos'][n], g['qvel'][n], g['pen_pose_palm_observed'][n], last_raw)
    for k, (a, b) in enumerate(slices):
      worst_obs[k] = max(worst_obs[k], float(np.abs(obs[a:b] - g['obs'][n, a:b]).max()))
    target = proc(g['raw'][n], ref['reference_qpos'][frame])
    worst_target = max(worst_target, float(np.abs(target - g['target'][n]).max()))
    last_raw = g['raw'][n]
  names = ['motion', 'joint_pos', 'joint_vel', 'object_pose', 'last_action']
  print('ticks', len(g['tick']))
  print('max |obs - recorded| per term:', dict(zip(names, worst_obs.round(9).tolist())))
  print('max |target - recorded| rad:', round(worst_target, 9))
  ok = worst_obs.max() < 1e-5 and worst_target < 1e-5
  print('PASS' if ok else 'FAIL')
  return 0 if ok else 1


if __name__ == '__main__':
  raise SystemExit(main())
