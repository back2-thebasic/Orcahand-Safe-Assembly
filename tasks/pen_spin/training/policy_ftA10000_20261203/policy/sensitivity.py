"""Single-step (open-loop) sensitivity of the policy action to perception errors, numpy only.

Takes the 631 tracking rows (time_step >= 0, ticks 49..679) of the ftA 10000 play-config episode in test_vectors.npz,
applies one synthetic perception error to every row (pen shifted / tilted in the palm frame, pen ends swapped, an
older pen pose, joint encoder offset, the deploy's joint velocity estimate, missing velocity), and reports how much
the raw action changes, and the steady-state change of the joint target it implies: the EMA converges to
clip(0.5 * raw, +/-0.6), so that is clip(0.5 * raw', +/-0.6) - clip(0.5 * raw, +/-0.6) (before the command-range
clamp, which can only shrink it). This is NOT a closed-loop tolerance: the policy reacts to its own errors over time. It only shows
which observation errors move the action, and by how much.

    python sensitivity.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_policy_numpy import forward, load_weights  # noqa: E402
TANH = 0.15  # object_position_tanh_scale_m: obs = 0.15 * tanh(p / 0.15)
PEN, QPOS, QVEL = slice(105, 111), slice(73, 89), slice(89, 105)
DT = 0.02  # control period, s
# Lab encoder map (joint_mapping.json of 2026-11-30, policy joint order): qpos_rad = RAD_PER_TICK * ticks + OFFSET_RAD.
RAD_PER_TICK = np.array([
  -0.0018208979105399715, -0.0021892389178610576, -0.001962609346213741, -0.0019539887816212628,
  0.0021400192747552866, -0.0019224924822846617, -0.0020872623141173887, 0.002175969947457763,
  -0.001939321932938382, -0.002008731863098564, -0.0017313059118687364, -0.0019774851252172547,
  -0.0019491148587804268, 0.002242849048381015, -0.0019145390011037083, -0.0019779981048328897])
OFFSET_RAD = np.array([
  3.6471494614530857, 5.625363608053752, 1.2251459845320345, 7.066590213263127, -6.829862718399374,
  2.0462512406683033, 5.771589155022304, -1.014207952799056, 3.4719579557240206, 4.359814609225251,
  -0.13435576134833896, 7.917118105277012, 4.787181639883726, -3.193972959504867, 6.918843470368741,
  2.2819417999426337])


def axis_points(obs):
  return (TANH * np.arctanh(np.clip(obs[:, PEN] / TANH, -1 + 1e-9, 1 - 1e-9))).reshape(-1, 2, 3)


def with_points(obs, points):
  out = obs.copy()
  out[:, PEN] = (TANH * np.tanh(points / TANH)).reshape(-1, 6)
  return out


def rotation(axis, deg):
  a, k = np.radians(deg), np.asarray(axis, float) / np.linalg.norm(axis)
  K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
  return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def deploy_velocity(q, quantize, cutoff_hz=100.0):
  """penspin_deploy.control.VelocityEstimate on a (T,16) position sequence: backward difference at 50 Hz through a
  first-order low-pass (reset at HOLD entry: first value 0), optionally on encoder-quantized positions."""
  if quantize:
    q = RAD_PER_TICK * np.round((q - OFFSET_RAD) / RAD_PER_TICK) + OFFSET_RAD
  alpha = DT / (DT + 1.0 / (2.0 * np.pi * cutoff_hz))
  v = np.zeros_like(q)
  for k in range(1, len(q)):
    v[k] = alpha * (q[k] - q[k - 1]) / DT + (1.0 - alpha) * v[k - 1]
  return v


def main() -> None:
  W = load_weights(HERE / 'actor_weights.npz')
  d = np.load(HERE / 'test_vectors.npz')
  n = int(d['episode_rows'])
  if 'policy' in d.files:
    print(d['policy'])
  ep = d['obs'][:n].astype(np.float64)
  track = d['episode_time_step'] >= 0
  obs = ep[track]
  base = forward(obs, W, np.float64)
  P = axis_points(obs)
  center = P.mean(1, keepdims=True)
  cases = []
  for ax, name in enumerate('xyz'):
    for mm in (5, 10):
      Q = P.copy()
      Q[:, :, ax] += mm / 1000
      cases.append((f'pen shifted {mm} mm along palm {name}', with_points(obs, Q)))
  for axis, name in (([1, 0, 0], 'x'), ([0, 1, 0], 'y'), ([0, 0, 1], 'z')):
    for deg in (5, 10):
      cases.append((f'pen tilted {deg} deg about palm {name} (about its centre)',
                    with_points(obs, center + (P - center) @ rotation(axis, deg).T)))
  cases.append(('pen ends swapped (+X and -X points exchanged)', with_points(obs, P[:, ::-1])))
  for lag in (1, 3):  # the pen block of the row `lag` ticks earlier: the pen value is lag x 20 ms older
    o = obs.copy()
    o[:, PEN] = ep[np.flatnonzero(track) - lag][:, PEN]
    cases.append((f'pen pose {lag} tick{"s" if lag > 1 else ""} ({20 * lag} ms) older', o))
  for deg in (1, 3):
    o = obs.copy()
    o[:, QPOS] += np.radians(deg)
    cases.append((f'all joint_pos +{deg} deg', o))
  for quantize in (False, True):
    o = obs.copy()
    o[:, QVEL] = 0.25 * deploy_velocity(ep[:, QPOS], quantize)[track]
    cases.append(('joint_vel = deploy estimate (backward difference + 100 Hz low-pass)'
                  + (' of encoder-quantized positions' if quantize else ', no quantization'), o))
  o = obs.copy()
  o[:, QVEL] = 0
  cases.append(('joint_vel all zero', o))

  print(f'{len(obs)} tracking rows of the play-config episode')
  print('| perception error | max over joints of abs d(raw action): median | p95 | '
        'steady-state d(joint target), max over joints: median | p95 |')
  print('|---|---|---|---|---|')
  residual = lambda a: np.clip(0.5 * a, -0.6, 0.6)  # noqa: E731
  for name, o in cases:
    a = forward(o, W, np.float64)
    m = np.abs(a - base).max(1)
    t = np.degrees(np.abs(residual(a) - residual(base)).max(1))
    print(f'| {name} | {np.median(m):.3f} | {np.percentile(m, 95):.3f} | {np.median(t):.1f} deg | '
          f'{np.percentile(t, 95):.1f} deg |')


if __name__ == '__main__':
  main()
