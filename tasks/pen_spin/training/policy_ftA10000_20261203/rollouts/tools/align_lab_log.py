"""Line up a penspin_deploy --log file with a simulation trace of the released policy, frame by frame.

    python align_lab_log.py LAB_LOG.npz [--trace ../stress_seed4.npz] [--ref-trace ../nominal_seed7.npz]
                            [--hold-align start|end] [--out-prefix PREFIX] [--plot]
                            [--hold-pose-tol-deg 5] [--hold-pose-ticks 5] [--force]

Only logs from a deploy bundle exported from task OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR (the v3n8 clip,
631 frames; item M1 in ../../docs/POLICY_IO.md) can be aligned with these traces. Two input checks run first:

  clip       the log's frame index must stay within 0..630, and a completed run (a DONE row) must end on frame
             630. A larger frame or a different last frame means the bundle's clip_002 is not the v3n8 clip.
  start pose the median lab qpos over the first --hold-pose-ticks HOLD ticks (default 5 = 0.1 s, before the servos
             have followed the first policy commands) must be within --hold-pose-tol-deg (default 5 deg) of
             reference frame 0 for every joint. A larger difference means the hand was not at the v3n8 start pose:
             a different clip (M1), a different joint-angle convention or calibration (M3), or an unfinished ease.
             --hold-pose-ticks 0 uses the whole HOLD; the simulated run itself fails that variant (the policy moves
             the hand by up to ~30 deg during the 0.98 s hold), so it is for diagnosis only.

If a check fails, the tool prints a WARNING for each failure on stderr, writes nothing and exits with status 3.
--force aligns anyway; the failures are then recorded under "input_checks" in PREFIX_summary.json. Log frames
outside 0..630 are never clipped onto the clip: they get no sim row and no reference.

LAB_LOG.npz is the file `python -m penspin_deploy BUNDLE --clip clip_002 ... --log LAB_LOG.npz` writes
(tasks/pen_spin/deploy/penspin_deploy/loop.py `Log` + __main__.py on branch share-penspin-handoff-20261201):
one row per HOLD/POLICY tick, every key float64 (np.asarray(rows, dtype=float64)):
    t (s, controller clock), state (2 HOLD, 3 POLICY, 4 DONE = the last tick), frame (clip frame, 0 in HOLD),
    qpos (T,16) rad and qvel (T,16) rad/s in policy order, pen_obs (T,7) palm-frame [x,y,z,qw,qx,qy,qz],
    pen_age (control ticks, float; a LOWER bound of the true age), raw (T,16) ONNX output, target (T,16) rad,
    compute_ms, pen_true (T,7; NaN on the real hand), and optionally abort_reason (0-d string).

Alignment (by reference frame, never by wall clock):
  POLICY/DONE rows: lab `frame == f`  <->  trace row with `ref_step == f` (unique, f = 0..630; tick 49 + f).
  HOLD rows (state 2, frame 0): counted from the HOLD start (--hold-align start, default: lab HOLD tick j <-> trace
  row j, j < 49) or from the HOLD end (--hold-align end: the last lab HOLD tick <-> trace row 48). The sim hold is
  exactly 49 ticks; lab HOLD ticks beyond that have no sim counterpart and are reported as unmatched.
  The reference itself (pen pose, axis points, joints) is taken by frame from --ref-trace (default: the nominal
  trace, which covers all 631 frames), so lab rows past the end of a failed --trace still get reference metrics.

Outputs (PREFIX defaults to "<log without .npz>_vs_<trace name>"):
  PREFIX_aligned.csv    one row per lab tick: alignment, pen comparisons, pen age, per-joint differences
  PREFIX_aligned.npz    the same plus full per-joint arrays; keys "columns" and "summary" (JSON)
  PREFIX_summary.json   summary statistics (HOLD and POLICY separately)
  PREFIX_pen.png, PREFIX_joints.png   with --plot (needs matplotlib)

Pen comparisons never use quaternion components (their sign is not canonical across files): positions in the palm
frame (right_palm_link), shaft directions (+X toward A_top) and the policy's bounded axis points
0.15*tanh(c/0.15) of the points +/-0.10 m along the shaft.

Needs only numpy (matplotlib for --plot): runs in the deploy venv. Tested ONLY on synthetic logs built in the
deploy's exact format (tools/test_align_lab_log.py); it has not seen a real lab log yet.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROLLOUTS = HERE.parent
DEFAULT_TRACE = ROLLOUTS / 'nominal_seed7.npz'
STATE_NAMES = {0: 'ease', 1: 'frozen', 2: 'hold', 3: 'policy', 4: 'done'}
HOLD, POLICY, DONE = 2, 3, 4
LOG_KEYS = ('t', 'state', 'frame', 'qpos', 'qvel', 'pen_obs', 'pen_age', 'raw', 'target')
AXIS_RADIUS_M = 0.10       # bounded_axis_points radius (training: motion.axis_points, deploy: axis_point_radius_m)
TANH_SCALE_M = 0.15        # object_position_tanh_scale_m
FAIL_POS_CM, FAIL_SHAFT_DEG = 5.0, 60.0
V3N8_TASK = 'OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR'
EXIT_INPUT_CHECK = 3       # exit status when an input check fails and --force is not given


# --------------------------------------------------------------------------------------------- geometry
def quat_apply(q, v):
  """Rotate v by unit quaternion(s) q = (w, x, y, z), Hamilton (same formula as penspin_deploy.geometry)."""
  q = np.asarray(q, dtype=np.float64)
  v = np.asarray(v, dtype=np.float64)
  w, xyz = q[..., :1], q[..., 1:]
  t = 2.0 * np.cross(xyz, v)
  return v + w * t + np.cross(xyz, t)


def normalize_quat(q):
  q = np.asarray(q, dtype=np.float64)
  n = np.linalg.norm(q, axis=-1, keepdims=True)
  with np.errstate(invalid='ignore', divide='ignore'):
    return q / n


def shaft(q):
  """Unit shaft direction (+X of the pen body, toward A_top); sign-invariant in q."""
  q = normalize_quat(q)
  return quat_apply(q, np.broadcast_to(np.array([1.0, 0.0, 0.0]), q.shape[:-1] + (3,)))


def angle_deg(a, b):
  a = np.asarray(a, dtype=np.float64)
  b = np.asarray(b, dtype=np.float64)
  with np.errstate(invalid='ignore'):
    return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)))


def rot_angle_deg(q1, q2):
  """Full rotation angle between two orientations (q and -q are the same rotation)."""
  d = np.abs(np.sum(normalize_quat(q1) * normalize_quat(q2), axis=-1))
  with np.errstate(invalid='ignore'):
    return np.degrees(2.0 * np.arccos(np.clip(d, 0.0, 1.0)))


def bounded_axis_points(pose7):
  """(N,7) palm-frame pen poses -> (N,6) policy observation [p+xyz, p-xyz], as penspin_deploy.geometry."""
  pose7 = np.asarray(pose7, dtype=np.float64)
  q = normalize_quat(pose7[:, 3:7])
  tmpl = np.array([[AXIS_RADIUS_M, 0.0, 0.0], [-AXIS_RADIUS_M, 0.0, 0.0]])
  pts = pose7[:, None, :3] + quat_apply(np.repeat(q[:, None, :], 2, axis=1), np.broadcast_to(tmpl, (len(q), 2, 3)))
  return (TANH_SCALE_M * np.tanh(pts / TANH_SCALE_M)).reshape(len(q), 6)


# --------------------------------------------------------------------------------------------- stats
def stats(x, pct=(50, 95)):
  x = np.asarray(x, dtype=np.float64).reshape(-1)
  x = x[np.isfinite(x)]
  if not len(x):
    return dict(n=0)
  out = dict(n=int(len(x)), mean=float(np.mean(x)))
  for p in pct:
    out[f'p{p:02d}'] = float(np.percentile(x, p))
  out.update(min=float(np.min(x)), max=float(np.max(x)))
  return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def rnd(x, n=4):
  return None if x is None or not np.isfinite(x) else round(float(x), n)


def sha256_of(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 20), b''):
      h.update(chunk)
  return h.hexdigest()


# --------------------------------------------------------------------------------------------- loading
def load_log(path):
  with np.load(path, allow_pickle=False) as d:
    data = {k: d[k] for k in d.files}
  missing = [k for k in LOG_KEYS if k not in data]
  if missing:
    raise SystemExit(f'{path}: not a penspin_deploy --log file, missing keys {missing} (has {sorted(data)})')
  n = len(data['t'])
  for k, shape in (('qpos', (n, 16)), ('qvel', (n, 16)), ('raw', (n, 16)), ('target', (n, 16)), ('pen_obs', (n, 7))):
    if data[k].shape != shape:
      raise SystemExit(f'{path}: {k} has shape {data[k].shape}, expected {shape}')
  if 'pen_true' not in data or data['pen_true'].shape != (n, 7):
    data['pen_true'] = np.full((n, 7), np.nan)
  if 'compute_ms' not in data:
    data['compute_ms'] = np.full(n, np.nan)
  data['state'] = np.rint(data['state']).astype(int)
  data['frame'] = np.rint(data['frame']).astype(int)
  abort = data.get('abort_reason')
  data['abort_reason'] = None if abort is None else str(abort)
  return data


def load_trace(path):
  with np.load(path, allow_pickle=False) as d:
    tr = {k: d[k] for k in d.files}
  tr['meta'] = json.loads(str(tr['meta']))
  # Self-check: this file's axis-point math reproduces what the policy observed in the trace.
  pts = bounded_axis_points(tr['cam_pose_palm'])
  err = float(np.abs(pts - tr['obs_object_pose']).max())
  if err > 2e-5:
    raise SystemExit(f'{path}: bounded axis points of cam_pose_palm differ from obs_object_pose by {err:.2e}')
  return tr


def frame_rows(tr):
  """frame -> trace row for the rows with ref_step >= 0 (unique by construction)."""
  rows = np.nonzero(tr['ref_step'] >= 0)[0]
  frames = tr['ref_step'][rows].astype(int)
  assert len(np.unique(frames)) == len(frames), 'ref_step is not unique in the trace'
  return dict(zip(frames.tolist(), rows.tolist()))


def input_checks(lab, ref, ref_by_frame, n_frames, joints, tol_deg, pose_ticks):
  """Check that the log comes from a v3n8 bundle and starts at the v3n8 start pose. Returns a JSON-able dict."""
  st, fr = lab['state'], lab['frame']
  logged = (st == HOLD) | (st == POLICY) | (st == DONE)
  last = n_frames - 1
  issues, warnings = [], []
  # ---- clip: frame range and the frame a completed run ends on
  frames = fr[logged]
  done_frames = sorted(set(fr[st == DONE].tolist()))
  clip = dict(frame_min=int(frames.min()) if len(frames) else None, frame_max=int(frames.max()) if len(frames) else None,
              done_frames=done_frames, v3n8_frames=n_frames,
              rows_outside_v3n8_frames=int((logged & ((fr < 0) | (fr > last))).sum()))
  why = []
  if len(frames) and frames.max() > last:
    why.append(f'the frame index reaches {int(frames.max())}, beyond the last v3n8 frame {last} '
               f'(the bundle clip has at least {int(frames.max()) + 1} frames)')
  if len(frames) and frames.min() < 0:
    why.append(f'the frame index goes down to {int(frames.min())}')
  if any(f != last for f in done_frames):
    why.append(f"the run completed (DONE) on frame {', '.join(map(str, done_frames))}, not on {last} "
               f'(the bundle clip has {done_frames[0] + 1} frames, the v3n8 clip {n_frames})')
  clip['passed'] = not why
  if why:
    issues.append('clip')
    warnings.append(
      'WARNING [clip, M1]: ' + '; '.join(why) + '. This log was NOT made with a deploy bundle exported from '
      f'{V3N8_TASK} (M1 in docs/POLICY_IO.md of this release), so its frames do not line up with these traces.')
  # ---- start pose: lab qpos at HOLD entry vs reference frame 0
  hold_rows = np.nonzero(st == HOLD)[0]
  names = [j['lab_joint'] for j in joints]
  ref0 = ref['ref_joint_pos'][ref_by_frame[0]].astype(np.float64)
  sim_hold = np.nonzero(ref['hold'])[0]
  k_sim = len(sim_hold) if pose_ticks <= 0 else min(pose_ticks, len(sim_hold))
  sim_d = np.degrees(np.median(ref['qpos_meas'][sim_hold[:k_sim]], axis=0) - ref0) if k_sim else np.full(16, np.nan)
  pose = dict(tol_deg=tol_deg, hold_ticks_used=None, hold_ticks_requested=pose_ticks or 'all',
              reference='frame 0 of --ref-trace ref_joint_pos', passed=None, joints_over_tol=[],
              lab_minus_ref0_deg=None, max_abs_deg=None,
              ref_trace_sim_minus_ref0_deg_max_abs=rnd(np.nanmax(np.abs(sim_d)), 3),
              note='median lab qpos over the first HOLD ticks minus reference frame 0; whole-HOLD medians are not '
                   'a start-pose test because the policy moves the hand during HOLD (sim: up to ~30 deg)')
  if len(hold_rows):
    use = hold_rows if pose_ticks <= 0 else hold_rows[:pose_ticks]
    d = np.degrees(np.nanmedian(lab['qpos'][use].astype(np.float64), axis=0) - ref0)
    bad = np.nonzero(~(np.abs(d) <= tol_deg))[0]
    pose.update(hold_ticks_used=int(len(use)), passed=not len(bad), max_abs_deg=rnd(np.nanmax(np.abs(d)), 3),
                lab_minus_ref0_deg={n: rnd(v, 3) for n, v in zip(names, d)},
                joints_over_tol=[names[k] for k in bad])
    if len(bad):
      issues.append('start_pose')
      warnings.append(
        'WARNING [start pose]: '
        + (f'over the whole HOLD (median of all {len(use)} HOLD ticks)' if pose_ticks <= 0
           else f'at HOLD entry (median of the first {len(use)} HOLD ticks)')
        + ' the lab qpos differs from '
        f'v3n8 reference frame 0 by more than {tol_deg:g} deg: '
        + ', '.join(f'{names[k]} {d[k]:+.1f}' for k in bad)
        + ' deg. The hand was not at the v3n8 start pose: the bundle clip is not v3n8 (M1), the joint-angle '
          'convention or calibration differs (M3), or the ease to the first pose did not finish.')
  else:
    pose['note'] += '; not checked: the log has no HOLD rows'
  return dict(passed=not issues, issues=issues, warnings=warnings, clip=clip, start_pose=pose,
              v3n8_task=V3N8_TASK)


# --------------------------------------------------------------------------------------------- main
def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                               formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
  ap.add_argument('log', type=Path, help='penspin_deploy --log file (.npz)')
  ap.add_argument('--trace', type=Path, default=DEFAULT_TRACE,
                  help='simulation trace to compare with (default: ../nominal_seed7.npz)')
  ap.add_argument('--ref-trace', type=Path, default=None,
                  help='trace that supplies the reference by frame (default: ../nominal_seed7.npz, else --trace)')
  ap.add_argument('--hold-align', choices=('start', 'end'), default='start')
  ap.add_argument('--out-prefix', type=Path, default=None)
  ap.add_argument('--plot', action='store_true')
  ap.add_argument('--quiet', action='store_true')
  ap.add_argument('--hold-pose-tol-deg', type=float, default=5.0,
                  help='start-pose check: max |lab qpos - reference frame 0| per joint at HOLD entry (default 5 deg)')
  ap.add_argument('--hold-pose-ticks', type=int, default=5,
                  help='start-pose check: number of HOLD ticks from HOLD entry whose median is compared '
                       '(default 5 = 0.1 s; 0 = the whole HOLD, diagnosis only)')
  ap.add_argument('--force', action='store_true',
                  help='align even when an input check fails (the failures go to PREFIX_summary.json)')
  args = ap.parse_args(argv)

  lab = load_log(args.log)
  tr = load_trace(args.trace)
  ref_path = args.ref_trace or (DEFAULT_TRACE if DEFAULT_TRACE.is_file() else args.trace)
  ref = tr if Path(ref_path).resolve() == args.trace.resolve() else load_trace(ref_path)
  meta = tr['meta']
  dt = float(meta['timing']['control_dt_s'])
  n_frames = int(meta['timing']['reference_frames'])
  joints = meta['joints']
  for name, t_ in (('--trace', tr), ('--ref-trace', ref)):
    if t_['meta'].get('task') != V3N8_TASK or int(t_['meta']['timing']['reference_frames']) != n_frames:
      raise SystemExit(f'{name}: not a trace of {V3N8_TASK} with {n_frames} frames')

  # ---- input checks (M1 clip, start pose): refuse to align unless --force
  checks = input_checks(lab, ref, frame_rows(ref), n_frames, joints, args.hold_pose_tol_deg, args.hold_pose_ticks)
  checks['forced'] = bool(args.force and not checks['passed'])
  for w in checks['warnings']:
    print(w, file=sys.stderr)
  if not checks['passed']:
    if not args.force:
      print(f'align_lab_log.py: input checks failed ({", ".join(checks["issues"])}); nothing was written. '
            'Fix the log/bundle, or re-run with --force to align anyway.', file=sys.stderr)
      raise SystemExit(EXIT_INPUT_CHECK)
    print('align_lab_log.py: --force: aligning despite the failed input checks; see input_checks in the summary.',
          file=sys.stderr)
  jnames = [f"{j['training_joint']}.{j['lab_joint']}" for j in joints]
  cmd = np.array([j['command_range_rad'] for j in joints], dtype=np.float64)
  act = meta['action']
  prefix = args.out_prefix or args.log.with_name(f'{args.log.stem}_vs_{args.trace.stem}')

  n = len(lab['t'])
  st = lab['state']
  seg = np.array([STATE_NAMES.get(int(s), f'state{s}') for s in st])
  is_hold = st == HOLD
  is_pol = (st == POLICY) | (st == DONE)
  other = ~(is_hold | is_pol)
  hold_idx = np.full(n, -1)
  hold_rows = np.nonzero(is_hold)[0]
  hold_idx[hold_rows] = np.arange(len(hold_rows))
  pol_rows = np.nonzero(is_pol)[0]
  n_hold_lab = len(hold_rows)
  sim_hold = np.nonzero(tr['hold'])[0]
  n_hold_sim = len(sim_hold)
  if len(hold_rows) and len(pol_rows) and hold_rows.max() > pol_rows.min():
    print('WARNING: HOLD rows after POLICY rows (several HOLD phases?); HOLD indices count all HOLD rows', file=sys.stderr)

  # ---- alignment
  tr_by_frame = frame_rows(tr)
  ref_by_frame = frame_rows(ref)
  frame = lab['frame']                  # never clipped: frames outside 0..n_frames-1 get no sim row and no reference
  outside = (frame < 0) | (frame > n_frames - 1)
  sim_row = np.full(n, -1)
  for i in pol_rows:
    sim_row[i] = tr_by_frame.get(int(lab['frame'][i]), -1)
  for i in hold_rows:
    j = hold_idx[i]
    k = j if args.hold_align == 'start' else n_hold_sim - (n_hold_lab - j)
    sim_row[i] = sim_hold[k] if 0 <= k < n_hold_sim else -1
  ref_row = np.array([ref_by_frame.get(int(f), -1) for f in frame])
  ok = sim_row >= 0
  rok = ref_row >= 0

  def pick(src, key, rows, valid):
    a = src[key]
    out = np.full((n,) + a.shape[1:], np.nan)
    out[valid] = a[rows[valid]]
    return out

  # ---- time axes
  t = lab['t'].astype(np.float64)
  t_first_policy = t[pol_rows[0]] if len(pol_rows) else (t[hold_rows[-1]] + dt if len(hold_rows) else np.nan)
  rel_t = t - t_first_policy                                   # lab time relative to the first POLICY tick
  sim_t = pick(tr, 't_s', sim_row, ok)
  source_s = pick(ref, 'source_s', ref_row, rok)

  # ---- pen
  pen = lab['pen_obs'].astype(np.float64)
  pen_ok = np.all(np.isfinite(pen), axis=1) & (np.linalg.norm(pen[:, 3:], axis=1) > 1e-6)
  lab_pos = np.where(pen_ok[:, None], pen[:, :3], np.nan)
  lab_axis = np.where(pen_ok[:, None], shaft(np.where(pen_ok[:, None], pen[:, 3:], [1, 0, 0, 0])), np.nan)
  lab_pts = np.where(pen_ok[:, None], bounded_axis_points(np.where(pen_ok[:, None], pen, [0, 0, 0, 1, 0, 0, 0])), np.nan)
  sim_cam = pick(tr, 'cam_pose_palm', sim_row, ok)
  sim_pos = sim_cam[:, :3]
  sim_axis = np.full((n, 3), np.nan)
  sim_axis[ok] = shaft(sim_cam[ok, 3:])
  sim_pts = pick(tr, 'obs_object_pose', sim_row, ok)
  ref_pos = pick(ref, 'ref_pen_pos_palm', ref_row, rok)
  ref_axis = pick(ref, 'ref_pen_axis_palm', ref_row, rok)
  ref_pts = pick(ref, 'obs_motion_pen_axis_points_ref', ref_row, rok)
  ref_q = pick(ref, 'ref_joint_pos', ref_row, rok)
  P = {}
  P['lab_vs_ref_pos_cm'] = np.linalg.norm(lab_pos - ref_pos, axis=1) * 100
  P['lab_vs_ref_shaft_deg'] = angle_deg(lab_axis, ref_axis)
  P['sim_vs_ref_pos_cm'] = np.linalg.norm(sim_pos - ref_pos, axis=1) * 100
  P['sim_vs_ref_shaft_deg'] = angle_deg(sim_axis, ref_axis)
  P['lab_vs_sim_pos_cm'] = np.linalg.norm(lab_pos - sim_pos, axis=1) * 100
  P['lab_vs_sim_shaft_deg'] = angle_deg(lab_axis, sim_axis)
  P['lab_vs_sim_axis_points_mm'] = np.abs(lab_pts - sim_pts).max(axis=1) * 1000
  P['lab_vs_ref_axis_points_mm'] = np.abs(lab_pts - ref_pts).max(axis=1) * 1000
  P['sim_vs_ref_axis_points_mm'] = np.abs(sim_pts - ref_pts).max(axis=1) * 1000
  lab_minus_ref_mm = (lab_pos - ref_pos) * 1000
  lab_minus_sim_mm = (lab_pos - sim_pos) * 1000
  pen_true = lab['pen_true'].astype(np.float64)
  true_ok = np.all(np.isfinite(pen_true), axis=1) & pen_ok
  # ---- pen age (control ticks; lab is a lower bound of the true age)
  lab_age = lab['pen_age'].astype(np.float64)
  sim_age = pick(tr, 'cam_age_ticks', sim_row, ok)
  # ---- joints, actions, targets
  q_sim = pick(tr, 'qpos_meas', sim_row, ok)
  qd_sim = pick(tr, 'qvel_meas', sim_row, ok)
  raw_sim = pick(tr, 'action_raw', sim_row, ok)
  tgt_sim = pick(tr, 'joint_target', sim_row, ok)
  dq_deg = np.degrees(lab['qpos'] - q_sim)
  dq_ref_deg = np.degrees(lab['qpos'] - ref_q)
  dqd = lab['qvel'] - qd_sim
  draw = lab['raw'] - raw_sim
  dtgt_deg = np.degrees(lab['target'] - tgt_sim)
  # Training action rule applied to the lab's own raw output: EMA reset at HOLD entry (first logged tick).
  processed = np.zeros(16, dtype=np.float32)
  tgt_rule = np.full((n, 16), np.nan)
  for i in range(n):
    if i == 0 or (is_hold[i] and not is_hold[i - 1]):
      processed[:] = 0.0
    residual = np.clip(np.asarray(lab['raw'][i], dtype=np.float32) * np.float32(act['scale']),
                       np.float32(act['residual_clip'][0]), np.float32(act['residual_clip'][1]))
    a = np.float32(act['ema_alpha'])
    processed = (a * residual + (np.float32(1.0) - a) * processed).astype(np.float32)
    if rok[i]:
      tgt_rule[i] = np.clip(ref_q[i] + processed, cmd[:, 0], cmd[:, 1])
  dtgt_rule_deg = np.degrees(lab['target'] - tgt_rule)
  below = lab['target'] < cmd[:, 0] - 1e-6
  above = lab['target'] > cmd[:, 1] + 1e-6
  at_limit_lab = (np.abs(lab['target'] - cmd[:, 0]) <= 1e-5) | (np.abs(lab['target'] - cmd[:, 1]) <= 1e-5)
  sim_at_limit = (np.abs(tgt_sim - cmd[:, 0]) <= 1e-5) | (np.abs(tgt_sim - cmd[:, 1]) <= 1e-5)
  replay_like = bool(np.all(lab['raw'] == 0))

  # ---- timing
  dts = np.diff(t) * 1000
  pf = lab['frame'][pol_rows]
  dframe = np.diff(pf)
  at_end = pf[1:] >= n_frames - 1
  clip_dev_ms = (rel_t[pol_rows] - dt * pf) * 1000 if len(pol_rows) else np.array([])

  # ---- lab tracking (observed pen vs reference; on the real hand there is no ground truth)
  over = is_pol & ((P['lab_vs_ref_pos_cm'] > FAIL_POS_CM) | (P['lab_vs_ref_shaft_deg'] >= FAIL_SHAFT_DEG))
  first_over = int(np.nonzero(over)[0][0]) if over.any() else None
  before = is_pol & (np.arange(n) < (first_over if first_over is not None else n))
  swapped = pen_ok & (P['lab_vs_ref_shaft_deg'] > 180.0 - FAIL_SHAFT_DEG)

  def pen_block(mask):
    b = {k: stats(v[mask]) for k, v in P.items()}
    b['lab_minus_ref_pos_mm_median_xyz'] = [rnd(v, 2) for v in np.nanmedian(lab_minus_ref_mm[mask], axis=0)] \
      if mask.any() else None
    b['lab_minus_sim_pos_mm_median_xyz'] = [rnd(v, 2) for v in np.nanmedian(lab_minus_sim_mm[mask], axis=0)] \
      if (mask & ok).any() else None
    b['pen_obs_invalid_rows'] = int((mask & ~pen_ok).sum())
    b['shaft_reversed_rows_vs_ref'] = int((mask & swapped).sum())
    return b

  def joint_block(mask):
    rows = []
    for k, j in enumerate(joints):
      m = mask & ok
      rows.append(dict(
        index=k, training_joint=j['training_joint'], lab_joint=j['lab_joint'], servo_id=j['servo_id'],
        lab_minus_sim_deg_median=rnd(np.nanmedian(dq_deg[m, k]) if m.any() else np.nan, 3),
        lab_minus_sim_deg_p95_abs=rnd(np.nanpercentile(np.abs(dq_deg[m, k]), 95) if m.any() else np.nan, 3),
        lab_minus_ref_deg_median=rnd(np.nanmedian(dq_ref_deg[mask & rok, k]) if (mask & rok).any() else np.nan, 3),
        qvel_lab_minus_sim_rad_s_rms=rnd(np.sqrt(np.nanmean(dqd[m, k] ** 2)) if m.any() else np.nan, 4),
        raw_lab_minus_sim_rms=rnd(np.sqrt(np.nanmean(draw[m, k] ** 2)) if m.any() else np.nan, 4),
        target_lab_minus_sim_deg_median_abs=rnd(np.nanmedian(np.abs(dtgt_deg[m, k])) if m.any() else np.nan, 3),
        target_lab_minus_training_rule_deg_max_abs=rnd(np.nanmax(np.abs(dtgt_rule_deg[mask & rok, k]))
                                                       if (mask & rok).any() else np.nan, 4),
        target_below_command_range_ticks=int((mask & below[:, k]).sum()),
        target_above_command_range_ticks=int((mask & above[:, k]).sum()),
        target_at_command_limit_share_lab=rnd(at_limit_lab[mask, k].mean() if mask.any() else np.nan, 3),
        target_at_command_limit_share_sim=rnd(sim_at_limit[m, k].mean() if m.any() else np.nan, 3),
      ))
    return rows

  age_ms = lab_age * dt * 1000
  sim_age_trace_ms = tr['cam_age_ticks'] * dt * 1000
  logged = is_hold | is_pol
  summary = dict(
    tool='rollouts/tools/align_lab_log.py', generated_on=time.strftime('%Y-%m-%d %H:%M:%S'),
    tested_on='synthetic logs only (tools/test_align_lab_log.py); not yet run on a real lab log',
    inputs=dict(log=str(args.log), log_sha256=sha256_of(args.log), trace=str(args.trace),
                trace_run=meta['run'], trace_policy=meta.get('policy_label'), trace_outcome=meta['summary']['outcome']
                if 'outcome' in meta['summary'] else meta['summary'].get('result'),
                ref_trace=str(ref_path), hold_align=args.hold_align),
    input_checks=checks,
    log=dict(rows=n, hold_rows=n_hold_lab, policy_rows=int((st == POLICY).sum()), done_rows=int((st == DONE).sum()),
             other_state_rows=int(other.sum()), abort_reason=lab['abort_reason'], completed=bool((st == DONE).any()),
             raw_all_zero_replay=replay_like, pen_true_rows=int(true_ok.sum()),
             pen_age_all_zero_reference_pen=bool(np.all(lab_age[logged] == 0)) if logged.any() else None),
    timing=dict(
      tick_dt_ms=stats(dts, (1, 50, 99)), ticks_over_25ms=int((dts > 25).sum()),
      hold_s=rnd(n_hold_lab * dt, 3), hold_ticks_lab=n_hold_lab, hold_ticks_sim=n_hold_sim,
      policy_first_frame=int(pf[0]) if len(pf) else None, policy_last_frame=int(pf[-1]) if len(pf) else None,
      policy_frames_skipped=int(np.clip(dframe - 1, 0, None).sum()) if len(pf) > 1 else 0,
      policy_frames_repeated=int(((dframe == 0) & ~at_end).sum()) if len(pf) > 1 else 0,
      policy_ticks_after_last_frame=int(((dframe == 0) & at_end).sum()) if len(pf) > 1 else 0,
      clip_time_minus_frame_time_ms=stats(clip_dev_ms, (50, 99)),
      compute_ms=stats(lab['compute_ms'], (50, 99)),
    ),
    alignment=dict(
      hold_align=args.hold_align, hold_matched=int((is_hold & ok).sum()), hold_unmatched=int((is_hold & ~ok).sum()),
      policy_matched=int((is_pol & ok).sum()), policy_unmatched=int((is_pol & ~ok).sum()),
      policy_unmatched_outside_v3n8_frames=int((is_pol & ~ok & outside).sum()),
      policy_unmatched_reason=None if not (is_pol & ~ok).any() else '; '.join(r for r, c in (
        ('frame beyond the end of --trace (it failed earlier)', (is_pol & ~ok & ~outside).any()),
        (f'frame outside 0..{n_frames - 1}: the bundle clip is not the v3n8 clip (M1)', (is_pol & outside).any()))
        if c),
      rule='POLICY/DONE: lab frame f <-> trace ref_step f (tick 49+f); HOLD: by tick count from the HOLD '
           + args.hold_align),
    pen=dict(hold=pen_block(is_hold), policy=pen_block(is_pol),
             note='lab = pen_obs (what the lab policy saw), sim = cam_pose_palm / obs_object_pose of the matched '
                  'trace row (what the sim policy saw), ref = reference pen of the frame; palm frame '
                  'right_palm_link; shaft = +X toward A_top; quaternion components are never compared'),
    lab_tracking=dict(
      first_policy_tick_over_5cm_or_60deg=None if first_over is None else dict(
        lab_row=first_over, frame=int(lab['frame'][first_over]), source_s=rnd(source_s[first_over], 3),
        rel_t_s=rnd(rel_t[first_over], 3), pos_cm=rnd(P['lab_vs_ref_pos_cm'][first_over], 2),
        shaft_deg=rnd(P['lab_vs_ref_shaft_deg'][first_over], 1)),
      median_pos_cm_before=rnd(np.nanmedian(P['lab_vs_ref_pos_cm'][before]) if before.any() else np.nan, 3),
      median_shaft_deg_before=rnd(np.nanmedian(P['lab_vs_ref_shaft_deg'][before]) if before.any() else np.nan, 3),
      sim_trace_summary=dict((k, meta['summary'].get(k)) for k in (
        'outcome', 'first_fail_ref_frame', 'first_fail_source_s', 'median_eval_pos_err_cm_tracked',
        'median_eval_axis_err_deg_tracked')),
      note='observed pen (pen_obs) vs the reference of the logged frame, the same 5 cm / 60 deg thresholds; the '
           'sim medians use the true pen after the tick (eval_*), so compare trends, not decimals'),
    pen_true=None if not true_ok.any() else dict(
      obs_minus_true_pos_mm=stats(np.linalg.norm(pen[true_ok, :3] - pen_true[true_ok, :3], axis=1) * 1000),
      obs_vs_true_shaft_deg=stats(angle_deg(lab_axis[true_ok], shaft(pen_true[true_ok, 3:]))),
      true_vs_ref_pos_cm=stats(np.linalg.norm(pen_true[true_ok & rok, :3] - ref_pos[true_ok & rok], axis=1) * 100),
      true_vs_ref_shaft_deg=stats(angle_deg(shaft(pen_true[true_ok & rok, 3:]), ref_axis[true_ok & rok]))),
    pen_age=dict(
      lab_ms=stats(age_ms[logged], (1, 5, 50, 95, 99)),
      lab_share_over_80ms=rnd(np.mean(age_ms[logged] > 80.0 + 1e-9), 4) if logged.any() else None,
      lab_share_ge_150ms=rnd(np.mean(age_ms[logged] >= 150.0), 4) if logged.any() else None,
      lab_hist_ticks_floor=np.bincount(np.clip(np.floor(lab_age[logged & np.isfinite(lab_age)]), 0, 50)
                                       .astype(int)).tolist() if logged.any() else [],
      sim_ms_matched_rows=stats(sim_age[logged & ok] * dt * 1000, (1, 5, 50, 95, 99)),
      sim_ms_whole_trace=stats(sim_age_trace_ms, (1, 5, 50, 95, 99)),
      sim_hist_ticks_whole_trace=np.bincount(tr['cam_age_ticks'].astype(int)).tolist(),
      note='lab pen_age is a LOWER bound of the true age (penspin_deploy dates a frame after cv2.read() returns, so '
           'exposure/USB/driver time is missing) and is taken when the sample is read, before the joint read and '
           'inference. Training (play): 20-80 ms, ticks 1/2/3/4 = 30/30/30/10 %, mean ~44 ms.'),
    joints=dict(hold=joint_block(is_hold), policy=joint_block(is_pol),
                note='lab_minus_sim compares lab qpos with the trace qpos_meas of the matched row; lab_minus_ref '
                     'with the reference of the frame; target_lab_minus_training_rule recomputes ref + '
                     'EMA_0.5(clip(0.5*raw, +/-0.6)) clamped to the profile command range from the LAB raw output '
                     '(EMA reset at HOLD entry): a non-zero value means the deploy processes or clamps actions '
                     'differently from training (e.g. bundle ctrl_range_rad instead of command_range_rad)'),
    actions=dict(
      raw_lab_minus_sim=stats(draw[(is_pol | is_hold) & ok]),
      lab_residual_clip_share=rnd(np.mean(np.abs(lab['raw'][logged] * act['scale']) > act['residual_clip'][1]), 4)
      if logged.any() else None,
      sim_residual_clip_share=rnd(np.mean(np.abs(raw_sim[logged & ok] * act['scale']) > act['residual_clip'][1]), 4)
      if (logged & ok).any() else None,
      targets_outside_command_range=int((below | above)[logged].sum()),
      target_lab_minus_training_rule_deg=stats(np.abs(dtgt_rule_deg[logged & rok])),
    ),
  )

  # ---- per-row table
  cols, data = [], []

  def add(name, values):
    cols.append(name)
    data.append(np.asarray(values, dtype=np.float64))

  add('lab_row', np.arange(n))
  add('lab_t_s', t)
  add('lab_rel_t_s', rel_t)
  add('lab_state', st)
  add('lab_frame', lab['frame'])
  add('hold_index', hold_idx)
  add('sim_row', sim_row)
  add('sim_t_s', sim_t)
  add('ref_row', ref_row)
  add('source_s', source_s)
  for k, v in P.items():
    add(k, v)
  for name, arr in (('lab_pos', lab_pos), ('sim_cam_pos', sim_pos), ('ref_pos', ref_pos), ('lab_axis', lab_axis),
                    ('sim_cam_axis', sim_axis), ('ref_axis', ref_axis)):
    for c, ax in enumerate('xyz'):
      add(f'{name}_{ax}', arr[:, c])
  add('lab_pen_age_ticks', lab_age)
  add('lab_pen_age_ms', age_ms)
  add('sim_cam_age_ticks', sim_age)
  add('lab_compute_ms', lab['compute_ms'])
  for qty, arr in (('dq_lab_minus_sim_deg', dq_deg), ('dq_lab_minus_ref_deg', dq_ref_deg),
                   ('draw_lab_minus_sim', draw), ('dtarget_lab_minus_sim_deg', dtgt_deg),
                   ('dtarget_lab_minus_rule_deg', dtgt_rule_deg)):
    for k, jn in enumerate(jnames):
      add(f'{qty}.{jn}', arr[:, k])
  ints = {'lab_row', 'lab_state', 'lab_frame', 'hold_index', 'sim_row', 'ref_row', 'sim_cam_age_ticks'}
  csv_path = Path(f'{prefix}_aligned.csv')
  table = np.stack(data, axis=1)
  with open(csv_path, 'w') as f:
    f.write('segment,' + ','.join(cols) + '\n')
    for r in range(n):
      vals = []
      for c, v in zip(cols, table[r]):
        vals.append('' if not np.isfinite(v) else (str(int(v)) if c in ints else f'{v:.7g}'))
      f.write(seg[r] + ',' + ','.join(vals) + '\n')
  columns_doc = dict(
    segment='lab state name (hold / policy / done)',
    lab_rel_t_s='lab t minus t of the first POLICY tick (s); the sim equivalent is t_s - 0.98',
    sim_row='matched trace row (-1/empty: no counterpart)', ref_row='row of --ref-trace that supplies the reference',
    source_s='source time after the 1.84 s trim of the reference frame (Wuji clip_002 seconds)',
    lab_vs_ref_pos_cm='|pen_obs position - reference pen position| (palm frame)',
    lab_vs_ref_shaft_deg='angle between the pen_obs shaft and the reference shaft',
    sim_vs_ref_pos_cm='the same for the sim camera-model pose (cam_pose_palm) of the matched row',
    lab_vs_sim_pos_cm='|pen_obs position - sim cam_pose_palm position|',
    lab_vs_sim_axis_points_mm='max |bounded axis points(pen_obs) - sim obs_object_pose| (mm)',
    lab_pen_age_ms='lab pen_age x 20 ms (lower bound of the true age)',
    dtarget_lab_minus_rule_deg='lab target minus the training action rule applied to the lab raw output',
  )
  np.savez_compressed(f'{prefix}_aligned.npz', columns=json.dumps(columns_doc), summary=json.dumps(summary),
                      segment=seg, table=table, table_columns=np.array(cols), joint_names=np.array(jnames),
                      lab_pos=lab_pos, lab_axis=lab_axis, lab_axis_points=lab_pts, sim_cam_pos=sim_pos,
                      sim_cam_axis=sim_axis, sim_axis_points=sim_pts, ref_pos=ref_pos, ref_axis=ref_axis,
                      ref_axis_points=ref_pts, dq_lab_minus_sim_deg=dq_deg, dq_lab_minus_ref_deg=dq_ref_deg,
                      dqvel_lab_minus_sim=dqd, draw_lab_minus_sim=draw, dtarget_lab_minus_sim_deg=dtgt_deg,
                      target_training_rule=tgt_rule, dtarget_lab_minus_rule_deg=dtgt_rule_deg)
  Path(f'{prefix}_summary.json').write_text(json.dumps(summary, indent=1) + '\n')
  if args.plot:
    plot(prefix, lab, tr, ref, rel_t, lab_pos, lab_axis, P, age_ms, joints, dq_deg, dtgt_deg, is_hold, is_pol, ok,
         summary, dt)
  if not args.quiet:
    digest(summary, prefix)
  return summary


def digest(s, prefix):
  t, a, p = s['timing'], s['alignment'], s['pen']
  c = s['input_checks']
  print(f"input checks: {'passed' if c['passed'] else 'FAILED (' + ', '.join(c['issues']) + '), aligned with --force'}"
        f"; frames {c['clip']['frame_min']}..{c['clip']['frame_max']}, start pose max |lab - ref frame 0| "
        f"{c['start_pose']['max_abs_deg']} deg (tol {c['start_pose']['tol_deg']:g})")
  print(f"log: {s['log']['rows']} rows ({s['log']['hold_rows']} HOLD, {s['log']['policy_rows']} POLICY, "
        f"{s['log']['done_rows']} DONE); abort_reason={s['log']['abort_reason']}")
  print(f"alignment ({a['rule']}): HOLD matched {a['hold_matched']} unmatched {a['hold_unmatched']}; "
        f"POLICY matched {a['policy_matched']} unmatched {a['policy_unmatched']}")
  print(f"timing: frames {t['policy_first_frame']}..{t['policy_last_frame']}, skipped {t['policy_frames_skipped']}, "
        f"repeated {t['policy_frames_repeated']}, ticks > 25 ms: {t['ticks_over_25ms']}")
  for segname in ('hold', 'policy'):
    b = p[segname]
    if b['lab_vs_ref_pos_cm'].get('n'):
      print(f"pen {segname}: lab-ref median {b['lab_vs_ref_pos_cm']['p50']:.2f} cm / "
            f"{b['lab_vs_ref_shaft_deg']['p50']:.1f} deg; sim-ref {b['sim_vs_ref_pos_cm'].get('p50', float('nan')):.2f}"
            f" cm / {b['sim_vs_ref_shaft_deg'].get('p50', float('nan')):.1f} deg; lab-ref median xyz (mm) "
            f"{b['lab_minus_ref_pos_mm_median_xyz']}")
  g = s['pen_age']
  if g['lab_ms'].get('n'):
    print(f"pen age (lab, lower bound): mean {g['lab_ms']['mean']:.1f} ms, p50 {g['lab_ms']['p50']:.1f}, "
          f"p95 {g['lab_ms']['p95']:.1f}, max {g['lab_ms']['max']:.1f}; > 80 ms: {100 * g['lab_share_over_80ms']:.1f} %"
          f" | sim: mean {g['sim_ms_whole_trace']['mean']:.1f} ms, max {g['sim_ms_whole_trace']['max']:.0f}")
  big = [(j['lab_joint'], j['lab_minus_sim_deg_median']) for j in s['joints']['hold']
         if j['lab_minus_sim_deg_median'] is not None and abs(j['lab_minus_sim_deg_median']) >= 1.0]
  print('joints, HOLD median lab - sim >= 1 deg:', big or 'none')
  print(f"targets outside the command range: {s['actions']['targets_outside_command_range']}; "
        f"lab target vs training rule: max {s['actions']['target_lab_minus_training_rule_deg'].get('max')} deg"
        + (' (the deploy clamps wider than training: M2 not fixed?)' if s['actions']['targets_outside_command_range']
           else ''))
  lt = s['lab_tracking']['first_policy_tick_over_5cm_or_60deg']
  print('first POLICY tick beyond 5 cm / 60 deg (observed pen):', lt)
  print(f'wrote {prefix}_aligned.csv, _aligned.npz, _summary.json')


def plot(prefix, lab, tr, ref, rel_t, lab_pos, lab_axis, P, age_ms, joints, dq_deg, dtgt_deg, is_hold, is_pol, ok,
         summary, dt):
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt

  ink, muted, grid = '#0b0b0b', '#52514e', '#e4e3df'
  lab_c, sim_c, ref_c = '#d6452a', '#2a78d6', '#0b0b0b'
  plt.rcParams.update({'font.size': 9, 'axes.edgecolor': muted, 'axes.labelcolor': ink, 'xtick.color': muted,
                       'ytick.color': muted, 'axes.grid': True, 'grid.color': grid, 'grid.linewidth': 0.6,
                       'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': '#fcfcfb',
                       'axes.facecolor': '#fcfcfb', 'savefig.facecolor': '#fcfcfb'})
  t0 = float(tr['meta']['timing']['hold_ticks']) * dt     # 0.98 s: sim t_s of the first POLICY tick
  ts = tr['t_s'] - t0
  tref = ref['t_s'] - t0
  logged = is_hold | is_pol

  def deco(ax):
    ax.axvspan(min(np.nanmin(rel_t[logged]) if logged.any() else -t0, -t0), 0, color='#ecebe7', lw=0, zorder=0)

  fig, axes = plt.subplots(3, 3, figsize=(13.5, 10))
  for c, axn in enumerate('xyz'):
    ax = axes[0, c]
    deco(ax)
    ax.plot(tref, ref['ref_pen_pos_palm'][:, c] * 100, color=ref_c, lw=1.1, ls='--', label='reference')
    ax.step(ts, tr['cam_pose_palm'][:, c] * 100, where='post', color=sim_c, lw=1.0, label='sim: camera model')
    ax.plot(rel_t[logged], lab_pos[logged, c] * 100, color=lab_c, lw=1.0, label='lab: pen_obs')
    ax.set_title(f'pen position {axn} (palm frame), cm', fontsize=9, loc='left')
  axes[0, 0].legend(fontsize=7, frameon=False)
  ax = axes[1, 0]
  deco(ax)
  ax.plot(rel_t[logged], P['lab_vs_ref_pos_cm'][logged], color=lab_c, lw=1.0, label='lab pen_obs vs reference')
  ax.plot(rel_t[logged], P['sim_vs_ref_pos_cm'][logged], color=sim_c, lw=1.0, label='sim camera vs reference')
  ax.axhline(5.0, color=muted, lw=0.8, ls='--')
  ax.set_title('observed position error to the reference, cm', fontsize=9, loc='left')
  ax.legend(fontsize=7, frameon=False)
  ax = axes[1, 1]
  deco(ax)
  ax.plot(rel_t[logged], P['lab_vs_ref_shaft_deg'][logged], color=lab_c, lw=1.0, label='lab')
  ax.plot(rel_t[logged], P['sim_vs_ref_shaft_deg'][logged], color=sim_c, lw=1.0, label='sim')
  ax.axhline(60.0, color=muted, lw=0.8, ls='--')
  ax.set_title('observed shaft-axis error to the reference, deg', fontsize=9, loc='left')
  ax = axes[1, 2]
  deco(ax)
  ax.plot(rel_t[logged], P['lab_vs_sim_axis_points_mm'][logged], color=ink, lw=1.0)
  ax.set_title('max |axis points lab - sim| (policy input), mm', fontsize=9, loc='left')
  for a in axes[:2].flat:
    a.set_xlabel('time from the first POLICY tick (s)')
  ax = axes[2, 0]
  bins = np.arange(0, max(200.0, float(np.nanmax(age_ms[logged])) + 10 if logged.any() else 200.0), 10.0)
  ax.hist(age_ms[logged], bins=bins, color=lab_c, alpha=0.7, density=True, label='lab pen_age (lower bound)')
  ax.hist(tr['cam_age_ticks'] * dt * 1000, bins=bins, color=sim_c, alpha=0.6, density=True, label='sim cam_age')
  ax.axvline(80, color=muted, lw=0.8, ls='--')
  ax.set_title('pen pose age, ms (dashed: 80 ms = trained max)', fontsize=9, loc='left')
  ax.legend(fontsize=7, frameon=False)
  names = [j['lab_joint'] for j in joints]
  x = np.arange(16)
  ax = axes[2, 1]
  for m, off, lbl, colr in ((is_hold & ok, -0.2, 'HOLD', '#8a8985'), (is_pol & ok, 0.2, 'POLICY', lab_c)):
    if m.any():
      ax.bar(x + off, np.nanmedian(dq_deg[m], axis=0), width=0.4, color=colr, label=lbl)
  ax.axhline(0, color=muted, lw=0.6)
  ax.set_xticks(x, names, rotation=90, fontsize=7)
  ax.set_title('median joint angle lab - sim, deg', fontsize=9, loc='left')
  ax.legend(fontsize=7, frameon=False)
  ax = axes[2, 2]
  m = is_pol & ok
  if m.any():
    ax.bar(x, np.nanmedian(np.abs(dtgt_deg[m]), axis=0), width=0.6, color=lab_c)
  ax.set_xticks(x, names, rotation=90, fontsize=7)
  ax.set_title('median |target lab - sim| (POLICY), deg', fontsize=9, loc='left')
  a_ = summary['alignment']
  fig.suptitle(f"{Path(summary['inputs']['log']).name} vs {summary['inputs']['trace_run']} "
               f"({summary['inputs']['trace_policy']}); HOLD aligned from the {a_['hold_align']}: matched "
               f"{a_['hold_matched']}, unmatched {a_['hold_unmatched']}; shaded = HOLD", fontsize=10, x=0.01,
               ha='left')
  fig.tight_layout(rect=(0, 0, 1, 0.96))
  fig.savefig(f'{prefix}_pen.png', dpi=100)
  plt.close(fig)

  fig, axes = plt.subplots(4, 4, figsize=(13, 10), sharex=True)
  for k, j in enumerate(joints):
    ax = axes.flat[k]
    deco(ax)
    ax.plot(tref, np.degrees(ref['ref_joint_pos'][:, k]), color=ref_c, lw=1.0, ls='--', label='reference')
    ax.plot(ts, np.degrees(tr['qpos_meas'][:, k]), color=sim_c, lw=1.0, label='sim measured')
    ax.plot(rel_t[logged], np.degrees(lab['qpos'][logged, k]), color=lab_c, lw=1.0, label='lab qpos')
    ax.plot(rel_t[logged], np.degrees(lab['target'][logged, k]), color='#eda100', lw=0.8, label='lab target')
    for lim in j['command_range_rad']:
      ax.axhline(np.degrees(lim), color=muted, lw=0.6, ls=':')
    ax.set_title(f"{j['training_joint']} = {j['lab_joint']} (id {j['servo_id']})", fontsize=8, loc='left')
  axes.flat[0].legend(fontsize=6.5, frameon=False)
  for ax in axes[3]:
    ax.set_xlabel('time from the first POLICY tick (s)')
  fig.suptitle('joint angles (deg), dotted = profile command range', fontsize=10, x=0.01, ha='left')
  fig.tight_layout(rect=(0, 0, 1, 0.96))
  fig.savefig(f'{prefix}_joints.png', dpi=90)
  plt.close(fig)


if __name__ == '__main__':
  main()
