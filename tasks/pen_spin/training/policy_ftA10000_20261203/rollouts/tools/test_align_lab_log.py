"""Self-test of align_lab_log.py on SYNTHETIC penspin_deploy --log files (no real lab log has been tested yet).

    python test_align_lab_log.py [--deploy-src PATH/TO/tasks/pen_spin/deploy] [--keep DIR] [--plot]

Builds logs in the deploy's exact format from ../nominal_seed7.npz, replaying the simulated run on an emulated
lab clock with known, injected deviations, runs align_lab_log.py on them and checks that it recovers them:

  variant A ("real hand"): 1.5 s HOLD (75 ticks, the sim holds 49), a 45 ms stall that makes the deploy's
    wall-clock frame index skip a frame, a 15 fps camera with 45 ms end-to-end latency (continuous ages,
    expected 45..112 ms), a +3 mm palm-x pen bias, random quaternion sign flips, joint offsets thumb_mcp +2 deg
    and index_pip -1 deg, N(0, 0.05) noise on the raw actions, and targets clamped to the MJCF/hard range (the
    bundle ctrl_range_rad) instead of the profile command range; pen_true is NaN as on the real hand.
  variant B ("twin"): the same without the stall, the clamp mismatch and the bias; pen_true present.

Both must pass the input checks. Then the input checks are tested on edited copies of log A, each of which must make
align_lab_log.py warn, write nothing and exit with status 3 (and run with --force, recording the failure):
  clip658     frames stretched to 0..657, as from a bundle with the old 658-frame clip_002 (M1); also run as a
              subprocess to check the real exit status
  clip601     frames squeezed to 0..600: the run completes (DONE) on frame 600, a clip of the wrong length
  start pose  thumb_pip +8 deg on every row: the hand is not at the v3n8 start pose at HOLD entry; passes with
              --hold-pose-tol-deg 10
  whole HOLD  --hold-pose-ticks 0 on the unedited log A fails, because the policy moves the hand during the hold

With --deploy-src (a checkout or `git archive` of tasks/pen_spin/deploy from branch share-penspin-handoff-20261201)
the log is written with the deploy's own `Log` class and targets come from its `ActionMap`; without it, an
identical local replica of both is used (float64 arrays from np.asarray(rows, dtype=float64), np.savez_compressed).
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('--trace', type=Path, default=HERE.parent / 'nominal_seed7.npz')
ap.add_argument('--deploy-src', type=Path, default=None, help='tasks/pen_spin/deploy (contains penspin_deploy/)')
ap.add_argument('--keep', type=Path, default=None, help='directory to keep the synthetic logs and outputs in')
ap.add_argument('--plot', action='store_true')
args = ap.parse_args()

spec = importlib.util.spec_from_file_location('align_lab_log', HERE / 'align_lab_log.py')
align = importlib.util.module_from_spec(spec)
spec.loader.exec_module(align)

if args.deploy_src is not None:
  sys.path.insert(0, str(args.deploy_src.resolve()))
  from penspin_deploy.control import ActionMap  # noqa: E402
  from penspin_deploy.loop import STATE_CODES, Log  # noqa: E402
  SOURCE = f'penspin_deploy from {args.deploy_src}'
else:
  SOURCE = 'local replica of penspin_deploy Log / ActionMap'
  STATE_CODES = {'ease': 0, 'frozen': 1, 'hold': 2, 'policy': 3, 'done': 4}

  class Log:  # penspin_deploy.loop.Log
    def __init__(self):
      self.rows = {k: [] for k in ('t', 'state', 'frame', 'qpos', 'qvel', 'pen_obs', 'pen_age', 'raw', 'target',
                                   'compute_ms', 'pen_true')}

    def add(self, **values):
      for key, rows in self.rows.items():
        rows.append(values[key])

    def arrays(self):
      return {key: np.asarray(rows, dtype=np.float64) for key, rows in self.rows.items()}

  class ActionMap:  # penspin_deploy.control.ActionMap
    def __init__(self, bundle):
      self.scale = bundle.action_scale
      self.lo, self.hi = bundle.residual_clip
      self.alpha = bundle.ema_alpha
      self.ctrl_lo, self.ctrl_hi = bundle.ctrl_range[:, 0], bundle.ctrl_range[:, 1]
      self.processed = np.zeros(bundle.num_joints, dtype=np.float32)

    def reset(self):
      self.processed[:] = 0.0

    def __call__(self, raw, reference_qpos):
      residual = np.clip(np.asarray(raw, dtype=np.float32) * self.scale, self.lo, self.hi)
      self.processed = (self.alpha * residual + (1.0 - self.alpha) * self.processed).astype(np.float32)
      return reference_qpos + self.processed

    def clamp(self, target):
      return np.clip(target, self.ctrl_lo, self.ctrl_hi)


def nlerp(q0, q1, w):
  q1 = np.where(np.sum(q0 * q1) < 0, -q1, q1)
  q = (1 - w) * q0 + w * q1
  return q / np.linalg.norm(q)


def make_log(path, tr, *, variant, rng):
  meta = tr['meta']
  dt = meta['timing']['control_dt_s']
  joints = meta['joints']
  hold_rows = np.nonzero(tr['hold'])[0]
  by_frame = {int(f): int(r) for r, f in zip(np.nonzero(tr['ref_step'] >= 0)[0], tr['ref_step'][tr['ref_step'] >= 0])}
  n_frames = meta['timing']['reference_frames']
  ref_q = np.array([tr['ref_joint_pos'][by_frame[f]] for f in range(n_frames)])
  real = variant == 'A'
  ctrl = np.array([j['hard_range_rad'] if real else j['command_range_rad'] for j in joints], dtype=np.float64)
  bundle = SimpleNamespace(action_scale=meta['action']['scale'], residual_clip=tuple(meta['action']['residual_clip']),
                           ema_alpha=meta['action']['ema_alpha'], ctrl_range=ctrl, num_joints=16)
  action = ActionMap(bundle)
  log = Log()
  q_off = np.zeros(16)
  q_off[0], q_off[6] = np.radians(2.0), np.radians(-1.0)       # thumb_mcp +2 deg, index_pip -1 deg
  bias = np.array([0.003, 0.0, 0.0]) if real else np.zeros(3)
  n_hold = 75
  hold_src = list(hold_rows) + [int(hold_rows[-1])] * (n_hold - len(hold_rows))
  # Emulated controller clock (penspin_deploy.loop.WallClock: absolute deadlines, backlog dropped).
  t0_hold = 7.0
  ticks = int(round(t0_hold / dt))
  tau = t0_hold
  plan = []                                                     # (t, state, frame, src_row)
  for j in range(n_hold):
    plan.append((tau, 'hold', 0, hold_src[j]))
    ticks += 1
    tau = ticks * dt + rng.uniform(0, 0.0005)
  clip_t0 = tau
  stall_at = 300 if real else None
  m = 0
  while True:
    elapsed = tau - clip_t0
    frame = int(min(max(round(elapsed * 50.0), 0), n_frames - 1))
    finishing = elapsed >= (n_frames - 1) / 50.0 - 1e-9
    plan.append((tau, 'done' if finishing else 'policy', frame, by_frame[frame]))
    if finishing:
      break
    end = tau + 0.002 + (0.045 if m == stall_at else 0.0)
    ticks += 1
    deadline = ticks * dt
    if end > deadline:
      if end - deadline > dt:
        ticks = int(end / dt)
      tau = end
    else:
      tau = deadline + rng.uniform(0, 0.0005)
    m += 1
  times = np.array([p[0] for p in plan])
  src = np.array([p[3] for p in plan])
  true_pos = tr['pen_pos_palm'][src]
  true_quat = tr['pen_quat_palm'][src]

  def true_pose_at(te):
    k = int(np.searchsorted(times, te, side='right')) - 1
    if k < 0:
      return true_pos[0], true_quat[0]
    if k >= len(times) - 1:
      return true_pos[-1], true_quat[-1]
    w = (te - times[k]) / (times[k + 1] - times[k])
    return (1 - w) * true_pos[k] + w * true_pos[k + 1], nlerp(true_quat[k], true_quat[k + 1], w)

  # 15 fps camera: exposure e_i = e0 + i/15, available at e_i + 45 ms; each tick takes the newest available frame.
  latency, period = 0.045, 1.0 / 15.0
  e0 = times[0] - 1.0 + rng.uniform(0, period)
  for (t, state, frame, s) in plan:
    if state == 'hold' and (not log.rows['state'] or log.rows['state'][-1] != STATE_CODES['hold']):
      action.reset()                                            # Controller.enter(HOLD)
    i = int(np.floor((t - latency - e0) / period))
    e = e0 + i * period
    pos, quat = true_pose_at(e)
    quat = quat * (-1.0 if rng.random() < 0.5 else 1.0)          # the observer's sign is arbitrary
    pen = np.concatenate((pos + bias, quat))
    age = (t - e) / dt
    raw = (tr['action_raw'][s] + rng.normal(0, 0.05, 16)).astype(np.float32)
    target = action.clamp(action(raw, ref_q[frame]))
    pen_true = np.full(7, np.nan) if real else np.concatenate((tr['pen_pos_palm'][s], tr['pen_quat_palm'][s]))
    log.add(t=t, state=STATE_CODES[state], frame=frame, qpos=tr['qpos_meas'][s] + q_off,
            qvel=tr['qvel_meas'][s] + rng.normal(0, 0.02, 16), pen_obs=pen, pen_age=age, raw=raw, target=target,
            compute_ms=rng.uniform(1.0, 3.0), pen_true=pen_true)
  np.savez_compressed(path, **log.arrays())                     # penspin_deploy.__main__: --log
  frames = np.array([p[2] for p in plan if p[1] != 'hold'])
  d = np.diff(frames)
  at_end = frames[1:] >= n_frames - 1          # extra ticks on the last frame are not "repeats"
  return dict(n_hold=n_hold, skipped=int(np.clip(d - 1, 0, None).sum()), repeated=int(((d == 0) & ~at_end).sum()),
              ticks_after_last_frame=int(((d == 0) & at_end).sum()))


def check(cond, msg):
  print(('PASS ' if cond else 'FAIL ') + msg)
  return bool(cond)


def run_align(argv):
  """align.main with stderr captured: (exit status, summary or None, stderr text)."""
  err = io.StringIO()
  with contextlib.redirect_stderr(err):
    try:
      return 0, align.main(argv), err.getvalue()
    except SystemExit as e:
      return e.code, None, err.getvalue()


def edited_log(src, dst, *, frame_scale=None, joint_offset_deg=None):
  """Copy of a synthetic log with the POLICY/DONE frames rescaled and/or one joint offset on every row."""
  with np.load(src) as d:
    data = {k: d[k].copy() for k in d.files}
  if frame_scale is not None:
    pol = data['state'] != STATE_CODES['hold']
    data['frame'][pol] = np.rint(data['frame'][pol] * frame_scale)
  if joint_offset_deg is not None:
    k, deg = joint_offset_deg
    data['qpos'][:, k] += np.radians(deg)
  np.savez_compressed(dst, **data)
  return dst


def input_check_cases(out, trace):
  """Logs that do not come from a v3n8 bundle, or do not start at its first pose, are refused unless --force."""
  ok = True
  base = out / 'synthetic_lab_log_A.npz'
  common = ['--trace', str(trace), '--ref-trace', str(trace), '--quiet']
  stop = align.EXIT_INPUT_CHECK
  print('--- input checks')
  # Old 658-frame clip_002 (M1): frames run past 630.
  p = edited_log(base, out / 'clip658_log.npz', frame_scale=657 / 630)
  pre = out / 'clip658'
  code, s, err = run_align([str(p), '--out-prefix', str(pre)] + common)
  ok &= check(code == stop and s is None and 'WARNING [clip, M1]' in err and 'reaches 657' in err
              and 'OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR' in err and not Path(f'{pre}_summary.json').exists(),
              f"clip658: exit {code}, nothing written, warning: {(err.splitlines() or [''])[0][:110]}...")
  cli = subprocess.run([sys.executable, '-B', str(HERE / 'align_lab_log.py'), str(p), '--out-prefix', str(pre)]
                       + common, capture_output=True, text=True)
  ok &= check(cli.returncode == stop and 'WARNING [clip, M1]' in cli.stderr,
              f'clip658 as a subprocess: exit status {cli.returncode}')
  code, s, err = run_align([str(p), '--out-prefix', str(pre), '--force'] + common)
  ic = (s or {}).get('input_checks', {})
  ok &= check(code == 0 and ic.get('forced') and ic.get('issues') == ['clip'] and ic['clip']['frame_max'] == 657
              and s['alignment']['policy_unmatched_outside_v3n8_frames'] > 0 and Path(f'{pre}_summary.json').exists(),
              f"clip658 --force: aligned, issues {ic.get('issues')}, "
              f"{(s or {}).get('alignment', {}).get('policy_unmatched_outside_v3n8_frames')} POLICY rows beyond frame "
              '630 left unmatched (not clipped)')
  # A clip of the wrong length that stays within 0..630: the run completes on frame 600.
  p = edited_log(base, out / 'clip601_log.npz', frame_scale=600 / 630)
  code, s, err = run_align([str(p), '--out-prefix', str(out / 'clip601')] + common)
  ok &= check(code == stop and 'WARNING [clip, M1]' in err and '(DONE) on frame 600, not on 630' in err,
              f'clip601 (DONE on frame 600): exit {code}')
  # Hand not at the v3n8 start pose: thumb_pip +8 deg.
  p = edited_log(base, out / 'startpose_log.npz', joint_offset_deg=(2, 8.0))
  code, s, err = run_align([str(p), '--out-prefix', str(out / 'startpose')] + common)
  ok &= check(code == stop and 'WARNING [start pose]' in err and 'thumb_pip +8.' in err and 'M1' in err,
              f'start pose thumb_pip +8 deg: exit {code}')
  code, s, err = run_align([str(p), '--out-prefix', str(out / 'startpose'), '--hold-pose-tol-deg', '10'] + common)
  ok &= check(code == 0 and s['input_checks']['passed'], f'start pose thumb_pip +8 deg with --hold-pose-tol-deg 10: '
              f"passes (max {s and s['input_checks']['start_pose']['max_abs_deg']} deg)")
  code, s, err = run_align([str(p), '--out-prefix', str(out / 'startpose'), '--force'] + common)
  sp = (s or {}).get('input_checks', {}).get('start_pose', {})
  ok &= check(code == 0 and s['input_checks']['forced'] and sp.get('joints_over_tol') == ['thumb_pip']
              and abs(sp['lab_minus_ref0_deg']['thumb_pip'] - 8.0) < 0.5,
              f"start pose --force: aligned, over tolerance {sp.get('joints_over_tol')} "
              f"({sp.get('lab_minus_ref0_deg', {}).get('thumb_pip')} deg)")
  # The whole-HOLD median is not a start-pose test: it fails even on the unedited synthetic log.
  code, s, err = run_align([str(base), '--out-prefix', str(out / 'wholehold'), '--hold-pose-ticks', '0'] + common)
  ok &= check(code == stop and 'WARNING [start pose]' in err,
              f'--hold-pose-ticks 0 (whole HOLD) flags even the replayed sim run: exit {code}')
  return ok


def main():
  out = args.keep or Path(tempfile.mkdtemp(prefix='align_test_'))
  out.mkdir(parents=True, exist_ok=True)
  tr = align.load_trace(args.trace)
  print(f'synthetic logs written with: {SOURCE}; trace {args.trace.name}; output dir {out}')
  rng = np.random.default_rng(0)
  ok = True
  for variant in ('A', 'B'):
    log_path = out / f'synthetic_lab_log_{variant}.npz'
    truth = make_log(log_path, tr, variant=variant, rng=rng)
    s = align.main([str(log_path), '--trace', str(args.trace), '--ref-trace', str(args.trace), '--quiet']
                   + (['--plot'] if args.plot else []))
    a, tm, pen, age, jh = s['alignment'], s['timing'], s['pen'], s['pen_age'], s['joints']['hold']
    print(f'--- variant {variant}: injected {truth}')
    ic = s['input_checks']
    ok &= check(ic['passed'] and ic['clip']['frame_max'] == 630 and ic['start_pose']['max_abs_deg'] < 5.0,
                f"input checks pass: frames {ic['clip']['frame_min']}..{ic['clip']['frame_max']}, start pose max "
                f"|lab - ref frame 0| {ic['start_pose']['max_abs_deg']} deg")
    ok &= check(a['hold_matched'] == 49 and a['hold_unmatched'] == truth['n_hold'] - 49,
                f"HOLD alignment from the start: matched {a['hold_matched']}, unmatched {a['hold_unmatched']}")
    ok &= check(a['policy_unmatched'] == 0, f"all POLICY rows matched by frame ({a['policy_matched']})")
    ok &= check(tm['policy_frames_skipped'] == truth['skipped'] and tm['policy_frames_repeated'] == truth['repeated']
                and tm['policy_ticks_after_last_frame'] == truth['ticks_after_last_frame'],
                f"frame skips {tm['policy_frames_skipped']} / repeats {tm['policy_frames_repeated']} / extra ticks on "
                f"the last frame {tm['policy_ticks_after_last_frame']} detected")
    off = {j['lab_joint']: j['lab_minus_sim_deg_median'] for j in jh}
    others = max(abs(v) for k, v in off.items() if k not in ('thumb_mcp', 'index_pip'))
    ok &= check(abs(off['thumb_mcp'] - 2.0) < 0.01 and abs(off['index_pip'] + 1.0) < 0.01 and others < 0.01,
                f"joint offsets recovered: thumb_mcp {off['thumb_mcp']}, index_pip {off['index_pip']}, others <= {others}")
    bx = pen['hold']['lab_minus_sim_pos_mm_median_xyz']
    want = 3.0 if variant == 'A' else 0.0
    # +-1 mm: the pen still settles during the hold and the lab camera is older (45..112 ms vs 20..80 ms).
    ok &= check(abs(bx[0] - want) < 1.0 and abs(bx[1]) < 1.0 and abs(bx[2]) < 1.0,
                f'pen bias recovered in HOLD (lab - sim median, mm): {bx}, injected x {want} (+-1 mm)')
    ok &= check(pen['hold']['lab_vs_sim_shaft_deg']['p50'] < 3.0,
                f"quaternion sign flips harmless: HOLD shaft lab vs sim median {pen['hold']['lab_vs_sim_shaft_deg']['p50']} deg")
    lm = age['lab_ms']
    ok &= check(44.9 <= lm['min'] and lm['max'] <= 112.0 and 72 <= lm['mean'] <= 85,
                f"pen age 15 fps + 45 ms: min {lm['min']}, mean {lm['mean']}, max {lm['max']} ms (expected 45..111.7, ~78)")
    nout = s['actions']['targets_outside_command_range']
    rule = s['actions']['target_lab_minus_training_rule_deg']
    if variant == 'A':
      ok &= check(nout > 0 and 0.5 < rule['max'] <= 1.0 + 1e-3,
                  f"hard-range clamp detected: {nout} targets outside the command range, rule diff max {rule['max']} deg")
    else:
      ok &= check(nout == 0 and rule['max'] < 1e-3,
                  f"command-range clamp: {nout} outside, rule diff max {rule['max']} deg")
    rms = [j['raw_lab_minus_sim_rms'] for j in s['joints']['policy']]
    ok &= check(all(0.04 < r < 0.06 for r in rms), f'raw noise 0.05 recovered (per-joint RMS {min(rms)}..{max(rms)})')
    if variant == 'B':
      ok &= check(s['pen_true'] is not None and s['pen_true']['obs_minus_true_pos_mm']['n'] > 0,
                  f"pen_true metrics present (obs - true median {s['pen_true']['obs_minus_true_pos_mm']['p50']} mm)")
    else:
      ok &= check(s['pen_true'] is None, 'no pen_true metrics for a real-hand log')
    print('    lab tracking:', s['lab_tracking']['first_policy_tick_over_5cm_or_60deg'],
          'median', s['lab_tracking']['median_pos_cm_before'], 'cm /', s['lab_tracking']['median_shaft_deg_before'], 'deg')
  # Smoke tests: alignment from the HOLD end, and a stress trace that ends before the clip does.
  s = align.main([str(out / 'synthetic_lab_log_A.npz'), '--trace', str(args.trace), '--ref-trace', str(args.trace),
                  '--hold-align', 'end', '--quiet', '--out-prefix', str(out / 'A_holdend')])
  ok &= check(s['alignment']['hold_matched'] == 49, 'HOLD alignment from the end runs')
  stress = sorted(HERE.parent.glob('stress_seed*.npz'))
  failed = [p for p in stress if align.load_trace(p)['meta']['summary'].get('outcome') == 'failed_tracking']
  if failed:
    s = align.main([str(out / 'synthetic_lab_log_A.npz'), '--trace', str(failed[0]), '--ref-trace', str(args.trace),
                    '--quiet', '--out-prefix', str(out / f'A_vs_{failed[0].stem}')] + (['--plot'] if args.plot else []))
    ok &= check(s['alignment']['policy_unmatched'] > 0 and s['pen']['policy']['lab_vs_ref_pos_cm']['n'] > 0,
                f"failed trace {failed[0].name}: {s['alignment']['policy_unmatched']} POLICY rows past its end are "
                'unmatched, reference metrics still computed')
  ok &= input_check_cases(out, args.trace)
  print('ALL PASS' if ok else 'SOME CHECKS FAILED')
  return 0 if ok else 1


if __name__ == '__main__':
  sys.exit(main())
