"""V3 references: a speed ladder between V2 (original timing) and V1 (4.6-5.7x slower).

Why V1 was so slow: it retimed unsmoothed joints. The source demonstration itself already has
high-frequency joint content (acceleration peaks ~37x/40x the nominal servo limit, 67%/83% of
frames over it), so local retiming had to stretch almost every interval. After V2's Gaussian
joint smoothing the same strict budget needs only ~1.7x/1.8x.

One shared geometry stage (cached), starting from the V2 references:
  1. Smooth the pen path as well (V2 smoothed only the hand; its pen path jitters more than the
     source data and inflates the wrench a support has to supply).
  2. Re-fit penetrations: finger-finger <= 0.8 mm, pen-hand <= 2 mm (V2 clip4 reached 10.3 mm),
     and optionally frames where every hand body lost the pen although contact goals exist.
  3. Trim a start that cannot be held still (clip2: the pen rests on two fingertips and falls
     within 0.2 s under the measured servo in V1, V2 and the source).
Then one timing stage per variant: local retiming (never faster than the source), calibrated so
the stored 50 Hz reference just fits the chosen servo speed/acceleration budget.

Each variant writes its own data directory, recipes and reports; V1/V2 and older references
are not modified. This prepares references only; it never trains a policy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V1 = HERE.parent / 'sim2real_20261130'
V2 = HERE.parent / 'sim2real_20261130_v2'
os.environ.setdefault('MPLCONFIGDIR', str(HERE / 'checks/mpl'))
sys.path.insert(0, str(V1))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.interpolate import PchipInterpolator  # noqa: E402
from scipy.ndimage import binary_dilation, gaussian_filter1d  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402
from scipy.spatial.transform import Slerp  # noqa: E402

import audit_demonstrations as A  # noqa: E402
import prepare_references as P  # noqa: E402

TAG_PREFIX = 'sim2real_20261130_'
GROUP_PREFIX = 'orcahand_v1_lab20261130_'
# speed/accel: fraction of the nominal 1900 ticks/s and 5000 ticks/s^2 the reference may use.
VARIANTS = {
  'v3o': dict(speed=None, accel=None, label='original timing; V3 geometry fixes only'),
  'v3n': dict(speed=1.0, accel=1.0, label='nominal servo budget (1900 ticks/s, 5000 ticks/s^2)'),
  'v3d': dict(speed=0.85, accel=0.8, label='slowest randomized servo (speed x0.85, acceleration x0.8)'),
  'v3s': dict(speed=0.68, accel=0.64, label='V1 budget: slowest randomized servo x0.8 margin'),
}
PEN_SIGMA_FRAMES = 2.0
SECOND_DEPTH_M = 0.0005
MAX_FINGER_PEN_M, MAX_PEN_HAND_M = 0.0008, 0.002
DEEP_PEN_HAND_M = 0.004
POLISH_ROUNDS, SPREAD_FRAMES, DELTA_SMOOTH_FRAMES = 8, 6, 1.5
WINDOW_PAD_FRAMES, SEQ_SMOOTH_WEIGHT, SEQ_DELTA_SIGMA, SEQ_JOINT_WINDOW_DEG = 6, 0.5, 1.0, 25.
DEEP_FINGER_M = 0.0015
MAX_LOST_GAP_M = 0.0005
HOLD_TEST_S, STABLE_RUN_S, TRIM_SEARCH_S = 1.0, 0.2, 4.0
RETIME_TARGET = 0.995  # stored-sample ratio to the variant budget after calibration


def sha(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finger_of(name):
  return name.split('_')[1]


def smooth_pose(pose, sigma):
  """Gaussian smoothing of positions and sign-continuous quaternions (wxyz)."""
  pos = gaussian_filter1d(pose[:, :3], sigma, axis=0, mode='nearest')
  quat = pose[:, 3:].copy()
  for k in range(1, len(quat)):
    if quat[k] @ quat[k - 1] < 0:
      quat[k] = -quat[k]
  quat = gaussian_filter1d(quat, sigma, axis=0, mode='nearest')
  quat /= np.linalg.norm(quat, axis=1, keepdims=True)
  return np.c_[pos, quat]


def pen_offsets(pen, old_pen):
  rot = P.to_rot(pen[:, 3:]) * P.to_rot(old_pen[:, 3:]).inv()
  return np.c_[pen[:, :3] - old_pen[:, :3], rot.as_rotvec()]


def pen_from_offsets(x, old_pen):
  rot = P.Rotation.from_rotvec(x[:, 3:]) * P.to_rot(old_pen[:, 3:])
  return np.c_[old_pen[:, :3] + x[:, :3], P.to_wxyz(rot)]


class SeqRepair(P.Repair):
  """Repair residuals plus an optional pull toward the previous fitted frame.

  Fitting a window frame by frame from the previous solution keeps consecutive frames on one
  joint configuration. V2 fitted frames independently; in clip4 (frames 146-207, middle + added
  ring targets) the fit jumped once between frames 189 and 190 to another middle-finger
  configuration (MCP about +23 deg), and V2's Gaussian joint smoothing blended the two
  configurations, pushing the middle distal link ~10 mm into the pen.
  """

  smooth_weight = 0.

  def residuals(self, x):
    base = super().residuals(x)
    if not self.smooth_weight:
      return base
    # Joints per rad, pen shift per cm, pen tilt per 0.1 rad.
    step = np.r_[x[:16] - self.x_prev[:16], (x[16:19] - self.x_prev[16:19]) / .01,
                 (x[19:22] - self.x_prev[19:22]) / .1]
    return np.r_[base, self.smooth_weight * step]


class Clip:
  """V2 geometry of one clip with the repair model and its contact targets."""

  def __init__(self, clip, profile, repair_lost_contact=True):
    self.clip, self.profile = clip, profile
    self.repair_lost_contact = repair_lost_contact
    folder = P.TASK / f'data/demo_repair/results/trajectory/02_continuous_single_axis__{clip}'
    with np.load(folder / 'reference.npz', allow_pickle=False) as f:
      self.old = {k: f[k].copy() for k in f.files}
    self.old_report = json.loads((folder / 'repair.json').read_text())['frames']
    v2_path = P.TRAIN / f'data/sim2real_20261130_v2/clips/{GROUP_PREFIX}v2/{clip}.npz'
    self.v2_path = v2_path
    with np.load(v2_path, allow_pickle=False) as f:
      self.q2 = f['reference_qpos'].astype(float)
      self.pen2 = f['object_pose_w'].astype(float)
    v2_report = json.loads((V2 / f'{clip}_v2_report.json').read_text())
    if v2_report['output_sha256'] != sha(v2_path):
      raise RuntimeError(f'{clip}: V2 runtime reference differs from its generation report')
    self.added = {int(k): v for k, v in v2_report['added_targets'].items()}
    self.lo, self.hi = np.array([j['command_range_rad'] for j in profile['joints']]).T
    m = mujoco.MjModel.from_xml_path(str(folder / 'scene.xml'))
    for i, lim in enumerate(np.array([j['hard_range_rad'] for j in profile['joints']])):
      m.jnt_range[m.actuator_trnid[i, 0]] = lim
      m.actuator_ctrlrange[i] = lim
    self.m = m
    self.prob = SeqRepair(m, self.lo, self.hi)
    self.prob.collision_weight = 20000.
    self.prob.collision_allowance = 0.00025
    self.gravity = np.r_[-m.opt.gravity * m.body_mass[self.prob.pen_body], np.zeros(3)]
    self.dt = float(self.old['frame_dt'])
    self.frames = len(self.q2)
    assert self.frames == len(self.old['object_pose_w'])

  def geometry(self, q, off, k):
    """Distances of hand bodies to the pen, worst finger-finger depth, worst pen-hand depth."""
    prob = self.prob
    x = np.r_[q, off]
    prob.set_frame({}, self.old['object_pose_w'][k], q, x, wrench=self.gravity)
    dist, push, _ = prob.pose(x)
    return dist, push, float(prob.collision_depths().max(initial=0)), float(-min(0.0, dist.min()))

  def targets(self, q, off):
    """V2 contact goals: source targets plus the second supporting finger V2 added."""
    desired = []
    names = self.prob.names
    for k in range(self.frames):
      dist, push, _, _ = self.geometry(q[k], off[k], k)
      goals = {}
      for n in self.old_report[k]['targets']:
        i = names.index(n)
        goals[n] = dict(depth=float(np.clip(-dist[i], 0.0001, 0.0008)), push=push[i].copy())
      for n in self.added.get(k, []):
        if n not in goals:
          i = names.index(n)
          goals[n] = dict(depth=SECOND_DEPTH_M, push=push[i].copy())
      desired.append(goals)
    return desired

  def depth_profile(self, q, off, with_gap=False):
    finger, pen, gap = np.zeros(self.frames), np.zeros(self.frames), np.zeros(self.frames)
    for k in range(self.frames):
      dist, _, finger[k], pen[k] = self.geometry(q[k], off[k], k)
      gap[k] = dist.min()
    return (finger, pen, gap) if with_gap else (finger, pen)

  def refit_windows(self, q, off, desired, log):
    """Sequential, warm-started re-fit of every violating stretch that contains a deep frame.

    Shallow, isolated violations are left to the bump polish: a sequential fit adds
    frame-to-frame roughness the retiming then has to pay for. A stretch is re-fitted as a
    whole, so the polish never bumps re-fitted frames back into the pen from a neighbour.
    """
    prob, old_pen = self.prob, self.old['object_pose_w']
    finger, pen = self.depth_profile(q, off)
    bad = (finger > MAX_FINGER_PEN_M) | (pen > MAX_PEN_HAND_M)
    deep = (finger > DEEP_FINGER_M) | (pen > DEEP_PEN_HAND_M)
    mask = binary_dilation(bad, iterations=WINDOW_PAD_FRAMES) if bad.any() else bad
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    windows = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if deep[a:b].any()]
    refit = []
    for a, b in windows:
      x_prev = np.r_[q[max(0, a - 1)], off[max(0, a - 1)]]
      fits = []
      for k in range(a, b):
        prob.smooth_weight = SEQ_SMOOTH_WEIGHT
        prob.set_frame(desired[k], old_pen[k], q[k], x_prev, wrench=self.gravity)
        lower, upper = prob.lower.copy(), prob.upper.copy()
        jw, pw = math.radians(SEQ_JOINT_WINDOW_DEG), np.r_[np.ones(3) * .008, np.ones(3) * math.radians(6)]
        lower[:16] = np.maximum(lower[:16], q[k] - jw)
        upper[:16] = np.minimum(upper[:16], q[k] + jw)
        lower[16:] = np.maximum(lower[16:], off[k] - pw)
        upper[16:] = np.minimum(upper[16:], off[k] + pw)
        empty = lower >= upper
        lower[empty] = np.r_[np.maximum(self.lo, q[k] - jw), off[k] - pw][empty]
        upper[empty] = np.r_[np.minimum(self.hi, q[k] + jw), off[k] + pw][empty]
        fit = least_squares(prob.residuals, np.clip(x_prev, lower, upper), bounds=(lower, upper),
                            diff_step=1e-3, max_nfev=300, ftol=1e-6, xtol=1e-6, gtol=1e-6)
        x_prev = fit.x
        fits.append(fit.x)
      prob.smooth_weight = 0.
      # Smooth the correction (not the pose), then cross-fade into the untouched neighbours.
      delta = gaussian_filter1d(np.array(fits) - np.c_[q[a:b], off[a:b]], SEQ_DELTA_SIGMA, axis=0, mode='nearest')
      for i, k in enumerate(range(a, b)):
        # Ramp only toward an untouched neighbour; a window at the clip start/end keeps its fit.
        w = min(1., (i + 1) / (WINDOW_PAD_FRAMES + 1) if a > 0 else 1.,
                (b - k) / (WINDOW_PAD_FRAMES + 1) if b < self.frames else 1.)
        q[k] = np.clip(q[k] + w * delta[i, :16], self.lo, self.hi)
        off[k] = off[k] + w * delta[i, 16:]
      refit.extend(range(int(a), int(b)))
    finger, pen = self.depth_profile(q, off)
    log(f'  sequential re-fit of {len(windows)} windows ({len(refit)} frames): worst finger '
        f'{1000*finger.max():.2f} mm, pen-hand {1000*pen.max():.2f} mm')
    return q, off, refit

  def polish(self, q, off, desired, log):
    """V2-style penetration repair, with wider pen/joint windows for deep frames.

    Also re-fits frames where every hand body lost the pen (gap > MAX_LOST_GAP_M) although the
    frame has contact goals: retiming stretches such unsupported moments in time.
    """
    prob, frames = self.prob, self.frames
    bump = np.hanning(2 * SPREAD_FRAMES + 3)[1:-1]
    has_goal = np.array([bool(g) for g in desired])
    touched = set()
    for rnd in range(POLISH_ROUNDS):
      finger, pen, gap = self.depth_profile(q, off, with_gap=True)
      lost = (gap > MAX_LOST_GAP_M) & has_goal & self.repair_lost_contact
      bad = np.flatnonzero((finger > MAX_FINGER_PEN_M) | (pen > MAX_PEN_HAND_M) | lost)
      log(f'  polish round {rnd}: {len(bad)} frames, worst finger {1000*finger.max():.2f} mm, '
          f'pen-hand {1000*pen.max():.2f} mm, lost contact {int(lost.sum())}')
      if not len(bad):
        break
      dq, doff = np.zeros_like(q), np.zeros_like(off)
      grow = 1 + rnd // 3
      for k in bad:
        deep = pen[k] > DEEP_PEN_HAND_M
        x = np.r_[q[k], off[k]]
        prob.set_frame(desired[k], self.old['object_pose_w'][k], q[k], x, wrench=self.gravity)
        jw = math.radians(min(30., (8. if deep else 4.) * grow))
        pw = np.r_[np.ones(3) * min(.012, (.006 if deep else .003) * grow),
                   np.ones(3) * math.radians(min(10., (5. if deep else 2.) * grow))]
        prob.lower[:16] = np.maximum(self.lo, q[k] - jw)
        prob.upper[:16] = np.minimum(self.hi, q[k] + jw)
        prob.lower[16:] = off[k] - pw
        prob.upper[16:] = off[k] + pw
        fit = least_squares(prob.residuals, np.clip(x, prob.lower, prob.upper),
                            bounds=(prob.lower, prob.upper), diff_step=1e-3,
                            max_nfev=300 if deep else 200, ftol=1e-6, xtol=1e-6, gtol=1e-6)
        for j, w in zip(range(k - SPREAD_FRAMES, k + SPREAD_FRAMES + 1), bump):
          if 0 <= j < frames:
            # Largest correction wins, so overlapping bumps never exceed a single fix.
            for arr, delta in ((dq, fit.x[:16] - q[k]), (doff, fit.x[16:] - off[k])):
              arr[j] = np.where(np.abs(w * delta) > np.abs(arr[j]), w * delta, arr[j])
        touched.add(int(k))
      q = np.clip(q + gaussian_filter1d(dq, DELTA_SMOOTH_FRAMES, axis=0, mode='nearest'), self.lo, self.hi)
      off = off + gaussian_filter1d(doff, DELTA_SMOOTH_FRAMES, axis=0, mode='nearest')
    return q, off, sorted(touched)

  def hold_survival(self, q, pen, frames):
    """Static hold of each frame under the nominal measured servo, pen free (audit method)."""
    arrays = dict(reference_qpos=q, object_pose_w=pen,
                  wrist_pose_w=np.repeat(self.old['wrist_pose_w'][0:1], len(q), axis=0))
    s = A.setup(A.model_for(self.profile, True), arrays, self.profile)
    return np.array([A.rollout(s, int(k), HOLD_TEST_S, True, self.profile, hold=True)[0]['survival_s']
                     for k in frames])

  def stable_start(self, q, pen, log):
    step = 2
    search = np.arange(0, min(self.frames, round(TRIM_SEARCH_S / self.dt)), step)
    held = self.hold_survival(q, pen, search) >= HOLD_TEST_S - 1e-9
    need = max(1, round(STABLE_RUN_S / (step * self.dt)))
    for i in range(len(search) - need + 1):
      if held[i:i + need].all():
        log(f'  first statically holdable run starts at frame {search[i]} ({search[i]*self.dt:.2f} s)')
        return int(search[i]), dict(searched_frames=search.tolist(), hold_ok=held.tolist())
    log('  no holdable run in the search window; start left unchanged')
    return 0, dict(searched_frames=search.tolist(), hold_ok=held.tolist())


def build_geometry(clip, profile, trim, repair_lost_contact, log):
  c = Clip(clip, profile, repair_lost_contact)
  cache = HERE / f'cache/{clip}_v3_geometry.npz'
  # Everything the cached geometry and trim depend on: code (repair residuals, hold test,
  # measured servo) and source data, not only this script.
  folder = P.TASK / f'data/demo_repair/results/trajectory/02_continuous_single_axis__{clip}'
  scripts = P.TASK / 'data/demo_repair/scripts'
  deps = [Path(__file__), Path(P.__file__), Path(A.__file__), scripts / 'repair_trajectory.py',
          scripts / 'contact_map.py', scripts / 'repair_first_frame.py', scripts / 'portable_scene.py',
          P.TRAIN / 'mdp/lab20261130.py', P.TASK / 'policies/clip002_004_dr_scratch/deploy/scene.mjb',
          folder / 'reference.npz', folder / 'repair.json', folder / 'scene.xml', c.v2_path,
          V2 / f'{clip}_v2_report.json']
  # Meshes and other assets the repair scene references (relative to the scene file).
  deps += sorted({(folder / f).resolve() for f in re.findall(r'file="([^"]+)"', (folder / 'scene.xml').read_text())})
  fingerprint = hashlib.sha256(json.dumps(dict(profile=profile, trim=trim, lost=repair_lost_contact,
      mujoco=mujoco.__version__, deps={os.path.relpath(p, P.TASK): sha(p) for p in deps}),
      sort_keys=True).encode()).hexdigest()
  if cache.is_file():
    with np.load(cache, allow_pickle=False) as f:
      if str(f['fingerprint']) == fingerprint:
        log(f'{clip}: reusing geometry cache')
        return c, f['q'].copy(), f['pen'].copy(), int(f['start']), json.loads(str(f['info']))
  log(f'{clip}: V3 geometry from V2 ({c.frames} frames)')
  old_pen = c.old['object_pose_w']
  off2 = pen_offsets(c.pen2, old_pen)
  finger2, pen2 = c.depth_profile(c.q2, off2)
  desired = c.targets(c.q2, off2)
  pen_s = smooth_pose(c.pen2, PEN_SIGMA_FRAMES)
  off = pen_offsets(pen_s, old_pen)
  q = c.q2.copy()
  finger_s, pen_s_depth = c.depth_profile(q, off)
  log(f'  after pen smoothing: worst finger {1000*finger_s.max():.2f} mm, pen-hand {1000*pen_s_depth.max():.2f} mm')
  q, off, refit = c.refit_windows(q, off, desired, log)
  q, off, polished = c.polish(q, off, desired, log)
  finger3, pen3, gap3 = c.depth_profile(q, off, with_gap=True)
  _, _, gap2 = c.depth_profile(c.q2, off2, with_gap=True)
  pen = pen_from_offsets(off, old_pen)
  start, trim_info = (c.stable_start(q, pen, log) if trim else (0, {}))
  info = dict(v2_max_finger_mm=1000 * finger2.max(), v2_max_pen_hand_mm=1000 * pen2.max(),
              max_finger_mm=1000 * finger3.max(), max_pen_hand_mm=1000 * pen3.max(),
              frames_pen_hand_over_2mm=int((pen3 > .002).sum()),
              frames_finger_over_0p8mm=int((finger3 > .0008).sum()),
              frames_all_hand_gap_over_0p5mm=int((gap3 > MAX_LOST_GAP_M).sum()),
              v2_frames_all_hand_gap_over_0p5mm=int((gap2 > MAX_LOST_GAP_M).sum()),
              sequential_refit_frames=refit, polished_frames=polished, pen_sigma_frames=PEN_SIGMA_FRAMES,
              repair_lost_contact=repair_lost_contact,
              trim_start_frame=start, trim=trim_info,
              max_joint_change_from_v2_deg=float(np.degrees(np.abs(q - c.q2).max())),
              max_pen_shift_from_v2_mm=float(1000 * np.linalg.norm(pen[:, :3] - c.pen2[:, :3], axis=1).max()))
  cache.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(cache, q=q, pen=pen, start=start, fingerprint=fingerprint, info=json.dumps(info))
  return c, q, pen, start, info


def link_positions(c, q):
  m, prob = c.m, c.prob
  original = list(c.old['link_names'])
  rename = {'right_palm': 'right_palm_link'}
  for i, f in enumerate(('thumb', 'index', 'middle', 'ring', 'pinky'), 1):
    for j, part in enumerate(('mp', 'pp', 'ip', 'dp') if i == 1 else ('mp', 'pp', 'ip'), 1):
      rename[f'right_{f}_{part}'] = f'right_finger{i}_link{j}'
  links = ['right_palm_link'] + [f'right_finger{i}_link{j}' for i in range(1, 6) for j in range(1, 5 if i == 1 else 4)]
  ordered = [original.index(next(n for n in original if rename.get(n) == key)) for key in links]
  bodyids = [m.body(n).id for n in original]
  out = []
  for row in q:
    prob.d.qpos[prob.qadr] = row
    mujoco.mj_kinematics(m, prob.d)
    out.append(prob.d.xpos[bodyids][ordered].copy())
  return np.array(out)


def _sample(c, q, knots, qp, dt):
  times = np.arange(len(q)) * dt
  count = math.ceil(knots[-1] / dt) + 1
  new_t = np.minimum(np.arange(count) * dt, knots[-1])
  return new_t, np.interp(new_t, knots, times), np.clip(qp(new_t), c.lo, c.hi)


def sampled_ratio(c, newq, speed, accel):
  """Worst stored-reference speed/acceleration as a fraction of the budget (float32 as saved)."""
  slopes = np.abs([j['rad_per_tick'] for j in c.profile['joints']])
  q = newq.astype(np.float32).astype(float)
  vel = np.diff(q, axis=0) / c.dt
  acc = np.diff(vel, axis=0) / c.dt
  return max(float(np.max(np.abs(vel) / (1900 * speed * slopes))),
             float(np.max(np.abs(acc) / (5000 * accel * slopes))))


def retime(c, q, pen, variant):
  """Local retiming calibrated on the stored 50 Hz samples.

  P.retime_path bounds the analytic PCHIP derivatives with extra growth margins, which leaves
  the 50 Hz reference at only ~67-80% of its budget. Scale the budget handed to it up; the
  sampled ratio is not monotonic in that scale, so search a grid (then refine around the best)
  and keep the shortest reference that still fits the true budget.
  """
  dt = c.dt
  times = np.arange(len(q)) * dt
  if variant['speed'] is None:
    return q.copy(), pen.copy(), times.copy(), times / dt, dict(iterations=0, budget_scale=None)
  slopes = np.abs([j['rad_per_tick'] for j in c.profile['joints']])
  vlim = 1900 * variant['speed'] * slopes
  alim = 5000 * variant['accel'] * slopes

  def attempt(scale):
    knots, qp, iterations = P.retime_path(q, dt, vlim * scale, alim * scale)
    new_t, source_t, newq = _sample(c, q, knots, qp, dt)
    return sampled_ratio(c, newq, variant['speed'], variant['accel']), (knots, qp, iterations, new_t, source_t, newq)

  ratio, best = attempt(1.0)
  assert ratio <= 1 + 1e-6, ratio
  best_scale = 1.0
  coarse = np.round(np.arange(1.05, 2.0001, .05), 4)
  for grid in (coarse, None):
    if grid is None:  # refine around the best coarse scale
      grid = np.round(best_scale + np.arange(-.04, .0401, .01), 4)
    for scale in grid:
      if scale <= 1.0:
        continue
      r, result = attempt(float(scale))
      if r <= RETIME_TARGET and len(result[5]) < len(best[5]):
        best, best_scale = result, float(scale)
  knots, qp, iterations, new_t, source_t, newq = best
  pos = PchipInterpolator(knots, pen[:, :3])(new_t)
  rot = Slerp(knots, P.to_rot(pen[:, 3:]))(new_t)
  return newq, np.c_[pos, P.to_wxyz(rot)], new_t, source_t / dt, dict(iterations=iterations, budget_scale=best_scale)


def write_variant(tag, variant, results, profile, log):
  data = P.TRAIN / f'data/{TAG_PREFIX}{tag}'
  group = GROUP_PREFIX + tag
  catalog = data / 'clips' / group
  catalog.mkdir(parents=True, exist_ok=True)
  entries, refs, reports = [], {}, {}
  slopes = np.abs([j['rad_per_tick'] for j in profile['joints']])
  for clip, (c, q, pen, start, info) in results.items():
    q_t, pen_t = q[start:], pen[start:]
    newq, newpen, _, src_frames, timing = retime(c, q_t, pen_t, variant)
    links = link_positions(c, newq)
    wrist = np.repeat(c.old['wrist_pose_w'][0:1], len(newq), axis=0)
    path = catalog / f'{clip}.npz'
    np.savez_compressed(path, reference_qpos=newq.astype(np.float32), wrist_pose_w=wrist.astype(np.float32),
                        object_pose_w=newpen.astype(np.float32), link_pos_w=links.astype(np.float32))
    stored_q = np.load(path)['reference_qpos'].astype(float)
    vel = np.diff(stored_q, axis=0) / c.dt
    acc = np.diff(vel, axis=0) / c.dt
    # Geometry of the resampled frames (interpolation can create new contacts).
    old_pen = c.old['object_pose_w']
    src = np.clip(np.rint(src_frames).astype(int) + start, 0, c.frames - 1)
    finger, pen_depth = np.zeros(len(newq)), np.zeros(len(newq))
    for k in range(len(newq)):
      off = pen_offsets(newpen[k:k + 1], old_pen[src[k]:src[k] + 1])[0]
      _, _, finger[k], pen_depth[k] = c.geometry(newq[k], off, int(src[k]))
    np.savez_compressed(HERE / f'reports/{tag}_{clip}_preparation.npz',
                        source_frame_for_training=src_frames + start, trim_start_frame=start,
                        command_range_rad=np.c_[c.lo, c.hi])
    entry = dict(clip_id=clip, file=path.name, sha256=sha(path))
    entries.append(entry)
    duration = (len(newq) - 1) * c.dt
    source_duration = (c.frames - 1 - start) * c.dt
    refs[clip] = dict(frames=len(newq), duration_s=duration, time_scale=duration / source_duration,
                      trim_start_s=start * c.dt, sha256=entry['sha256'])
    report = dict(variant=tag, clip=clip, label=variant['label'], source_v2_sha256=sha(c.v2_path),
                  output_sha256=entry['sha256'], frames=len(newq), duration_s=duration,
                  source_duration_after_trim_s=source_duration, time_scale=duration / source_duration,
                  trim_start_frame=start, trim_start_s=start * c.dt, timing=timing,
                  budget_speed_fraction=variant['speed'], budget_acceleration_fraction=variant['accel'],
                  max_velocity_ratio_to_nominal=float(np.max(np.abs(vel) / (1900 * slopes))),
                  max_acceleration_ratio_to_nominal=float(np.max(np.abs(acc) / (5000 * slopes))),
                  frames_acceleration_above_nominal=int((np.abs(acc) / (5000 * slopes) > 1).any(1).sum()),
                  max_velocity_ratio_to_slowest_dr=float(np.max(np.abs(vel) / (1900 * .85 * slopes))),
                  max_acceleration_ratio_to_slowest_dr=float(np.max(np.abs(acc) / (5000 * .8 * slopes))),
                  angles_within_command_range=bool(np.all(stored_q >= c.lo - 1e-6) and np.all(stored_q <= c.hi + 1e-6)),
                  max_interfinger_penetration_mm=float(1000 * finger.max()),
                  max_pen_hand_penetration_mm=float(1000 * pen_depth.max()),
                  geometry=info, preparation_script_sha256=sha(__file__),
                  validation='Geometry, limits and reference command rates only; not a learned policy '
                             'or proof of dynamic grasp stability. See the V3 audit.')
    (HERE / 'reports').mkdir(exist_ok=True)
    P.write_json(HERE / f'reports/{tag}_{clip}.json', report)
    reports[clip] = report
    log(f'{tag} {clip}: {len(newq)} frames, {duration:.2f} s (x{report["time_scale"]:.2f}), '
        f'v/nom {report["max_velocity_ratio_to_nominal"]:.2f}, a/nom {report["max_acceleration_ratio_to_nominal"]:.2f}, '
        f'finger {report["max_interfinger_penetration_mm"]:.2f} mm, pen-hand {report["max_pen_hand_penetration_mm"]:.2f} mm')
  index = catalog / 'index.json'
  previous = {e['clip_id']: e for e in json.loads(index.read_text())['clips']} if index.is_file() else {}
  previous.update({e['clip_id']: e for e in entries})
  P.write_json(index, dict(schema='wuji_pen_spin_clips:1', group_id=group,
      group_name=f'OrcaHand measured 2026-11-30 {tag}: {variant["label"]}', frame_dt=0.02,
      clip_count=len(previous), clips=[previous[k] for k in sorted(previous)]))
  manifest = data / 'references.json'
  old_refs = json.loads(manifest.read_text())['clips'] if manifest.is_file() else {}
  old_refs.update(refs)
  P.write_json(manifest, dict(schema='orcahand.lab-references.v1', clips=dict(sorted(old_refs.items()))))
  for suffix, clips in [('clip2', ['clip_002']), ('clip4', ['clip_004']), ('clip2_clip4', ['clip_002', 'clip_004'])]:
    if all(cl in previous for cl in clips):
      P.write_json(P.TRAIN / f'data/recipe/lab20261130_{tag}_{suffix}.json',
                   dict(schema='wuji_pen_spin_recipe:1', clips=[f'{group}/{cl}' for cl in clips]))
  return reports


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument('--clips', nargs='+', choices=['clip_002', 'clip_004'], default=['clip_002', 'clip_004'])
  ap.add_argument('--variants', nargs='+', choices=sorted(VARIANTS), default=list(VARIANTS))
  ap.add_argument('--no-trim', action='store_true', help='keep an unstable start')
  ap.add_argument('--no-lost-contact-repair', action='store_true',
                  help='do not re-fit frames where every hand body lost the pen')
  args = ap.parse_args()
  torch.set_num_threads(1)
  profile = json.loads((P.DATA / 'profile.json').read_text())
  (HERE / 'reports').mkdir(parents=True, exist_ok=True)
  log_lines = []

  def log(msg):
    print(msg, flush=True)
    log_lines.append(msg)
  results = {clip: build_geometry(clip, profile, not args.no_trim, not args.no_lost_contact_repair, log)
             for clip in args.clips}
  summary = {}
  for tag in args.variants:
    summary[tag] = write_variant(tag, VARIANTS[tag], results, profile, log)
  keys = ['duration_s', 'time_scale', 'trim_start_s', 'max_velocity_ratio_to_nominal',
          'max_acceleration_ratio_to_nominal', 'max_interfinger_penetration_mm', 'max_pen_hand_penetration_mm']
  # Summary from every report on disk, so a single-clip rerun keeps the other clip's rows.
  table = {}
  for path in sorted((HERE / 'reports').glob('v3*_clip_00?.json')):
    r = json.loads(path.read_text())
    table.setdefault(r['variant'], {})[r['clip']] = {k: r[k] for k in keys}
  P.write_json(HERE / 'reports/summary.json', table)
  with open(HERE / 'reports/prepare_log.txt', 'a') as f:
    f.write(f'=== prepare_v3.py {sha(__file__)[:12]} clips={args.clips} variants={args.variants}\n')
    f.write('\n'.join(log_lines) + '\n')
  print(json.dumps(table, indent=2))


if __name__ == '__main__':
  main()
