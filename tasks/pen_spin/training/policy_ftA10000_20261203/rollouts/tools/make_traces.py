"""Per-control-step simulation traces of the released pen-spin policy (ftA 10000), for lining up against lab logs.

All runs use task OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR, i.e. the v3n8 reference (Wuji clip_002 retargeted):
the Wuji official pen-spin dataset clip 02_continuous_single_axis/clip_002 (MediaPipe hand landmarks + pen pose,
50 Hz) retargeted to OrcaHand v1, refitted to the joint ranges measured on the lab hand on 2026-11-30, V3 "v3n"
variant (trimmed at source frame 92 = 1.84 s, retimed x1.228), sliced at v3n frame 64 = source 0.818 s after the
trim (631 frames). It is NOT a lab recording.

  nominal_seed7   play config: nominal measured servo, no DR, noiseless 15 Hz camera model, no disturbances,
                  1 s hold of the first frame, run until reference_end; the same setup as the internal script
                  eval_20261203/record_policy2.py (internal, not shipped; provenance only).
  stress scan     seeds 1..10 (--stress-scan) under the training config with startup DR, observation noise and
                  the disturbance curriculum at full strength; the same setup as the internal scripts
                  eval_20261203/eval_ckpts3.py --mode stress and eval_20261203/record_stress.py (internal, not
                  shipped; provenance only): curriculum total_env_steps=0 / warmup_env_steps=-1, uniform sampling,
                  first_frame_hold_prob=1.0, first_frame_hold_s=(1.0, 1.0), the 5 cm / 60 deg failure terminations
                  removed. A stress run stops 1 s after its first 5 cm / 60 deg failure (or at reference_end, or
                  when the env itself terminates, e.g. "unstable" in the same step the pen is lost).
                  Every seed's outcome goes to summary.json. Trace files are written only for two seeds:
                  the lowest-numbered seed that SUCCEEDS and the lowest-numbered seed whose first failure happens
                  DURING TRACKING (ref_step >= 0, i.e. not in the 1 s start hold). Stale stress_seed<N>.* files of
                  other seeds in --out are deleted after a complete scan.

Every control step k (50 Hz) gives one row. Row k is the tick at which the policy reads observation k and issues
action k: the state columns are the simulator state at that instant (the instant the observation was computed),
the action/target columns are what the policy commands at that tick, and the eval_* columns are the
5 cm / 60 deg check of eval_20261203/eval_ckpts3.py (internal, not shipped; provenance only), evaluated after
the 20 ms of physics that follow (reference frame not yet advanced). See ../README.md for every column.

Outputs (in --out, default: the rollouts directory this script lives in):
  <run>.npz          every array; keys "columns" (JSON: per-key shape/units/frame/description) and "meta" (JSON)
  <run>.csv          flat table of the most useful columns (joint columns named <qty>.<training_joint>.<lab_joint>)
  <run>_pen.png      pen position / shaft axis in the palm frame vs the reference, errors, source-time mapping
  <run>_joints.png   measured joints vs reference vs commanded target (16 panels)
  summary.json       outcome of every run (including every scanned stress seed) and the selection

Usage (any working directory; all paths default to the handoff layout relative to this file):
  python release/policy_ftA10000_20261203/rollouts/tools/make_traces.py
  python make_traces.py --ckpt <CKPT_DIR>/model_10000.pt --wuji-root <WORKSPACE>/tasks/reorient/wuji-mjlab
  python make_traces.py --runs stress:4 --stress-scan none --out <OUT_DIR>   # one extra trace, no selection
Needs the handoff venv (mjlab 1.6, rsl_rl 5.4.2, torch, mujoco, matplotlib). CPU only, about 15 s per run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent            # .../rollouts/tools
ROLLOUTS = HERE.parent                            # .../rollouts
HANDOFF = HERE.parents[3]                         # .../penspin_handoff_20261201
DEFAULT_WUJI = HANDOFF / 'orcahand_training_workspace/tasks/reorient/wuji-mjlab'
# The released checkpoint: ftA iteration 10000 of run carc_checkpoints/runpod/2026-12-03_10-32-53_ftA (internal,
# not shipped; provenance only). The release copy ../../policy/model_10000.pt and the training-run file are
# byte-identical (sha256 below). RELEASED_RUN is recorded in the outputs as provenance; it is not a path to load.
RELEASED_LABEL = 'ftA 10000'
RELEASED_RUN = 'carc_checkpoints/runpod/2026-12-03_10-32-53_ftA'
RELEASED_SHA256 = '3c7d7c4bbecdd21e93290f3510800684c30964e917c884420fe4d1709ac216dd'
DEFAULT_CKPT = ROLLOUTS.parent / 'policy/model_10000.pt'
DEFAULT_REPORTS = HANDOFF / 'orcahand_training_workspace/tasks/pen_spin/training/sim2real_20261130_v3/reports'
TASK = 'OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR'
REFERENCE_NAME = 'the v3n8 reference (Wuji clip_002 retargeted)'

ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('--wuji-root', type=Path, default=DEFAULT_WUJI, help='wuji-mjlab checkout (contains src/wuji_mjlab)')
ap.add_argument('--ckpt', type=Path, default=DEFAULT_CKPT,
                help=f'rsl_rl checkpoint (default ../policy/model_10000.pt; the same file as {RELEASED_RUN}/'
                     'model_10000.pt)')
ap.add_argument('--reports', type=Path, default=DEFAULT_REPORTS,
                help='sim2real_20261130_v3/reports (v3n / v3n8 *_clip_002_preparation.npz)')
ap.add_argument('--out', type=Path, default=ROLLOUTS)
ap.add_argument('--runs', nargs='*', default=['nominal:7'],
                help='explicit runs, mode:seed with mode in nominal|stress; always written')
ap.add_argument('--stress-scan', default='1-10',
                help='stress seeds to scan, "A-B" or "A,B,C", or "none"; every outcome goes to summary.json, trace '
                     'files only for the lowest-numbered success and the lowest-numbered tracking failure')
ap.add_argument('--tail-s', type=float, default=1.0, help='stress: seconds kept after the first failure')
ap.add_argument('--threads', type=int, default=8)
ap.add_argument('--no-plots', action='store_true')
args = ap.parse_args()
# The script chdirs into --wuji-root below: make every user path absolute first.
for _k in ('wuji_root', 'ckpt', 'reports', 'out'):
  setattr(args, _k, getattr(args, _k).expanduser().resolve())


def parse_seeds(spec: str) -> list[int]:
  if spec.strip().lower() in ('', 'none'):
    return []
  if re.fullmatch(r'\d+-\d+', spec.strip()):
    a, b = (int(v) for v in spec.split('-'))
    return list(range(a, b + 1))
  return [int(v) for v in spec.split(',')]


def sha256_of(path: Path) -> str:
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 20), b''):
      h.update(chunk)
  return h.hexdigest()


SCAN_SEEDS = parse_seeds(args.stress_scan)
CKPT_SHA256 = sha256_of(args.ckpt)
POLICY_LABEL = RELEASED_LABEL if CKPT_SHA256 == RELEASED_SHA256 else f'{args.ckpt.name} (NOT the released {RELEASED_LABEL})'
if CKPT_SHA256 != RELEASED_SHA256:
  print(f'WARNING: {args.ckpt} has sha256 {CKPT_SHA256}, not the released {RELEASED_LABEL} ({RELEASED_SHA256})',
        flush=True)

tmp = Path(tempfile.gettempdir())
os.environ.setdefault('MPLCONFIGDIR', str(tmp / 'mpl'))
os.environ.setdefault('WARP_CACHE_PATH', str(tmp / 'warp'))
os.chdir(args.wuji_root)
sys.path.insert(0, str(args.wuji_root / 'src'))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import wuji_mjlab.tasks  # noqa: E402,F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.managers.scene_entity_config import SceneEntityCfg  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_runner_cls  # noqa: E402
from mjlab.utils.lab_api.math import combine_frame_transforms, quat_apply, quat_inv  # noqa: E402
from wuji_mjlab.tasks.pen_spin.config.orcahand_v1.env_cfgs import (  # noqa: E402
  ORCAHAND_V1_DISTAL_LINKS,
  ORCAHAND_V1_FIXED_WRIST_POSE_W,
)
from wuji_mjlab.tasks.pen_spin.mdp.lab20261130 import load_profile, measured_joint_pos, measured_joint_vel  # noqa: E402
from wuji_mjlab.tasks.pen_spin.mdp.observations import (  # noqa: E402
  bounded_object_pose_to_points_wrist_local,
  object_pose_to_points_wrist_local,
  object_pose_wrist_local,
  object_position_error,
  object_shaft_direction_error,
)
from wuji_mjlab.tasks.pen_spin.mdp.terminations import (  # noqa: E402
  object_position_error_exceeded,
  object_shaft_direction_error_exceeded,
)
from wuji_mjlab.utils.task_cfg_utils import prepare_task_cfgs  # noqa: E402

torch.set_num_threads(args.threads)
args.out.mkdir(parents=True, exist_ok=True)

# Source time: v3n8 frame i was cut from v3n frame i + 64; source frames count the frames (50 Hz) of the Wuji
# official pen-spin dataset clip 02_continuous_single_axis/clip_002 that the reference was retargeted from.
SRC_V3N = np.load(args.reports / 'v3n_clip_002_preparation.npz')['source_frame_for_training']
SRC = np.load(args.reports / 'v3n8_clip_002_preparation.npz')['source_frame_for_training']
SRC_ALL0 = float(SRC_V3N[0])                       # 92.0 = the 1.84 s clip2 trim
V3N_OFFSET = int(np.searchsorted(SRC_V3N, SRC[0] - 1e-9))
assert np.array_equal(SRC_V3N[V3N_OFFSET:], SRC), 'v3n8 preparation is not a suffix of v3n'
PROFILE = load_profile()
PROFILE_BY = {j['training_joint']: j for j in PROFILE['joints']}


# --------------------------------------------------------------------------------------------- helpers
def canon(q):
  """Quaternion (w, x, y, z) on the w >= 0 hemisphere (q and -q are the same rotation)."""
  q = np.asarray(q, dtype=np.float64)
  return np.where(q[..., :1] < 0, -q, q)


def shaft(q):
  """Unit pen shaft direction (+X of the pen body, toward A_top) for quaternion(s) q (w, x, y, z)."""
  return quat_apply(torch.as_tensor(q, dtype=torch.float64), torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
                    .expand(*np.shape(q)[:-1], 3)).numpy()


def rot_angle_deg(q1, q2):
  d = np.abs(np.sum(np.asarray(q1) * np.asarray(q2), axis=-1)).clip(0.0, 1.0)
  return np.degrees(2.0 * np.arccos(d))


def np1(t):
  return t.detach().to(torch.float64).cpu().numpy()[0].copy()


class CameraProbe:
  """Wraps the policy's StereoCaptureCameraModel instance to see what it delivered at each tick.

  The observation manager calls term_cfg.func(env, **params) and term_cfg.func.reset(env_ids=...); this object
  stands in for the instance with both and records, per call: whether a new 15 Hz capture was taken, the age (in
  control ticks) of the camera frame used by that capture (= lag_ticks + dropout hold), and the palm-frame pen
  pose the capture measured (bias and jitter included). Between captures the previous result is held."""

  def __init__(self, cam, step_dt):
    self.cam, self.step_dt = cam, step_dt
    self.new_capture = False
    self.capture_age = 0
    self.since_capture = 0
    self.pose = None
    self.dropout = False

  def reset(self, env_ids=None):
    return self.cam.reset(env_ids=env_ids)

  def __call__(self, env, **kwargs):
    cam = self.cam
    assert cam._reset_ids is None, 'partial resets are not expected with one env'
    due = bool((((cam.remaining - env.step_dt) <= 0) | cam.capture_reset)[0])
    out = cam(env, **kwargs)
    if due:
      self.pose = cam._history[cam._age][0].detach().to(torch.float64).cpu().numpy().copy()
      self.capture_age = int(cam._age[0])
      self.since_capture = 0
    else:
      self.since_capture += 1
    self.new_capture = due
    self.dropout = bool(cam._holding[0])
    return out


# --------------------------------------------------------------------------------------------- columns
COLUMNS: dict[str, dict] = {}


def col(key, units, frame, desc):
  COLUMNS[key] = dict(units=units, frame=frame, description=desc)


col('step', '-', '-', 'control step index k since reset; one row per policy tick (50 Hz)')
col('t_s', 's', '-', 'k * 0.02: time since reset at which observation k was computed and action k issued')
col('ref_step', 'ticks', '-', "motion command time_steps at tick k: -49..-1 during the start hold, then 0..630; "
    'reference frame = clamp(ref_step, 0, 630)')
col('ref_frame', 'frame', '-', 'index of the reference frame used at tick k in the v3n8 clip (631 frames, 50 fps); '
    'the lab deploy log calls this "frame"')
col('ref_frame_v3n', 'frame', '-', 'same frame indexed in the full v3n clip (ref_frame + 64)')
col('hold', 'bool', '-', 'ref_step < 0: the training/eval start hold of frame 0 (ticks 0..48, the lab deploy HOLD '
    'state); the tick with ref_step == 0 (tick 49) also shows frame 0 and corresponds to the first lab POLICY tick')
col('source_frame', 'frame', '-', 'frame of the source clip (Wuji official pen-spin dataset clip '
    '02_continuous_single_axis/clip_002, 50 Hz; float because the reference was retimed) that reference frame '
    'ref_frame was retargeted from (source_frame_for_training of the v3n8 preparation); not a lab recording')
col('source_s', 's', '-', 'source_frame / 50 - 1.84 = (source_frame - 92) / 50: source time after the 1.84 s clip2 '
    'trim; 0.818 s at frame 0, 11.30 s at frame 630; the "source t" printed on the eval videos')
col('source_raw_s', 's', '-', 'source_frame / 50: seconds since the first frame of the Wuji clip_002 (untrimmed)')
col('clip_time_s', 's', '-', 'ref_frame * 0.02: time along the retimed v3n8 reference (lab deploy: elapsed since '
    'POLICY start); the reference plays slower than the source (0.30-1.00 source frames per tick), see source_s')
col('obs_raw', 'mixed', 'see obs_* terms', 'full 127-D policy observation exactly as fed to the actor, BEFORE its '
    'empirical normaliser (the normaliser is inside the checkpoint / ONNX)')
col('obs_motion', 'mixed', 'joint / palm', 'obs term "motion" (73) = concatenation of obs_motion_joint_pos_ref (16), '
    'obs_motion_pen_axis_points_ref (6), obs_motion_link_pos_ref (17x3 flattened): the current reference frame')
col('obs_motion_joint_pos_ref', 'rad', 'joint', 'reference finger joint angles of ref_frame (action/joint order)')
col('obs_motion_pen_axis_points_ref', 'm (tanh-bounded)', 'palm', 'reference pen points at +0.10 m and -0.10 m along '
    'the pen +X axis, in the palm frame, each coordinate mapped by 0.15*tanh(p/0.15); order [p+x,p+y,p+z,p-x,p-y,p-z]')
col('obs_motion_link_pos_ref', 'm', 'palm', 'reference positions of 17 hand links (link_names in meta) in the palm frame')
col('obs_joint_pos', 'rad', 'joint', 'obs term "joint_pos" (16): measured joint angle minus default (default = 0), '
    'through the nominal encoder calibration; stress: + uniform noise +-0.015 rad')
col('obs_joint_vel', 'rad/s * 0.25', 'joint', 'obs term "joint_vel" (16): 0.25 * measured joint velocity '
    '(stress: 0.25 * (qvel_meas + uniform noise +-0.05 rad/s))')
col('obs_object_pose', 'm (tanh-bounded)', 'palm', 'obs term "object_pose" (6): what the camera model delivered: '
    'bounded pen axis points (same mapping as obs_motion_pen_axis_points_ref) of cam_pose_palm')
col('obs_last_action', '-', 'joint', 'obs term "last_action" (16): action_raw of the previous tick (zeros after reset)')
col('obs_true_pen_axis_points', 'm (tanh-bounded)', 'palm', 'NOT a policy input: the same 6 values computed from '
    'the true current pen pose (critic term), for comparison with obs_object_pose')
col('cam_new_capture', 'bool', '-', 'the 15 Hz camera model took a new capture at this tick (otherwise it held '
    'the previous one)')
col('cam_capture_age_ticks', 'ticks', '-', 'age of the camera frame used by the latest capture when it was taken '
    '(lag_ticks = 1, plus dropout hold ticks in stress)')
col('cam_age_ticks', 'ticks', '-', 'age of the pen pose in obs_object_pose relative to tick k = cam_capture_age_ticks '
    '+ ticks since that capture (x 0.02 s); compare the lab log "pen_age" (a LOWER bound of the true age: '
    'penspin_deploy timestamps a frame after cv2.read() returns)')
col('cam_pose_palm', 'm, quat wxyz', 'palm', 'palm-frame pen pose [x,y,z,qw,qx,qy,qz] that the camera model '
    'measured for the frame on hand (stress: includes per-episode bias and per-capture jitter); compare the lab '
    'log "pen_obs" / the observer\'s "pose"')
col('cam_dropout', 'bool', '-', 'stress: the camera model is in a dropout burst (frame held and aging)')
col('cam_meas_err_pos_m', 'm', 'palm', 'cam_pose_palm position minus the true palm-frame pen position at the tick '
    'the frame was taken (k - cam_age_ticks): camera bias + jitter only (no latency)')
col('cam_meas_err_rot_deg', 'deg', '-', 'rotation angle between cam_pose_palm and the true pen orientation at '
    'tick k - cam_age_ticks')
col('cam_total_err_pos_m', 'm', 'palm', 'cam_pose_palm position minus the true current pen position: bias + '
    'jitter + latency + 15 Hz hold')
col('obs_noise_joint_pos', 'rad', 'joint', 'noise added to obs_joint_pos = obs_joint_pos - clean measured value '
    '(zero in nominal)')
col('obs_noise_joint_vel', 'rad/s', 'joint', 'noise added to the joint velocity before the 0.25 scale = '
    'obs_joint_vel/0.25 - clean measured value (zero in nominal)')
col('qpos', 'rad', 'joint', 'true MuJoCo joint angle (physical finger)')
col('qpos_meas', 'rad', 'joint', 'joint angle as the encoders report it through the nominal tick->rad mapping: '
    'anchor + (qpos - anchor - cal_offset)/cal_scale; equals qpos in nominal (no calibration error)')
col('qpos_meas_ticks', 'servo ticks (float)', 'joint', '(qpos_meas - offset_rad)/rad_per_tick with the lab profile '
    'mapping (profile.json / joint_mapping.csv): the raw servo position reading this corresponds to')
col('qvel', 'rad/s', 'joint', 'true MuJoCo joint velocity')
col('qvel_meas', 'rad/s', 'joint', 'qvel / cal_scale (what the policy sees before noise and the 0.25 scale)')
col('palm_pos_w', 'm', 'world', 'right_palm_link position in the world (fixed mocap mount)')
col('palm_quat_w', 'quat wxyz', 'world', 'right_palm_link orientation, world_from_palm, stored with w >= 0 '
    '(sign not canonical across files: compare rotations, not components)')
col('pen_pos_w', 'm', 'world', 'pen body ("cube") origin = shaft midpoint, world frame')
col('pen_quat_w', 'quat wxyz', 'world', 'pen orientation world_from_pen, stored with w >= 0; pen +X = shaft toward '
    'A_top')
col('pen_pos_palm', 'm', 'palm', 'pen origin in the right_palm_link frame (what the camera model measures)')
col('pen_quat_palm', 'quat wxyz', 'palm', 'pen orientation palm_from_pen, stored with w >= 0')
col('pen_axis_palm', 'unit', 'palm', 'pen shaft direction (+X, toward A_top) in the palm frame')
col('ref_pen_pos_palm', 'm', 'palm', 'reference pen position of ref_frame, palm frame')
col('ref_pen_quat_palm', 'quat wxyz', 'palm', 'reference pen orientation of ref_frame, palm_from_pen, stored with '
    'w >= 0 here (the demonstration/docs files keep the raw sign: 97 of 631 frames have w < 0 there)')
col('ref_pen_axis_palm', 'unit', 'palm', 'reference shaft direction, palm frame')
col('ref_pen_pos_w', 'm', 'world', 'reference pen position mapped to the world through the fixed palm mount')
col('ref_pen_quat_w', 'quat wxyz', 'world', 'reference pen orientation in the world, stored with w >= 0')
col('ref_joint_pos', 'rad', 'joint', 'reference joint angles of ref_frame (= obs_motion_joint_pos_ref); the residual '
    'is added to this')
col('pos_err_cm', 'cm', 'palm', 'norm(pen_pos_palm - ref_pen_pos_palm) at tick k (same definition as the lab deploy '
    'score(): true pen vs frame k)')
col('axis_err_deg', 'deg', 'palm', 'angle between pen_axis_palm and ref_pen_axis_palm at tick k (roll about the '
    'shaft ignored)')
col('rot_err_deg', 'deg', 'palm', 'full rotation angle between pen_quat_palm and ref_pen_quat_palm (includes the '
    'uncontrolled roll about the shaft; informational)')
col('eval_pos_err_cm', 'cm', 'palm', 'eval_ckpts3.py metric: position error after the 20 ms of physics of tick k, '
    'against the same reference frame ref_frame (kinematics one 5 ms substep stale, as in training)')
col('eval_axis_err_deg', 'deg', 'palm', 'eval_ckpts3.py shaft-axis error at the same moment')
col('eval_fail', 'bool', '-', 'eval_pos_err_cm > 5 or eval_axis_err_deg >= 60 (the training failure terminations)')
col('action_raw', '-', 'joint', 'policy output (deterministic mean), unscaled; lab deploy "raw"')
col('residual', 'rad', 'joint', 'processed residual = EMA_0.5(clip(0.5 * action_raw, -0.6, 0.6)) (EMA state reset '
    'to 0 at reset)')
col('joint_target', 'rad', 'joint', 'position target sent to the servos at tick k = ref_joint_pos + residual, '
    'clamped to the profile command_range_rad (masked joints frozen in stress); lab deploy "target"')
col('joint_target_ticks', 'servo ticks (int)', 'joint', 'joint_target quantised exactly as the simulated servo '
    'does: round((joint_target - offset_rad)/rad_per_tick)')
col('action_mask', 'bool', 'joint', 'stress: joint frozen at its previous target by the action-mask disturbance')
col('servo_ctrl', 'rad', 'joint', 'simulated servo output (MuJoCo position-actuator ctrl) at the end of the 20 ms '
    'step: the quantised target after the pure delay, trapezoid speed/accel limits, deadband and backlash, '
    'through the per-episode calibration (physical angle)')
col('pen_push_force_w', 'N', 'world', 'external force on the pen during the physics of tick k (stress disturbance; '
    'applied at the pen body)')
col('pen_push_torque_w', 'N m', 'world', 'external torque on the pen during the physics of tick k')
col('pen_push_active', 'bool', '-', 'pen_push_force_w or torque non-zero')
col('tip_push_force_w', 'N', 'world', 'external force on each distal link (distal_links in meta) during tick k')
col('tip_push_active', 'bool', '-', 'per distal link: fingertip push active during tick k')
col('tip_push_count', 'count', '-', 'number of fingertips pushed during tick k')


# --------------------------------------------------------------------------------------------- one run
def run(mode: str, seed: int):
  name = f'{mode}_seed{seed}'
  t0 = time.time()
  train_cfg, agent_cfg = prepare_task_cfgs(TASK, [], play=False)
  fail_params = {k: train_cfg.terminations[k].params for k in ('object_position_error', 'object_orientation_error')}
  pos_th = float(fail_params['object_position_error']['threshold'])
  ang_th = float(fail_params['object_orientation_error']['threshold_deg'])
  if mode == 'nominal':
    env_cfg, _ = prepare_task_cfgs(TASK, [], play=True)
    env_cfg.commands['motion'].debug_vis = False
  else:
    env_cfg = train_cfg
    env_cfg.curriculum['disturbance_success_rate'].params.update(total_env_steps=0, warmup_env_steps=-1)
    m = env_cfg.commands['motion']
    m.trajectory_sampling_mode = 'uniform'
    m.first_frame_hold_prob = 1.0
    m.first_frame_hold_s = (1.0, 1.0)
    m.debug_vis = False
  for k in ('object_position_error', 'object_orientation_error'):
    env_cfg.terminations.pop(k, None)
  env_cfg.scene.num_envs = 1
  env_cfg.seed = seed

  env = ManagerBasedRlEnv(cfg=env_cfg, device='cpu')
  venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(venv, asdict(agent_cfg), device='cpu')
  runner.load(str(args.ckpt), load_cfg={'actor': True}, strict=True, map_location='cpu')
  policy = runner.get_inference_policy(device='cpu')
  ckpt_iter = int(torch.load(str(args.ckpt), map_location='cpu', weights_only=False)['iter'])

  motion = env.command_manager.get_term('motion')
  act = env.action_manager.get_term('joint_pos')
  servo = act.servo
  tm = env.termination_manager
  om = env.observation_manager
  robot, pen_ent = env.scene['robot'], env.scene['object']
  L = int(motion.trajectory_lengths[0])
  assert L == len(SRC), (L, len(SRC))
  assert abs(env.step_dt - 0.02) < 1e-9 and abs(env.physics_dt - 0.005) < 1e-9

  joint_names = list(motion.joint_names)
  assert list(act._target_names) == joint_names == list(servo.target_names)
  names = om._group_obs_term_names['policy']
  cfgs = om._group_obs_term_cfgs['policy']
  dims = [int(np.prod(d)) for d in om.group_obs_term_dim['policy']]
  layout, start = [], 0
  for n, d in zip(names, dims):
    layout.append((n, start, start + d))
    start += d
  obs_dim = start
  sl = {n: slice(a, b) for n, a, b in layout}
  critic_names = om._group_obs_term_names['critic']
  critic_dims = [int(np.prod(d)) for d in om.group_obs_term_dim['critic']]
  c0 = sum(critic_dims[:critic_names.index('object_pose')])
  critic_obj = slice(c0, c0 + 6)
  jcfg = cfgs[names.index('joint_pos')].params['asset_cfg']
  assert list(np.array(robot.joint_names)[jcfg.joint_ids]) == joint_names
  vel_scale = float(cfgs[names.index('joint_vel')].scale)
  cam_cfg = cfgs[names.index('object_pose')]
  cam = cam_cfg.func
  assert type(cam).__name__ == 'StereoCaptureCameraModel', type(cam)
  probe = CameraProbe(cam, env.step_dt)
  cam_cfg.func = probe
  palm = SceneEntityCfg('robot', body_names=('right_palm_link',))
  palm.resolve(env.scene)
  pen = SceneEntityCfg('object')
  pen.resolve(env.scene)
  assert cam.robot_cfg.body_names in (('right_palm_link',), ['right_palm_link'])
  palm_id = list(robot.body_names).index('right_palm_link')
  distal_ids = [list(robot.body_names).index(b) for b in ORCAHAND_V1_DISTAL_LINKS]
  assert torch.all(robot.data.encoder_bias == 0), 'encoder_bias is expected to be removed in the lab config'
  assert torch.all(robot.data.default_joint_pos == 0)
  slope = np1(servo.slope)
  intercept = np1(servo.intercept)
  if mode == 'stress':
    pen_push = env.event_manager.get_term_cfg('object_disturbance').func
    tip_push = env.event_manager.get_term_cfg('fingertip_random_force').func

  # As eval_20261203/eval_ckpts3.py (internal, not shipped; provenance only) does: errors and failures exactly when
  # the termination manager runs (post physics, reference frame not advanced). Everything else that belongs to
  # "the 20 ms after tick k" is read here too, before any reset.
  REC: dict = {}
  tm_compute = tm.compute

  def compute_and_record():
    out = tm_compute()
    REC['ts'] = int(motion.time_steps[0])
    REC['pos'] = float(torch.linalg.norm(object_position_error(env, palm, pen), dim=-1)[0]) * 100
    REC['ang'] = float(torch.rad2deg(object_shaft_direction_error(env, palm, pen).reshape(-1)[0]))
    REC['fail'] = bool((object_position_error_exceeded(env, palm, pen, threshold=pos_th)
                        | object_shaft_direction_error_exceeded(env, palm, pen, threshold_deg=ang_th))[0])
    REC['raw'] = np1(act.raw_action)
    REC['residual'] = np1(act._processed_actions)
    REC['target'] = np1(act._targets)
    REC['mask'] = np1((act._mask_active.unsqueeze(-1) & act._mask_dofs).float()).astype(bool)
    REC['servo_ctrl'] = np1(servo.output)
    wrench_pen = np1(pen_ent.data.body_external_wrench[:, 0])
    REC['pen_f'], REC['pen_tau'] = wrench_pen[:3], wrench_pen[3:]
    REC['tip_f'] = np1(robot.data.body_external_wrench[:, distal_ids, :3])
    return out

  tm.compute = compute_and_record

  env.reset(seed=seed)
  if mode == 'stress':
    state = env.curriculum_manager._curriculum_state['disturbance_success_rate']
    assert abs(float(state['value']) - 1.0) < 1e-6, state
  obs = venv.get_observations()
  ts0 = int(motion.time_steps[0])

  rows: dict[str, list] = {k: [] for k in COLUMNS}
  R_next_flags: list = []
  fail_step = None
  tail = int(round(args.tail_s / env.step_dt))
  result = None
  env_terminations: list[str] = []
  prev_raw = np.zeros(16)
  for k in range(L + 300):
    # ---- tick k: state at the instant observation k was computed
    ts = int(motion.time_steps[0])
    frame = min(max(ts, 0), L - 1)
    o = np1(obs['policy'])
    oc = np1(obs['critic'])
    assert o.shape == (obs_dim,) == (127,)
    q = np1(robot.data.joint_pos[:, jcfg.joint_ids])
    qd = np1(robot.data.joint_vel[:, jcfg.joint_ids])
    q_meas = np1(servo.nominal_position(robot.data.joint_pos[:, jcfg.joint_ids]))
    qd_meas = np1(robot.data.joint_vel[:, jcfg.joint_ids] / servo.calibration_scale)
    clean_q = np1(measured_joint_pos(env, jcfg))
    clean_qd = np1(measured_joint_vel(env, jcfg))
    palm_pos, palm_quat = np1(robot.data.body_link_pos_w[:, palm_id]), np1(robot.data.body_link_quat_w[:, palm_id])
    pen_pos, pen_quat = np1(pen_ent.data.root_link_pos_w), np1(pen_ent.data.root_link_quat_w)
    pen_local = np1(object_pose_wrist_local(env, palm, pen))
    ref_local = np1(motion.object_pose)
    wrist = motion.wrist_pose_w
    rp, rq = combine_frame_transforms(wrist[:, :3], wrist[:, 3:], motion.object_pose[:, :3], motion.object_pose[:, 3:])
    ref_joint = np1(motion.joint_pos)
    pos_err = float(torch.linalg.norm(object_position_error(env, palm, pen), dim=-1)[0]) * 100
    axis_err = float(torch.rad2deg(object_shaft_direction_error(env, palm, pen).reshape(-1)[0]))
    # Consistency checks of the slicing against the command and the camera probe.
    assert np.allclose(o[sl['motion']][:16], ref_joint, atol=1e-6)
    assert np.allclose(o[sl['motion']][16:22], np1(motion.bounded_object_axis_points), atol=1e-6)
    assert np.allclose(o[sl['motion']][22:], np1(motion.link_pos.flatten(1)), atol=1e-6)
    assert np.allclose(o[sl['last_action']], prev_raw, atol=1e-6)
    cam_points = bounded_object_pose_to_points_wrist_local(
      torch.as_tensor(probe.pose, dtype=torch.float32)[None], motion.axis_points,
      position_tanh_scale_m=motion.cfg.object_position_tanh_scale_m).reshape(-1).numpy()
    assert np.allclose(o[sl['object_pose']], cam_points, atol=1e-5), (o[sl['object_pose']], cam_points)
    assert np.allclose(palm_pos, ORCAHAND_V1_FIXED_WRIST_POSE_W[:3], atol=1e-5)

    R = rows
    R['step'].append(k)
    R['t_s'].append(k * env.step_dt)
    R['ref_step'].append(ts)
    R['ref_frame'].append(frame)
    R['ref_frame_v3n'].append(frame + V3N_OFFSET)
    R['hold'].append(ts < 0)
    R['source_frame'].append(SRC[frame])
    R['source_s'].append((SRC[frame] - SRC_ALL0) / 50.0)
    R['source_raw_s'].append(SRC[frame] / 50.0)
    R['clip_time_s'].append(frame * env.step_dt)
    R['obs_raw'].append(o)
    R['obs_motion'].append(o[sl['motion']])
    R['obs_motion_joint_pos_ref'].append(o[sl['motion']][:16])
    R['obs_motion_pen_axis_points_ref'].append(o[sl['motion']][16:22])
    R['obs_motion_link_pos_ref'].append(o[sl['motion']][22:].reshape(17, 3))
    R['obs_joint_pos'].append(o[sl['joint_pos']])
    R['obs_joint_vel'].append(o[sl['joint_vel']])
    R['obs_object_pose'].append(o[sl['object_pose']])
    R['obs_last_action'].append(o[sl['last_action']])
    R['obs_true_pen_axis_points'].append(oc[critic_obj])
    R['cam_new_capture'].append(probe.new_capture)
    R['cam_capture_age_ticks'].append(probe.capture_age)
    R['cam_age_ticks'].append(probe.capture_age + probe.since_capture)
    R['cam_pose_palm'].append(np.concatenate((probe.pose[:3], canon(probe.pose[3:]))))
    R['cam_dropout'].append(probe.dropout)
    R['cam_meas_err_pos_m'].append(np.full(3, np.nan))   # filled after the run
    R['cam_meas_err_rot_deg'].append(np.nan)
    R['cam_total_err_pos_m'].append(probe.pose[:3] - pen_local[:3])
    R['obs_noise_joint_pos'].append(o[sl['joint_pos']] - clean_q)
    R['obs_noise_joint_vel'].append(o[sl['joint_vel']] / vel_scale - clean_qd)
    R['qpos'].append(q)
    R['qpos_meas'].append(q_meas)
    R['qpos_meas_ticks'].append((q_meas - intercept) / slope)
    R['qvel'].append(qd)
    R['qvel_meas'].append(qd_meas)
    R['palm_pos_w'].append(palm_pos)
    R['palm_quat_w'].append(canon(palm_quat))
    R['pen_pos_w'].append(pen_pos)
    R['pen_quat_w'].append(canon(pen_quat))
    R['pen_pos_palm'].append(pen_local[:3])
    R['pen_quat_palm'].append(canon(pen_local[3:]))
    R['pen_axis_palm'].append(shaft(pen_local[3:]))
    R['ref_pen_pos_palm'].append(ref_local[:3])
    R['ref_pen_quat_palm'].append(canon(ref_local[3:]))
    R['ref_pen_axis_palm'].append(shaft(ref_local[3:]))
    R['ref_pen_pos_w'].append(np1(rp))
    R['ref_pen_quat_w'].append(canon(np1(rq)))
    R['ref_joint_pos'].append(ref_joint)
    R['pos_err_cm'].append(pos_err)
    R['axis_err_deg'].append(axis_err)
    R['rot_err_deg'].append(float(rot_angle_deg(canon(pen_local[3:]), canon(ref_local[3:]))))

    # ---- action k and the 20 ms of physics after it
    with torch.no_grad():
      a = policy(obs)
    obs, _, dones, _ = venv.step(a)
    assert REC['ts'] == ts, (REC['ts'], ts)
    assert np.allclose(REC['raw'], np1(a), atol=1e-6)
    prev_raw = REC['raw']
    R['eval_pos_err_cm'].append(REC['pos'])
    R['eval_axis_err_deg'].append(REC['ang'])
    R['eval_fail'].append(REC['fail'])
    R['action_raw'].append(REC['raw'])
    R['residual'].append(REC['residual'])
    R['joint_target'].append(REC['target'])
    goal = np.clip(REC['target'], np1(servo.lo), np1(servo.hi))
    R['joint_target_ticks'].append(np.round((goal - intercept) / slope).astype(np.int64))
    R['action_mask'].append(REC['mask'])
    R['servo_ctrl'].append(REC['servo_ctrl'])
    R['pen_push_force_w'].append(REC['pen_f'])
    R['pen_push_torque_w'].append(REC['pen_tau'])
    R['pen_push_active'].append(bool(np.any(REC['pen_f'] != 0) or np.any(REC['pen_tau'] != 0)))
    R['tip_push_force_w'].append(REC['tip_f'])
    tip_active = np.any(REC['tip_f'] != 0, axis=-1)
    R['tip_push_active'].append(tip_active)
    R['tip_push_count'].append(int(tip_active.sum()))
    if mode == 'stress':
      # The flags eval_20261203/record_stress.py (internal, not shipped; provenance only) reads, read after the
      # step's events: they set the wrench of the NEXT tick.
      R_next_flags.append((bool(pen_push._phase_active[0]), int(tip_push._active[0].sum())))

    if fail_step is None and REC['fail']:
      fail_step = k
    if fail_step is not None and mode == 'stress':
      tail -= 1
      if tail <= 0:
        result = 'failed'
        break
    if bool(dones[0]):
      # A failure judged this step wins over an env-side end (as in the internal eval_20261203/eval_ckpts3.py and
      # record_stress.py; internal, not shipped; provenance only): the physics often trips "unstable" in the same
      # step the pen is lost, which ends the env (and this trace) immediately.
      env_terminations = [t for t in tm.active_terms if bool(tm.get_term(t)[0])]
      result = ('success' if 'reference_end' in env_terminations and ts >= L - 1 and fail_step is None
                else ('failed' if fail_step is not None else '+'.join(env_terminations)))
      break
  if result is None:
    result = 'failed' if fail_step is not None else 'not_finished'

  arrays = {}
  for key, values in rows.items():
    arr = np.asarray(values)
    if arr.dtype == np.float64 and key not in ('t_s', 'source_s', 'source_raw_s', 'clip_time_s', 'source_frame'):
      arr = arr.astype(np.float32) if key in ('obs_raw', 'obs_motion', 'obs_motion_joint_pos_ref',
                                              'obs_motion_pen_axis_points_ref', 'obs_motion_link_pos_ref',
                                              'obs_joint_pos', 'obs_joint_vel', 'obs_object_pose',
                                              'obs_last_action', 'obs_true_pen_axis_points', 'action_raw') else arr
    arrays[key] = arr
  T = len(arrays['step'])
  # Camera measurement error against the true pose at the tick the frame was taken.
  src_tick = arrays['step'] - arrays['cam_age_ticks']
  ok = src_tick >= 0
  meas_err = np.full((T, 3), np.nan)
  meas_rot = np.full(T, np.nan)
  meas_err[ok] = arrays['cam_pose_palm'][ok, :3] - arrays['pen_pos_palm'][src_tick[ok]]
  meas_rot[ok] = rot_angle_deg(arrays['cam_pose_palm'][ok, 3:], arrays['pen_quat_palm'][src_tick[ok]])
  arrays['cam_meas_err_pos_m'], arrays['cam_meas_err_rot_deg'] = meas_err, meas_rot
  if R_next_flags:  # the applied wrench of tick k+1 is what the event flags said after tick k
    nf = np.array(R_next_flags)
    assert np.array_equal(nf[:-1, 0].astype(bool) & (arrays['t_s'][1:] >= 1.0), arrays['pen_push_active'][1:]), 'pen push'
    assert np.array_equal(nf[:-1, 1], arrays['tip_push_count'][1:]), 'tip push'

  # Per-episode constants.
  model = env.sim.model

  def field(arr, idx, per_item_ndim):
    t = arr[0] if arr.ndim > per_item_ndim + 1 else arr   # batched (nworld, n, ...) or shared (n, ...)
    v = t[idx]
    return v.detach().cpu().numpy().tolist() if hasattr(v, 'detach') else np.asarray(v).tolist()

  pen_body = int(pen_ent.indexing.body_ids[0])
  geoms_cfg = SceneEntityCfg('object', geom_names=('cube', 'A_bottom', 'A_top'), preserve_order=True)
  geoms_cfg.resolve(env.scene)
  gid = [int(g) for g in pen_ent.indexing.geom_ids[geoms_cfg.geom_ids]]
  shaft_size = field(model.geom_size, gid[0], 1)
  top_pos = field(model.geom_pos, gid[2], 1)
  gravity_palm = quat_apply(quat_inv(torch.as_tensor(palm_quat, dtype=torch.float64)),
                            torch.tensor([0.0, 0.0, -1.0], dtype=torch.float64)).numpy()
  episode = dict(
    pen_shaft_radius_m=shaft_size[0], pen_shaft_half_length_m=shaft_size[1],
    pen_total_length_m=2 * (top_pos[0] + 0.018), pen_A_top_box_center_x_m=top_pos[0],
    pen_mass_kg=field(model.body_mass, pen_body, 0), pen_com_in_body_m=field(model.body_ipos, pen_body, 1),
    servo_pure_delay_physics_steps=int(servo.lag[0]), servo_pure_delay_s=int(servo.lag[0]) * env.physics_dt,
    servo_calibration_scale=np1(servo.calibration_scale).tolist(),
    servo_calibration_offset_rad=np1(servo.calibration_offset).tolist(),
    servo_vmax_rad_s=np1(servo.vmax).tolist(), servo_amax_rad_s2=np1(servo.amax).tolist(),
    servo_backlash_rad=np1(servo.backlash).tolist(), servo_deadband_rad=np1(servo.deadband).tolist(),
    camera_bias_pos_m=np1(cam._bias_pos).tolist(), camera_bias_quat_wxyz=np1(cam._bias_quat).tolist(),
    camera_bias_angle_deg=float(rot_angle_deg(np1(cam._bias_quat), np.array([1.0, 0, 0, 0]))),
    camera_first_capture_phase_s=None,
  )
  cam_params = {k: v for k, v in cam_cfg.params.items() if not k.endswith('_cfg') and k != 'command_name'}
  joints = []
  for i, jn in enumerate(joint_names):
    p = PROFILE_BY[jn]
    joints.append(dict(index=i, training_joint=jn, lab_joint=p['joint'].removeprefix('right_'), servo_id=p['servo_id'],
                       rad_per_tick=p['rad_per_tick'], offset_rad=p['offset_rad'],
                       command_range_rad=p['command_range_rad'], hard_range_rad=p['hard_range_rad'],
                       anchor_rad=p['anchor_rad'], default_joint_pos_rad=0.0))
  fails = np.nonzero(arrays['eval_fail'])[0]
  lo, hi = np1(servo.lo), np1(servo.hi)
  target_at_limit = (arrays['joint_target'] <= lo + 1e-5) | (arrays['joint_target'] >= hi - 1e-5)
  first_fail = int(fails[0]) if len(fails) else None
  if result == 'success':
    outcome = 'success'
  elif first_fail is not None:
    outcome = 'failed_in_hold' if bool(arrays['hold'][first_fail]) else 'failed_tracking'
  else:
    outcome = f'ended:{result}'
  if first_fail is None:
    reason = None
  else:
    pos_bad = arrays['eval_pos_err_cm'][first_fail] > pos_th * 100
    ang_bad = arrays['eval_axis_err_deg'][first_fail] >= ang_th
    reason = '+'.join(n for n, b in (('position', pos_bad), ('axis', ang_bad)) if b) or 'unknown'
  summary = dict(
    run=name, mode=mode, seed=seed, result=result, outcome=outcome, steps=T,
    first_fail_step=first_fail,
    first_fail_t_s=None if first_fail is None else round(first_fail * env.step_dt, 3),
    first_fail_in_hold=None if first_fail is None else bool(arrays['hold'][first_fail]),
    first_fail_ref_frame=None if first_fail is None else int(arrays['ref_frame'][first_fail]),
    first_fail_source_s=None if first_fail is None else round(float(arrays['source_s'][first_fail]), 3),
    first_fail_reason=reason,
    env_terminations=env_terminations,
    last_ref_frame=int(arrays['ref_frame'][-1]), last_source_s=round(float(arrays['source_s'][-1]), 3),
    median_eval_pos_err_cm_tracked=None, median_eval_axis_err_deg_tracked=None,
    pen_push_steps=int(arrays['pen_push_active'].sum()), tip_push_steps=int((arrays['tip_push_count'] > 0).sum()),
    action_mask_steps=int(arrays['action_mask'].any(-1).sum()),
    servo_pure_delay_s=round(episode['servo_pure_delay_s'], 4),
    target_at_command_limit_share=round(float(target_at_limit.mean()), 4),
    target_at_command_limit_share_per_joint=dict(zip(joint_names, target_at_limit.mean(0).round(3).tolist())),
    cam_age_ticks_histogram=np.bincount(arrays['cam_age_ticks']).tolist(),
    cam_new_captures=int(arrays['cam_new_capture'].sum()),
    seconds=round(time.time() - t0, 1),
  )
  # Tracking median: POLICY ticks (ref_step >= 0) before the first 5 cm / 60 deg failure, eval_* metrics.
  tracked = (~arrays['hold']) & (np.arange(T) < (first_fail if first_fail is not None else T))
  if tracked.any():
    summary['median_eval_pos_err_cm_tracked'] = round(float(np.median(arrays['eval_pos_err_cm'][tracked])), 3)
    summary['median_eval_axis_err_deg_tracked'] = round(float(np.median(arrays['eval_axis_err_deg'][tracked])), 3)
  first_cap = np.nonzero(arrays['cam_new_capture'][1:])[0]
  episode['camera_first_capture_phase_s'] = None if not len(first_cap) else round(float((first_cap[0] + 1) * env.step_dt), 3)

  meta = dict(
    run=name, mode=mode, seed=seed, task=TASK, reference=REFERENCE_NAME,
    reference_description=('Wuji official pen-spin dataset clip 02_continuous_single_axis/clip_002 (MediaPipe hand '
                           'landmarks + pen pose, 658 frames at 50 Hz) retargeted to OrcaHand v1, refitted to the '
                           'joint ranges measured on the lab hand on 2026-11-30, V3 "v3n" variant (trimmed at '
                           'source frame 92 = 1.84 s, retimed x1.228, 695 frames), sliced at v3n frame 64 (source '
                           '0.818 s after the trim) = v3n8, 631 frames at 50 fps. Not a lab recording; "20261130" '
                           'in the task name is the date of the lab hardware measurements.'),
    checkpoint=str(args.ckpt.name), checkpoint_iteration=ckpt_iter, checkpoint_sha256=CKPT_SHA256,
    checkpoint_run=RELEASED_RUN, policy_label=POLICY_LABEL,
    generated_by='rollouts/tools/make_traces.py', generated_on=time.strftime('%Y-%m-%d %H:%M:%S'),
    config=('play config (nominal servo, no DR, noiseless 15 Hz camera model with lag_ticks=1, no disturbances)'
            if mode == 'nominal' else
            'training config, full DR + observation noise + disturbances at full curriculum strength '
            '(total_env_steps=0, warmup_env_steps=-1), uniform sampling, first_frame_hold_prob=1.0, '
            'first_frame_hold_s=(1.0,1.0), failure terminations removed'),
    summary=summary,
    timing=dict(control_dt_s=env.step_dt, physics_dt_s=env.physics_dt, decimation=int(env.cfg.decimation),
                ref_step_after_reset=ts0, hold_ticks=-ts0, frame0_ticks=-ts0 + 1,
                reference_frames=L, reference_fps=50.0, v3n_frame_offset=V3N_OFFSET,
                source_frame_trim=SRC_ALL0, source_fps=50.0, trim_start_s=SRC_ALL0 / 50.0,
                source_s_first_frame=float((SRC[0] - SRC_ALL0) / 50.0),
                source_s_last_frame=float((SRC[-1] - SRC_ALL0) / 50.0),
                source_frames_per_tick_min_max=[float(np.diff(SRC).min()), float(np.diff(SRC).max())],
                reference_duration_s=dict(frames_times_dt=L * env.step_dt, first_to_last=(L - 1) * env.step_dt),
                note=('row k: observation computed at t_s = 0.02 k, action issued at t_s, physics runs to 0.02 (k+1); '
                      'ref_step = -49 at the reset observation, +1 per tick; frame 0 is observed on ticks 0..49 '
                      '(ticks 0..48 = HOLD with ref_step < 0, tick 49 = frame 0 with ref_step 0 = the deploy\'s first '
                      'POLICY tick); frame k at tick 49 + k (t_s = 0.98 + 0.02 k)')),
    conventions=dict(
      quaternion='(w, x, y, z), scalar first, Hamilton, as MuJoCo/mjlab; q_A_B maps B-frame vectors into frame A '
                 '(pen_quat_palm = palm_from_pen); stored here on the w >= 0 hemisphere, but the sign is NOT '
                 'canonical across files (the demonstration/docs keep the raw sign; 97 of 631 reference frames have '
                 'w < 0 there): compare rotations or shaft axes, never quaternion components',
      world_frame='MuJoCo world, z up, gravity (0, 0, -9.81) m/s^2, env origin at 0',
      palm_frame='body right_palm_link of the OrcaHand v1 MJCF (the robot mocap root, fixed); the lab perception '
                 'palm frame (perception/pen_perception/palm.py) is defined as this same body',
      pen_frame='body "cube" of the aruco_pen250 asset: origin at the shaft midpoint, +X along the shaft toward '
                'A_top (the lab perception "policy frame", +X toward A_top)',
      axis_points='policy pen observation: points p+ = pos + R(+0.10,0,0), p- = pos + R(-0.10,0,0) in the palm frame, '
                  'each coordinate c -> 0.15*tanh(c/0.15); order [p+ xyz, p- xyz]',
      joint_order=joint_names, units='SI: m, rad, rad/s, s, N, N m; *_cm / *_deg columns as named',
      lab_joint_names='joints[].lab_joint drops the "right_" prefix of joint_mapping.json / profile.json '
                      '(thumb_mcp = right_thumb_mcp)',
      gravity_in_palm_frame=gravity_palm.tolist(),
      gravity_note=('unit gravity direction in right_palm_link: palm +Y is '
                    f'{np.degrees(np.arccos(-gravity_palm[1])):.1f} deg from vertical-up and the fingers (palm +Z) '
                    f'point {np.degrees(np.arcsin(gravity_palm[2])):.1f} deg below horizontal')),
    observation_layout=[dict(term=n, start=a, stop=b) for n, a, b in layout],
    motion_layout=[dict(part='joint_pos_ref', start=0, stop=16), dict(part='pen_axis_points_ref', start=16, stop=22),
                   dict(part='link_pos_ref', start=22, stop=73)],
    link_names=list(motion.cfg.link_names), distal_links=list(ORCAHAND_V1_DISTAL_LINKS),
    action=dict(scale=float(act.cfg.scale), residual_clip=list(act.cfg.residual_clip), ema_alpha=float(act.cfg.alpha),
                mask_prob=float(act.cfg.mask_prob), mask_duration_max=int(act.cfg.mask_duration_max),
                target_clamp='profile command_range_rad (hard range shrunk by 1 deg)'),
    camera_model=dict(type='StereoCaptureCameraModel', capture_hz=float(cam_cfg.params['capture_hz']),
                      params={k: (list(v) if isinstance(v, tuple) else v) for k, v in cam_params.items()}),
    observation_noise=dict(joint_pos_uniform_rad=None if mode == 'nominal' else [-0.015, 0.015],
                           joint_vel_uniform_rad_s=None if mode == 'nominal' else [-0.05, 0.05]),
    failure_thresholds=dict(position_m=pos_th, axis_deg=ang_th),
    episode_constants=episode, joints=joints,
  )
  return name, arrays, meta


# --------------------------------------------------------------------------------------------- outputs
def column_doc(arrays):
  out = {}
  for key, arr in arrays.items():
    d = dict(COLUMNS[key])
    d.update(shape=list(arr.shape), dtype=str(arr.dtype))
    out[key] = d
  return out


def save_csv(path, arrays, meta):
  jn = [f"{j['training_joint']}.{j['lab_joint']}" for j in meta['joints']]
  cols, data = [], []

  def add(name, values):
    cols.append(name)
    data.append(np.asarray(values, dtype=np.float64))

  for k in ('step', 't_s', 'ref_step', 'ref_frame', 'hold', 'source_s', 'clip_time_s'):
    add(k, arrays[k])
  for key in ('pen_pos_w', 'pen_quat_w', 'pen_pos_palm', 'pen_quat_palm', 'pen_axis_palm', 'ref_pen_pos_palm',
              'ref_pen_quat_palm', 'ref_pen_axis_palm', 'ref_pen_pos_w', 'ref_pen_quat_w'):
    comps = 'wxyz' if 'quat' in key else 'xyz'
    for i, c in enumerate(comps):
      add(f'{key}_{c}', arrays[key][:, i])
  for i, c in enumerate(['x', 'y', 'z', 'qw', 'qx', 'qy', 'qz']):
    add(f'cam_pose_palm_{c}', arrays['cam_pose_palm'][:, i])
  for k in ('cam_new_capture', 'cam_age_ticks', 'pos_err_cm', 'axis_err_deg', 'rot_err_deg', 'eval_pos_err_cm',
            'eval_axis_err_deg', 'eval_fail', 'pen_push_active', 'tip_push_count'):
    add(k, arrays[k])
  for key in ('qpos_meas', 'qvel_meas', 'ref_joint_pos', 'joint_target', 'action_raw'):
    unit = {'qpos_meas': 'rad', 'qvel_meas': 'rad_s', 'ref_joint_pos': 'rad', 'joint_target': 'rad',
            'action_raw': '1'}[key]
    for i, n in enumerate(jn):
      add(f'{key}_{unit}.{n}', arrays[key][:, i])
  table = np.stack(data, axis=1)
  ints = {i for i, c in enumerate(cols) if c in ('step', 'ref_step', 'ref_frame', 'hold', 'cam_new_capture',
                                                  'cam_age_ticks', 'eval_fail', 'pen_push_active', 'tip_push_count')}
  with open(path, 'w') as f:
    f.write(','.join(cols) + '\n')
    for row in table:
      f.write(','.join(str(int(v)) if i in ints else f'{v:.7g}' for i, v in enumerate(row)) + '\n')
  return cols


def plot(name, arrays, meta):
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt

  ink, muted, grid = '#0b0b0b', '#52514e', '#e4e3df'
  sim_c, ref_c, cam_c = '#2a78d6', '#0b0b0b', '#eb6834'
  plt.rcParams.update({'font.size': 9, 'axes.edgecolor': muted, 'axes.labelcolor': ink, 'xtick.color': muted,
                       'ytick.color': muted, 'axes.grid': True, 'grid.color': grid, 'grid.linewidth': 0.6,
                       'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': '#fcfcfb',
                       'axes.facecolor': '#fcfcfb', 'savefig.facecolor': '#fcfcfb'})
  t = arrays['t_s']
  hold_end = t[arrays['hold']].max() + 0.02 if arrays['hold'].any() else None
  fail = meta['summary']['first_fail_t_s']

  def deco(ax):
    if hold_end is not None:
      ax.axvspan(0, hold_end, color='#ecebe7', lw=0, zorder=0)
    if fail is not None:
      ax.axvline(fail, color='#e34948', lw=1.0, ls=':', zorder=1)

  fig, axes = plt.subplots(4, 3, figsize=(13, 10.5), gridspec_kw=dict(height_ratios=[1, 1, 1, 0.8]))
  for ax in axes.flat:
    if ax is not axes[3, 1]:
      ax.set_xlim(t[0] - 0.2, t[-1] + 0.2)
  for i, c in enumerate('xyz'):
    ax = axes[0, i]
    deco(ax)
    ax.plot(t, arrays['ref_pen_pos_palm'][:, i] * 100, color=ref_c, lw=1.2, ls='--', label='reference')
    ax.step(t, arrays['cam_pose_palm'][:, i] * 100, where='post', color=cam_c, lw=1.0, alpha=0.9,
            label='camera model (what the policy saw)')
    ax.plot(t, arrays['pen_pos_palm'][:, i] * 100, color=sim_c, lw=1.5, label='simulated pen')
    # Robust y range: the last ticks after a pen loss can explode numerically ("unstable").
    vals = np.concatenate([arrays[k][:, i] for k in ('ref_pen_pos_palm', 'pen_pos_palm')]) * 100
    lo_, hi_ = np.percentile(vals[np.isfinite(vals)], [0.5, 99.0])
    ax.set_ylim(lo_ - 1.5, hi_ + 1.5)
    ax.set_title(f'pen position {c} (palm frame)', fontsize=9, color=ink, loc='left')
    ax.set_ylabel('cm')
    ax = axes[1, i]
    deco(ax)
    ax.plot(t, arrays['ref_pen_axis_palm'][:, i], color=ref_c, lw=1.2, ls='--', label='reference')
    cam_axis = shaft(arrays['cam_pose_palm'][:, 3:])
    ax.step(t, cam_axis[:, i], where='post', color=cam_c, lw=1.0, alpha=0.9, label='camera model')
    ax.plot(t, arrays['pen_axis_palm'][:, i], color=sim_c, lw=1.5, label='simulated pen')
    ax.set_title(f'shaft axis (+X, toward A_top) {c} component (palm frame)', fontsize=9, color=ink, loc='left')
    ax.set_ylim(-1.05, 1.05)
  handles, labels = axes[0, 0].get_legend_handles_labels()
  fig.legend(handles, labels, loc='upper right', ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(0.995, 0.935))
  ax = axes[2, 0]
  deco(ax)
  ax.plot(t, arrays['eval_pos_err_cm'], color=sim_c, lw=1.3)
  ax.axhline(5.0, color=muted, lw=0.8, ls='--')
  clipped = float(np.nanmax(arrays['eval_pos_err_cm'])) > 15.0
  ax.set_ylim(0, 15.0 if clipped else None)
  ax.set_title('position error (eval), cm; dashed = 5 cm' + (' (axis clipped at 15)' if clipped else ''),
               fontsize=9, color=ink, loc='left')
  ax = axes[2, 1]
  deco(ax)
  ax.plot(t, arrays['eval_axis_err_deg'], color=sim_c, lw=1.3)
  ax.axhline(60.0, color=muted, lw=0.8, ls='--')
  ax.set_ylim(0, 185)
  ax.set_title('shaft-axis error (eval), deg; dashed = 60 deg failure', fontsize=9, color=ink, loc='left')
  ax = axes[2, 2]
  deco(ax)
  ax.plot(t, arrays['rot_err_deg'], color=sim_c, lw=1.3)
  ax.set_title('full rotation error incl. roll about shaft, deg', fontsize=9, color=ink, loc='left')
  ax = axes[3, 0]
  deco(ax)
  ax.plot(t, arrays['source_s'], color=ink, lw=1.3)
  ax.set_title('source time (s after the 1.84 s trim) vs control time', fontsize=9, color=ink, loc='left')
  ax.set_ylabel('source s')
  ax = axes[3, 1]
  ages = arrays['cam_age_ticks']
  counts = np.bincount(ages)
  ax.bar(np.arange(len(counts)) * 20, counts / counts.sum() * 100, width=14, color=cam_c)
  ax.set_title('age of the pen pose the policy saw (all ticks)', fontsize=9, color=ink, loc='left')
  ax.set_xlabel('age, ms (1 tick = 20 ms)')
  ax.set_ylabel('% of ticks')
  ax = axes[3, 2]
  deco(ax)
  ax.plot(t, arrays['pen_push_active'].astype(float), color='#6250d6', lw=1.0, drawstyle='steps-post',
          label='pen push')
  ax.plot(t, arrays['tip_push_count'], color='#1baf7a', lw=1.0, drawstyle='steps-post', label='# fingertips pushed')
  ax.plot(t, arrays['action_mask'].sum(-1), color='#eda100', lw=1.0, drawstyle='steps-post', label='# joints masked')
  ax.set_title('disturbances active' + (' (none in the nominal config)' if meta['mode'] == 'nominal' else ''),
               fontsize=9, color=ink, loc='left')
  ax.set_ylim(-0.3, max(3.0, float(arrays['action_mask'].sum(-1).max()), float(arrays['tip_push_count'].max())) + 2.5)
  ax.legend(loc='upper left', fontsize=7, frameon=False, ncol=3, handlelength=1.2, columnspacing=0.8)
  for ax in (axes[3, 0], axes[3, 2], axes[2, 0], axes[2, 1], axes[2, 2]):
    ax.set_xlabel('control time since reset t_s (s)')
  s = meta['summary']
  title = (f"{meta['policy_label']} | {meta['task']} | {name}: {s['outcome']}"
           + (f" (first failure t={s['first_fail_t_s']} s, source {s['first_fail_source_s']} s)" if fail else '')
           + '\nshaded = 1 s start hold of frame 0 (source 0.82 s); red dotted = first 5 cm / 60 deg failure; '
           'palm frame = right_palm_link')
  fig.suptitle(title, fontsize=10, color=ink, x=0.01, ha='left')
  fig.tight_layout(rect=(0, 0, 1, 0.915))
  fig.savefig(args.out / f'{name}_pen.png', dpi=110)
  plt.close(fig)

  fig, axes = plt.subplots(4, 4, figsize=(13, 10), sharex=True)
  for i, j in enumerate(meta['joints']):
    ax = axes.flat[i]
    deco(ax)
    ax.plot(t, np.degrees(arrays['ref_joint_pos'][:, i]), color=ref_c, lw=1.1, ls='--', label='reference')
    ax.plot(t, np.degrees(arrays['joint_target'][:, i]), color=cam_c, lw=1.0, label='target sent')
    ax.plot(t, np.degrees(arrays['qpos_meas'][:, i]), color=sim_c, lw=1.4, label='measured')
    ax.set_title(f"{j['training_joint']} = {j['lab_joint']} (id {j['servo_id']})", fontsize=8, color=ink, loc='left')
    if i % 4 == 0:
      ax.set_ylabel('deg')
  axes.flat[0].legend(loc='best', fontsize=7, frameon=False)
  for ax in axes[3]:
    ax.set_xlabel('t_s (s)')
  fig.suptitle(f'{name}: joint angles in action order (deg; measured = through the nominal encoder mapping)',
               fontsize=10, color=ink, x=0.01, ha='left')
  fig.tight_layout(rect=(0, 0, 1, 0.96))
  fig.savefig(args.out / f'{name}_joints.png', dpi=100)
  plt.close(fig)


TRACE_FILE_RE = re.compile(r'^stress_seed(\d+)(\.csv|\.npz|_pen\.png|_joints\.png)$')


def write_trace(name, arrays, meta):
  meta['csv_columns'] = save_csv(args.out / f'{name}.csv', arrays, meta)
  np.savez_compressed(args.out / f'{name}.npz', columns=json.dumps(column_doc(arrays)), meta=json.dumps(meta), **arrays)
  if not args.no_plots:
    plot(name, arrays, meta)


explicit = []
for spec in args.runs:
  mode, seed = spec.split(':')
  assert mode in ('nominal', 'stress'), spec
  explicit.append((mode, int(seed)))

runs_summary: dict[str, dict] = {}
written: list[str] = []
for mode, seed in explicit:
  name, arrays, meta = run(mode, seed)
  meta['summary']['kept_as_trace'] = True
  write_trace(name, arrays, meta)
  written.append(name)
  runs_summary[name] = meta['summary']
  print('RUN', json.dumps(meta['summary']), flush=True)

# Stress scan: run every seed, keep the lowest-numbered success and the lowest-numbered tracking failure.
scan: dict[int, tuple] = {}
for seed in SCAN_SEEDS:
  if ('stress', seed) in explicit:
    scan[seed] = (f'stress_seed{seed}', None, {'summary': runs_summary[f'stress_seed{seed}']})
    continue
  name, arrays, meta = run('stress', seed)
  scan[seed] = (name, arrays, meta)
  print('SCAN', json.dumps(meta['summary']), flush=True)
selection = None
if SCAN_SEEDS:
  outcomes = {s: scan[s][2]['summary']['outcome'] for s in SCAN_SEEDS}
  success_seed = next((s for s in SCAN_SEEDS if outcomes[s] == 'success'), None)
  fail_seed = next((s for s in SCAN_SEEDS if outcomes[s] == 'failed_tracking'), None)
  keep = {s for s in (success_seed, fail_seed) if s is not None}
  for seed in SCAN_SEEDS:
    name, arrays, meta = scan[seed]
    if seed in keep and arrays is not None:
      meta['summary']['kept_as_trace'] = True
      write_trace(name, arrays, meta)
      written.append(name)
    elif arrays is not None:
      meta['summary']['kept_as_trace'] = False
    runs_summary[name] = meta['summary']
  selection = dict(
    scanned_seeds=SCAN_SEEDS,
    rule=('stress seeds are scanned in increasing order; trace files are kept for the lowest-numbered seed whose '
          'outcome is "success" (reaches reference_end without a 5 cm / 60 deg failure) and for the lowest-numbered '
          'seed whose outcome is "failed_tracking" (first failure at ref_step >= 0, i.e. after the 1 s start hold); '
          'seeds that fail in the start hold ("failed_in_hold") are reported but never kept'),
    success_seed=success_seed, tracking_failure_seed=fail_seed,
    outcome_counts={o: sum(1 for v in outcomes.values() if v == o) for o in sorted(set(outcomes.values()))},
    outcomes={str(s): outcomes[s] for s in SCAN_SEEDS},
  )
  # Remove stale stress traces of seeds that are no longer selected (only files this script writes).
  for p in sorted(args.out.iterdir()):
    m_ = TRACE_FILE_RE.match(p.name)
    if m_ and f'stress_seed{int(m_.group(1))}' not in written:
      print('removing stale', p.name, flush=True)
      p.unlink()

summary = dict(
  policy=dict(label=POLICY_LABEL, checkpoint=args.ckpt.name, checkpoint_sha256=CKPT_SHA256,
              checkpoint_run=RELEASED_RUN),
  task=TASK, reference=REFERENCE_NAME,
  generated_by='rollouts/tools/make_traces.py', generated_on=time.strftime('%Y-%m-%d %H:%M:%S'),
  definitions=dict(
    outcome=('success: reaches reference_end (frame 630) with no 5 cm / 60 deg failure; failed_in_hold: first '
             'failure during the start hold (ref_step < 0); failed_tracking: first failure at ref_step >= 0; '
             'ended:<terms>: the env ended without a failure'),
    median_eval_pos_err_cm_tracked=('median eval_pos_err_cm over the POLICY ticks (ref_step >= 0) before the first '
                                    'failure (all POLICY ticks if none)'),
    median_eval_axis_err_deg_tracked='the same for eval_axis_err_deg (shaft-axis error)',
    target_at_command_limit_share='share of joint-ticks (all rows) whose joint_target is within 1e-5 rad of the '
                                  'profile command range',
    cam_age_ticks_histogram='counts of cam_age_ticks = 0, 1, 2, ... (x 20 ms) over all rows',
  ),
  trace_files=written,
  stress_selection=selection,
  runs=runs_summary,
)
(args.out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
print('done; trace files:', written)
