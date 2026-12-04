#!/usr/bin/env python3
"""Dump and verify the exact input/output interface of the ftA 10000 pen-spin policy.

Task: OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR. Its reference is the v3n8 reference (Wuji clip_002
retargeted): the Wuji official pen-spin dataset clip 02_continuous_single_axis/clip_002 retargeted to
OrcaHand v1, refitted to the joint ranges measured on the lab hand on 2026-11-30 ("20261130" is the date of
those hardware measurements, not of a recording), V3 "v3n" timing, sliced at v3n frame 64 (source 0.818 s
after the trim), 631 frames. Everything below is read from, or measured on, the running mjlab environment.

CPU only. It needs a python with mjlab 1.6.0 and a training workspace that registers the v3n8 task (the
handoff workspace, or the team workspace after <release>/overlay/apply_overlay.sh):

  MPLCONFIGDIR=<TMP>/mpl WARP_CACHE_PATH=<TMP>/warp <venv>/bin/python -B <this file>

  --ckpt        defaults to ../../policy/model_10000.pt relative to this file, i.e. <release>/policy/model_10000.pt
                (the released checkpoint); its sha256 is checked against --expect-sha256.
  --wuji-mjlab  the training repo <workspace>/tasks/reorient/wuji-mjlab (it contains src/wuji_mjlab). Defaults to
                the current directory if it is such a checkout, else to the handoff layout
                <handoff>/orcahand_training_workspace/tasks/reorient/wuji-mjlab (this release in <handoff>/release/).
  --out         defaults to this docs folder.

Outside the handoff layout (for example this release inside the team repo), pass the workspace argument
explicitly (--wuji-mjlab, or run from that folder), and pass --ckpt if this docs folder is no longer next to
the release's policy/ folder.

Steps
  1. Build the task in its TRAINING config (with the ftA override first_frame_hold_prob=0.4, exactly what
     params/env.yaml of the run records) and its PLAY config, num_envs small. Dump every observation
     group/term as the ObservationManager resolved it: order, dim, slice, function, params, noise
     (after enable_corruption), clip, scale, delay/history; and the action/command/actuator/timing settings.
  2. Run the policy in the PLAY config from reset to the end of the reference. Every control tick, check
     each slice of the 127-D policy observation against an independent numpy recomputation from raw
     MuJoCo state (qpos, qvel, xpos, xquat) and from the clip .npz file, check the joint target against
     ref_qpos[frame] + EMA(clip(0.5 * raw)) clamped to the servo command range, and check the frame index.
     One tick is also cross-checked against CPU MuJoCo (mj_kinematics) to pin the quaternion convention.
  3. Measure the age of the pen observation (camera model) in the PLAY config and in the TRAINING config
     (camera bias and jitter zeroed so the age can be read exactly; latency, 15 Hz sample-and-hold and
     dropout kept). Also measure the joint position / velocity observation noise in the TRAINING config.
  4. Measure the simulated servo response (pure delay, speed limit) to a step in one joint target.
  5. Write <out>/tools/dump_io_runtime.json and <out>/golden_trace_play.npz. The checkpoint-independent
     <out>/reference_command_v3n8_clip_002.npz is rebuilt and compared array by array with the existing file;
     the file is only rewritten if its content changed (so its sha256 stays stable).
     Then run tools/build_policy_io.py, which rebuilds policy_io.json in its own docs folder from the
     tools/dump_io_runtime.json there.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import inspect
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

TASK = 'OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR'
TRAIN_OVERRIDES = ['env.commands.motion.first_frame_hold_prob=0.4']  # ftA fine-tune (params/env.yaml)
RUN = '2026-12-03_10-32-53_ftA'
CKPT_NAME = 'model_10000.pt'
CKPT_SHA256 = '3c7d7c4bbecdd21e93290f3510800684c30964e917c884420fe4d1709ac216dd'
HERE = Path(__file__).resolve().parent              # <release>/docs/tools
DEFAULT_CKPT = HERE.parents[1] / 'policy' / CKPT_NAME  # <release>/policy/model_10000.pt
_WUJI_REL = Path('orcahand_training_workspace/tasks/reorient/wuji-mjlab')
_CWD = Path.cwd().resolve()
DEFAULT_WUJI = (_CWD if (_CWD / 'src' / 'wuji_mjlab').is_dir() or len(HERE.parents) < 4
                else HERE.parents[3] / _WUJI_REL)  # handoff layout: <handoff>/release/<this release>/docs/tools

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--ckpt', default=str(DEFAULT_CKPT),
                help='rsl_rl checkpoint (default: the released ../../policy/model_10000.pt relative to this file)')
ap.add_argument('--expect-sha256', default=CKPT_SHA256,
                help='abort if the checkpoint sha256 differs; pass an empty string to skip the check')
ap.add_argument('--wuji-mjlab', default=str(DEFAULT_WUJI),
                help='training repo <workspace>/tasks/reorient/wuji-mjlab (contains src/wuji_mjlab); default: the '
                     'current directory if it is one, else the handoff layout')
ap.add_argument('--out', default=str(HERE.parent))
ap.add_argument('--seed', type=int, default=7)
ap.add_argument('--train-envs', type=int, default=16)
ap.add_argument('--train-ticks', type=int, default=300)
ap.add_argument('--threads', type=int, default=8)
args = ap.parse_args()
torch.set_num_threads(args.threads)
OUT = Path(args.out).expanduser().resolve()
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'tools').mkdir(exist_ok=True)
CKPT = Path(args.ckpt).expanduser().resolve()
REPO = Path(args.wuji_mjlab).expanduser().resolve()  # .../wuji-mjlab
if not (REPO / 'src' / 'wuji_mjlab').is_dir():
  raise SystemExit(f'not a wuji-mjlab checkout (missing src/wuji_mjlab): {REPO}; pass --wuji-mjlab '
                   '<workspace>/tasks/reorient/wuji-mjlab or run from that folder')
os.chdir(REPO)
sys.path.insert(0, str(REPO / 'src'))
import mujoco  # noqa: E402
import wuji_mjlab.tasks  # noqa: E402,F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.managers.scene_entity_config import SceneEntityCfg  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_runner_cls  # noqa: E402
from wuji_mjlab.assets.robots.orcahand_v1.orcahand_v1_cfg import (  # noqa: E402
  ORCAHAND_V1_WRIST_TAG_POS, ORCAHAND_V1_WRIST_TAG_ROT, get_orcahand_v1_spec)
from wuji_mjlab.tasks.pen_spin.mdp.lab20261130 import load_profile, measured_servo  # noqa: E402
from wuji_mjlab.tasks.pen_spin.mdp.observations import (  # noqa: E402
  object_position_error, object_shaft_direction_error)
from wuji_mjlab.utils.task_cfg_utils import prepare_task_cfgs  # noqa: E402

WORKSPACE = REPO.parents[2]                      # .../orcahand_training_workspace
CKPT_SHA = hashlib.sha256(CKPT.read_bytes()).hexdigest()
if args.expect_sha256 and CKPT_SHA != args.expect_sha256:
  raise SystemExit(f'{CKPT}: sha256 {CKPT_SHA} != expected {args.expect_sha256} (pass --expect-sha256 "" to skip)')
print(f'checkpoint {CKPT} sha256 {CKPT_SHA}')

# ----------------------------------------------------------------------------------------------
# numpy helpers, scalar-first quaternions (w, x, y, z) as in MuJoCo / mjlab
# ----------------------------------------------------------------------------------------------


def qmul(a, b):
  aw, ax, ay, az = np.moveaxis(np.asarray(a, np.float64), -1, 0)
  bw, bx, by, bz = np.moveaxis(np.asarray(b, np.float64), -1, 0)
  return np.stack((aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                   aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw), -1)


def qconj(q):
  q = np.asarray(q, np.float64)
  return np.concatenate((q[..., :1], -q[..., 1:]), -1)


def qapply(q, v):
  q, v = np.asarray(q, np.float64), np.asarray(v, np.float64)
  lead = np.broadcast_shapes(q.shape[:-1], v.shape[:-1])
  q, v = np.broadcast_to(q, lead + (4,)), np.broadcast_to(v, lead + (3,))
  w, u = q[..., :1], q[..., 1:]
  t = 2.0 * np.cross(u, v)
  return v + w * t + np.cross(u, t)


def qmat(q):
  m = np.zeros(9)
  mujoco.mju_quat2Mat(m, np.asarray(q, np.float64) / np.linalg.norm(q))
  return m.reshape(3, 3)


def pose_in_frame(fp, fq, p, q):
  inv = qconj(fq)
  return np.concatenate((qapply(inv, np.asarray(p) - np.asarray(fp)), qmul(inv, q)), -1)


AXIS_R, TANH_S = 0.10, 0.15


def axis_points(pose7, r=AXIS_R):
  pose7 = np.asarray(pose7, np.float64)
  plus = pose7[..., :3] + qapply(pose7[..., 3:7], [r, 0.0, 0.0])
  minus = pose7[..., :3] + qapply(pose7[..., 3:7], [-r, 0.0, 0.0])
  return np.concatenate((plus, minus), -1)


def bounded(x, s=TANH_S):
  return s * np.tanh(np.asarray(x) / s)


def t2n(x):
  return x.detach().cpu().numpy().astype(np.float64)


def _pkg_version(name):
  import importlib.metadata as md
  try:
    return md.version(name)
  except md.PackageNotFoundError:
    return 'not installed'


def sha256(p: Path) -> str:
  return hashlib.sha256(p.read_bytes()).hexdigest()


def src_loc(obj):
  """'file:line' of a function or class, relative to the training workspace."""
  target = obj if (inspect.isfunction(obj) or inspect.isclass(obj)) else type(obj)
  try:
    f = Path(inspect.getsourcefile(target)).resolve()
    line = inspect.getsourcelines(target)[1]
  except (TypeError, OSError):
    return None
  try:
    rel = f.relative_to(WORKSPACE)
    return f'orcahand_training_workspace/{rel}:{line}'
  except ValueError:
    parts = f.parts
    if 'site-packages' in parts:
      rel = Path(*parts[parts.index('site-packages') + 1:])
      return f'site-packages/{rel}:{line}'
    return f'{f}:{line}'


def rel_ws(path):
  try:
    return 'orcahand_training_workspace/' + str(Path(path).resolve().relative_to(WORKSPACE))
  except ValueError:
    return str(path)


def fname(obj):
  target = obj if (inspect.isfunction(obj) or inspect.isclass(obj)) else type(obj)
  return f'{target.__module__}.{target.__qualname__}'


def ser(x):
  if isinstance(x, SceneEntityCfg):
    d = {'entity': x.name}
    for key in ('joint_names', 'body_names', 'geom_names', 'site_names', 'actuator_names'):
      v = getattr(x, key, None)
      if v is not None:
        d[key] = list(v) if isinstance(v, (list, tuple)) else v
    return d
  if isinstance(x, torch.Tensor):
    return x.detach().cpu().tolist()
  if isinstance(x, np.ndarray):
    return x.tolist()
  if isinstance(x, dict):
    return {str(k): ser(v) for k, v in x.items()}
  if isinstance(x, (list, tuple)):
    return [ser(v) for v in x]
  if isinstance(x, (bool, int, str)) or x is None:
    return x
  if isinstance(x, float):
    return float(x)
  return repr(x)


def noise_dict(n):
  if n is None:
    return None
  d = {'class': type(n).__name__}
  for key in ('operation', 'n_min', 'n_max', 'mean', 'std'):
    if hasattr(n, key):
      d[key] = ser(getattr(n, key))
  return d


def scale_val(s):
  if s is None:
    return None
  if isinstance(s, torch.Tensor):
    return float(s) if s.numel() == 1 else s.tolist()
  return ser(s)


# ----------------------------------------------------------------------------------------------
# environment construction
# ----------------------------------------------------------------------------------------------


def make_env(play: bool, num_envs: int, edit=None):
  cfg, agent_cfg = prepare_task_cfgs(TASK, [] if play else list(TRAIN_OVERRIDES), play=play)
  cfg.scene.num_envs = num_envs
  cfg.seed = args.seed
  cfg.commands['motion'].debug_vis = False
  if edit is not None:
    edit(cfg)
  env = ManagerBasedRlEnv(cfg=cfg, device='cpu')
  return env, cfg, agent_cfg


def load_policy(env, agent_cfg):
  venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(TASK) or MjlabOnPolicyRunner
  runner = runner_cls(venv, asdict(agent_cfg), device='cpu')
  runner.load(str(CKPT), load_cfg={'actor': True}, strict=True, map_location='cpu')
  return venv, runner.get_inference_policy(device='cpu')


def dump_obs_manager(env, cfg):
  om = env.observation_manager
  groups = {}
  for group, names in om.active_terms.items():
    gcfg = cfg.observations[group]
    term_cfgs = om._group_obs_term_cfgs[group]
    dims = om.group_obs_term_dim[group]
    start, terms = 0, []
    for name, tcfg, dim in zip(names, term_cfgs, dims, strict=True):
      width = int(np.prod(dim))
      params = {k: ser(v) for k, v in tcfg.params.items()}
      entry = {
        'index': len(terms), 'name': name, 'dim': width, 'slice': [start, start + width],
        'function': fname(tcfg.func), 'defined_at': src_loc(tcfg.func), 'params': params,
        'noise': noise_dict(tcfg.noise), 'clip': ser(tcfg.clip), 'scale': scale_val(tcfg.scale),
        'delay_min_lag': tcfg.delay_min_lag, 'delay_max_lag': tcfg.delay_max_lag,
        'delay_hold_prob': tcfg.delay_hold_prob, 'delay_update_period': tcfg.delay_update_period,
        'history_length': tcfg.history_length,
      }
      if not (inspect.isfunction(tcfg.func) or inspect.isclass(tcfg.func)):
        inst = tcfg.func
        extra = {}
        for key in ('period', 'lag_min', 'lag_max', 'dropout_enter_prob', 'dropout_continue_prob',
                    'dropout_max_ticks', 'bias_position', 'bias_orientation', 'noise_position',
                    'noise_orientation'):
          if hasattr(inst, key):
            extra[key] = ser(getattr(inst, key))
        entry['instance_state'] = extra
      terms.append(entry)
      start += width
    groups[group] = {'dim': start, 'concatenate_terms': bool(gcfg.concatenate_terms),
                     'enable_corruption': bool(gcfg.enable_corruption), 'terms': terms}
  return groups


# ----------------------------------------------------------------------------------------------
# 1. configuration dump, training and play
# ----------------------------------------------------------------------------------------------
print('[1] building TRAINING config env')
train_env, train_cfg, agent_cfg = make_env(play=False, num_envs=1)
train_obs = dump_obs_manager(train_env, train_cfg)
train_motion_cfg = train_cfg.commands['motion']
train_action_cfg = train_cfg.actions['joint_pos']
train_events = sorted(train_cfg.events.keys())
train_reset_params = ser(train_cfg.events['reset_to_reference_state'].params)
train_pen_dims = ser(train_cfg.events['pen_dimensions'].params)
train_env.close()
del train_env

print('[1] building PLAY config env')
env, play_cfg, agent_cfg = make_env(play=True, num_envs=1)
play_obs = dump_obs_manager(env, play_cfg)
assert play_obs['policy']['dim'] == 127 and train_obs['policy']['dim'] == 127
assert [t['name'] for t in play_obs['policy']['terms']] == [t['name'] for t in train_obs['policy']['terms']]

robot, pen_entity = env.scene['robot'], env.scene['object']
motion = env.command_manager.get_term('motion')
action_term = env.action_manager.get_term('joint_pos')
servo = measured_servo(robot)
m = env.sim.mj_model
JOINTS = list(motion.joint_names)
LINKS = list(motion.cfg.link_names)
assert list(action_term._target_names) == JOINTS == list(servo.target_names)
assert torch.all(robot.data.default_joint_pos == 0) and torch.all(robot.data.default_joint_vel == 0)
assert torch.all(robot.data.encoder_bias == 0)
qadr = np.array([m.joint(f'robot/{j}').qposadr[0] for j in JOINTS])
vadr = np.array([m.joint(f'robot/{j}').dofadr[0] for j in JOINTS])
aid = np.array([m.actuator(f'robot/{j}_actuator').id for j in JOINTS])
PALM = m.body('robot/right_palm_link').id
PEN = m.body('object/cube').id
L = int(motion.trajectory_lengths[0])

# the clip file, read independently of the command term
recipe = json.loads(Path(motion.cfg.recipe_path).read_text())
assert recipe['clips'] == ['orcahand_v1_lab20261130_v3n8/clip_002'], recipe
CLIP_NPZ = Path(motion.cfg.clips_root) / 'orcahand_v1_lab20261130_v3n8' / 'clip_002.npz'
clip = {k: v.astype(np.float64) for k, v in np.load(CLIP_NPZ).items()}
assert len(clip['reference_qpos']) == L == 631
cw = clip['wrist_pose_w'].copy()
cw[:, 3:] /= np.linalg.norm(cw[:, 3:], axis=-1, keepdims=True)
co = clip['object_pose_w'].copy()
co[:, 3:] /= np.linalg.norm(co[:, 3:], axis=-1, keepdims=True)
REF_PEN_PALM = pose_in_frame(cw[:, :3], cw[:, 3:], co[:, :3], co[:, 3:])          # (L, 7) wxyz
REF_LINKS_PALM = qapply(qconj(cw[:, None, 3:]), clip['link_pos_w'] - cw[:, None, :3])  # (L, 17, 3)
REF_CMD = np.concatenate((clip['reference_qpos'], bounded(axis_points(REF_PEN_PALM)),
                          REF_LINKS_PALM.reshape(L, -1)), -1)                          # (L, 73)
assert REF_CMD.shape == (L, 73)

# ----------------------------------------------------------------------------------------------
# 2. play rollout with per-tick verification
# ----------------------------------------------------------------------------------------------
print('[2] play rollout with the policy')
venv, policy = load_policy(env, agent_cfg)

# capture each policy term's raw output inside the observation manager (slice check)
captured: dict[str, torch.Tensor] = {}


class Tap:
  def __init__(self, name, func):
    self.name, self.func = name, func
    if hasattr(func, 'reset'):
      self.reset = func.reset

  def __call__(self, env_, **kw):
    out = self.func(env_, **kw)
    captured[self.name] = out.detach().clone()
    return out


for tcfg, name in zip(env.observation_manager._group_obs_term_cfgs['policy'],
                      env.observation_manager._group_obs_term_names['policy'], strict=True):
  tcfg.func = Tap(name, tcfg.func)
CAMERA = env.observation_manager._group_obs_term_cfgs['policy'][3].func.func

# capture action processing and every servo call
proc_log: list[dict] = []
_orig_process = action_term.process_actions


def _process(actions):
  _orig_process(actions)
  proc_log.append({'raw': t2n(action_term._raw_actions[0]), 'ema': t2n(action_term._processed_actions[0]),
                   'target': t2n(action_term._targets[0])})


action_term.process_actions = _process

# the eval_ckpts3 / rollouts tracking metric: pen error right after the tick's physics, when the termination
# manager runs (reference frame not advanced yet; kinematics one 5 ms substep stale, exactly as in training)
PALM_CFG = SceneEntityCfg('robot', body_names=('right_palm_link',))
PALM_CFG.resolve(env.scene)
PEN_CFG = SceneEntityCfg('object')
PEN_CFG.resolve(env.scene)
eval_log: list[tuple[int, float, float]] = []
_orig_tm_compute = env.termination_manager.compute


def _tm_compute():
  out = _orig_tm_compute()
  eval_log.append((int(motion.time_steps[0]),
                   float(torch.linalg.norm(object_position_error(env, PALM_CFG, PEN_CFG), dim=-1)[0]) * 100.0,
                   float(torch.rad2deg(object_shaft_direction_error(env, PALM_CFG, PEN_CFG).reshape(-1)[0]))))
  return out


env.termination_manager.compute = _tm_compute
servo_log: list[tuple[np.ndarray, np.ndarray]] = []
_orig_compute = servo.compute


def _compute(cmd):
  out = _orig_compute(cmd)
  servo_log.append((t2n(cmd.position_target[0]), t2n(out[0])))
  return out


servo.compute = _compute

env.reset(seed=args.seed)
obs = venv.get_observations()
LO, HI = t2n(servo.lo[0]), t2n(servo.hi[0])
SLICES = {t['name']: tuple(t['slice']) for t in play_obs['policy']['terms']}
SCALES = {t['name']: (1.0 if t['scale'] is None else float(t['scale'])) for t in play_obs['policy']['terms']}
rec = {k: [] for k in ('tick', 'time_step', 'frame', 'obs', 'raw', 'ema', 'target', 'ctrl_last_substep', 'qpos',
                       'qvel', 'pen_pose_palm', 'pen_axis_points_bounded_true', 'pen_pose_palm_observed',
                       'cam_age_ticks', 'ref_qpos', 'ref_pen_pose_palm', 'eval_pos_err_cm', 'eval_axis_err_deg')}
maxdiff = {k: 0.0 for k in ('slice_vs_term', 'motion', 'joint_pos', 'joint_vel', 'object_pose', 'last_action',
                            'target', 'ema', 'frame_index')}
true_hist: list[np.ndarray] = []
pose_hist: list[np.ndarray] = []
ema_own = np.zeros(16)
prev_raw = np.zeros(16)
cpu_check = None
ambiguous = 0
clamp_hits = 0
n = 0
while True:
  o = t2n(obs['policy'][0])
  ts = int(motion.time_steps[0])
  fr = int(motion.frame_ids[0])
  exp_frame = min(max(n - 49, 0), L - 1)
  maxdiff['frame_index'] = max(maxdiff['frame_index'], abs(fr - exp_frame))
  assert ts == n - 49, (n, ts)
  for name, (a, b) in SLICES.items():   # concatenation order and slices
    maxdiff['slice_vs_term'] = max(maxdiff['slice_vs_term'], float(np.abs(o[a:b] - SCALES[name] * t2n(captured[name][0])).max()))
  # raw MuJoCo state
  qpos = t2n(env.sim.data.qpos[0])
  qvel = t2n(env.sim.data.qvel[0])
  xpos, xquat = t2n(env.sim.data.xpos[0]), t2n(env.sim.data.xquat[0])
  pen_palm = pose_in_frame(xpos[PALM], xquat[PALM], xpos[PEN], xquat[PEN])
  true_b = bounded(axis_points(pen_palm))
  true_hist.append(true_b)
  pose_hist.append(pen_palm)
  if n == 120:  # CPU MuJoCo cross-check of the warp state and the wxyz convention
    d = mujoco.MjData(m)
    d.qpos[:] = qpos
    d.mocap_pos[:] = t2n(env.sim.data.mocap_pos[0])
    d.mocap_quat[:] = t2n(env.sim.data.mocap_quat[0])
    mujoco.mj_kinematics(m, d)
    cpu_pen = pose_in_frame(d.xpos[PALM], d.xquat[PALM], d.xpos[PEN], d.xquat[PEN])
    cpu_check = {'tick': n, 'max_abs_diff_xpos_palm_pen': float(max(np.abs(d.xpos[PALM] - xpos[PALM]).max(),
                                                                         np.abs(d.xpos[PEN] - xpos[PEN]).max())),
                 'max_abs_diff_axis_points': float(np.abs(bounded(axis_points(cpu_pen)) - true_b).max())}
  # independent recomputation of each term
  maxdiff['motion'] = max(maxdiff['motion'], float(np.abs(o[0:73] - REF_CMD[exp_frame]).max()))
  maxdiff['joint_pos'] = max(maxdiff['joint_pos'], float(np.abs(o[73:89] - qpos[qadr]).max()))
  maxdiff['joint_vel'] = max(maxdiff['joint_vel'], float(np.abs(o[89:105] - 0.25 * qvel[vadr]).max()))
  maxdiff['last_action'] = max(maxdiff['last_action'], float(np.abs(o[111:127] - prev_raw).max()))
  # camera: which past tick's true pose does the observation show?
  cands = [k for k in range(0, min(n, 60) + 1) if np.abs(o[105:111] - true_hist[n - k]).max() < 2e-6]
  assert cands, f'pen observation at tick {n} matches no past true pose'
  age = cands[0]
  if len(cands) > 1 and np.abs(true_hist[n - cands[0]] - true_hist[n - cands[1]]).max() < 2e-6:
    ambiguous += 1
    age_rec = -1
  else:
    age_rec = age
  maxdiff['object_pose'] = max(maxdiff['object_pose'], float(np.abs(o[105:111] - true_hist[n - age]).max()))
  # policy
  with torch.no_grad():
    act = policy(obs)
    act2 = policy(obs)
  assert torch.equal(act, act2), 'policy is not deterministic'
  raw = t2n(act[0])
  ema_own = 0.5 * np.clip(0.5 * raw, -0.6, 0.6) + 0.5 * ema_own
  target_own = np.clip(clip['reference_qpos'][exp_frame] + ema_own, LO, HI)
  clamp_hits += int(np.any((target_own <= LO + 1e-9) | (target_own >= HI - 1e-9)))
  n_servo = len(servo_log)
  n_eval = len(eval_log)
  obs, _, dones, _ = venv.step(act)
  assert len(eval_log) == n_eval + 1 and eval_log[-1][0] == ts, (n, eval_log[-1][0], ts)
  p = proc_log[-1]
  maxdiff['ema'] = max(maxdiff['ema'], float(np.abs(p['ema'] - ema_own).max()))
  maxdiff['target'] = max(maxdiff['target'], float(np.abs(p['target'] - target_own).max()))
  assert np.allclose(p['raw'], raw)
  sub = servo_log[n_servo:n_servo + 4]
  for key, val in (('tick', n), ('time_step', ts), ('frame', fr), ('obs', o), ('raw', raw), ('ema', p['ema']),
                   ('target', p['target']), ('ctrl_last_substep', sub[-1][1]), ('qpos', qpos[qadr]),
                   ('qvel', qvel[vadr]), ('pen_pose_palm', pen_palm), ('pen_axis_points_bounded_true', true_b),
                   ('pen_pose_palm_observed', pose_hist[n - age]), ('cam_age_ticks', age_rec),
                   ('ref_qpos', clip['reference_qpos'][exp_frame]), ('ref_pen_pose_palm', REF_PEN_PALM[exp_frame]),
                   ('eval_pos_err_cm', eval_log[-1][1]), ('eval_axis_err_deg', eval_log[-1][2])):
    rec[key].append(val)
  prev_raw = raw
  n += 1
  if bool(dones[0]):
    break
TICKS = n
print(f'  {TICKS} control ticks, max diffs {maxdiff}')
assert TICKS == 49 + L, TICKS
for k in ('slice_vs_term', 'joint_pos', 'joint_vel', 'last_action', 'frame_index'):
  assert maxdiff[k] < 1e-6, (k, maxdiff[k])
for k in ('motion', 'object_pose', 'ema', 'target'):
  assert maxdiff[k] < 2e-5, (k, maxdiff[k])

trace = {k: np.asarray(v) for k, v in rec.items()}
ages = trace['cam_age_ticks']
ages_ok = ages[ages >= 0]
obs_pen = trace['obs'][:, 105:111]
updates = np.flatnonzero(np.any(np.abs(np.diff(obs_pen, axis=0)) > 0, axis=1)) + 1
play_cam = {
  'ticks': int(TICKS), 'unambiguous_ticks': int(len(ages_ok)), 'ambiguous_ticks': int(ambiguous),
  'age_ticks_histogram': {int(a): int((ages_ok == a).sum()) for a in np.unique(ages_ok)},
  'age_ms_mean': float(ages_ok.mean() * 20.0), 'age_ms_min': float(ages_ok.min() * 20.0),
  'age_ms_max': float(ages_ok.max() * 20.0),
  'ticks_between_new_pen_values_histogram': {int(a): int(b) for a, b in zip(*np.unique(np.diff(updates), return_counts=True))},
  'new_pen_values_per_second': float(len(updates) / (TICKS * 0.02)),
}
print('  play camera:', play_cam)

# frames: what the hand state was reset to
reset_state = {
  'qpos_at_reset_equals_reference_frame0': bool(np.allclose(trace['qpos'][0], clip['reference_qpos'][0], atol=1e-6)),
  'pen_pose_palm_at_reset': trace['pen_pose_palm'][0].tolist(),
  'pen_reset_error_vs_reference_frame0_m': float(np.linalg.norm(trace['pen_pose_palm'][0, :3] - REF_PEN_PALM[0, :3])),
  'qvel_at_reset_max_abs': float(np.abs(trace['qvel'][0]).max()),
  'last_action_at_reset': trace['obs'][0, 111:127].tolist(),
}

# tracking summary of this nominal rollout (for orientation only; the release's own evaluation is elsewhere).
# Two definitions, both over the ticks with time_steps >= 0 (ticks 49..679, i.e. after the HOLD ticks 0..48):
#  * 'eval' (headline, same as rollouts/ eval_* columns and eval_ckpts3.py): right after the tick's 20 ms of
#    physics, before the reference advances, against the frame shown in that tick's observation;
#  * 'obs_time': the state at the observation of tick n against the frame shown in that observation.
tracked = trace['time_step'] >= 0
pos_err = np.linalg.norm(trace['pen_pose_palm'][:, :3] - trace['ref_pen_pose_palm'][:, :3], axis=-1)
shaft = qapply(trace['pen_pose_palm'][:, 3:], [1.0, 0, 0])
shaft_ref = qapply(trace['ref_pen_pose_palm'][:, 3:], [1.0, 0, 0])
ang_err = np.degrees(np.arccos(np.clip(np.sum(shaft * shaft_ref, -1), -1, 1)))
play_tracking = {
  'definition': 'ticks with time_steps >= 0 (ticks 49..679, 631 ticks). eval_*: pen error right after the tick\'s 20 ms '
                'of physics against the frame shown in that tick (the rollouts/ eval_* columns and eval_ckpts3.py '
                'metric; headline). obs_time_*: state at the observation of tick n against the frame it shows.',
  'tracked_ticks': int(tracked.sum()),
  'median_eval_pos_err_cm': float(np.median(trace['eval_pos_err_cm'][tracked])),
  'median_eval_axis_err_deg': float(np.median(trace['eval_axis_err_deg'][tracked])),
  'max_eval_pos_err_cm': float(trace['eval_pos_err_cm'][tracked].max()),
  'max_eval_axis_err_deg': float(trace['eval_axis_err_deg'][tracked].max()),
  'median_obs_time_pos_err_cm': float(np.median(pos_err[tracked]) * 100),
  'median_obs_time_axis_err_deg': float(np.median(ang_err[tracked])),
  'max_obs_time_pos_err_cm': float(pos_err[tracked].max() * 100),
  'max_obs_time_axis_err_deg': float(ang_err[tracked].max()),
  'ticks_with_any_target_at_clamp': int(clamp_hits)}

# clamp and residual-clip activity of this rollout, per joint (tolerance 1e-5 rad, as rollouts/summary.json)
CLAMP_TOL = 1e-5
tgt = trace['target']
at_lo = tgt <= LO + CLAMP_TOL
at_hi = tgt >= HI - CLAMP_TOL
res_hit = np.abs(0.5 * trace['raw']) >= 0.6
clamp_activity = {
  'tolerance_rad': CLAMP_TOL, 'ticks': int(TICKS),
  'share_of_joint_ticks_at_clamp': float((at_lo | at_hi).mean()),
  'share_of_ticks_with_any_joint_at_clamp': float((at_lo | at_hi).any(1).mean()),
  'share_of_ticks_with_any_residual_clip_hit': float(res_hit.any(1).mean()),
  'per_joint': {j: {'at_lower': float(at_lo[:, i].mean()), 'at_upper': float(at_hi[:, i].mean()),
                    'residual_clip_hit': float(res_hit[:, i].mean()),
                    'median_abs_ema_rad': float(np.median(np.abs(trace['ema'][:, i])))}
                for i, j in enumerate(JOINTS)},
  'median_abs_ema_rad_all': float(np.median(np.abs(trace['ema']))),
}

# where the reference itself sits relative to the target clamp (checkpoint independent). The clip stores float32;
# the clamp is float64 in profile.json and float32 in the sim. "On the boundary" = within 1e-6 rad of it; any
# float32-vs-float64 difference (~1e-8 rad) is rounding, not a violation.
REF_TOL = 1e-6
_prof_by = {j['training_joint']: j for j in load_profile()['joints']}
LO64 = np.array([_prof_by[j]['command_range_rad'][0] for j in JOINTS], np.float64)
HI64 = np.array([_prof_by[j]['command_range_rad'][1] for j in JOINTS], np.float64)
assert np.allclose(LO64, LO, atol=1e-6) and np.allclose(HI64, HI, atol=1e-6)
ref32 = np.load(CLIP_NPZ)['reference_qpos']
ref64 = ref32.astype(np.float64)
_on_lo = np.abs(ref64 - LO64) <= REF_TOL
_on_hi = np.abs(ref64 - HI64) <= REF_TOL
reference_vs_clamp = {
  'tolerance_rad': REF_TOL, 'frames': int(L), 'clip_dtype': str(ref32.dtype),
  'frames_beyond_clamp_by_more_than_tolerance': int(((ref64 < LO64 - REF_TOL) | (ref64 > HI64 + REF_TOL)).sum()),
  'frames_beyond_clamp_float32_vs_float32': int(((ref32 < LO64.astype(np.float32)) | (ref32 > HI64.astype(np.float32))).sum()),
  'max_excess_beyond_clamp_rad_float32_ref_vs_float64_clamp': float(max((LO64 - ref64).max(), (ref64 - HI64).max())),
  'per_joint_share_on_boundary': {j: {'lower': float(_on_lo[:, i].mean()), 'upper': float(_on_hi[:, i].mean())}
                                  for i, j in enumerate(JOINTS) if _on_lo[:, i].any() or _on_hi[:, i].any()},
}
assert reference_vs_clamp['frames_beyond_clamp_by_more_than_tolerance'] == 0
assert reference_vs_clamp['frames_beyond_clamp_float32_vs_float32'] == 0

# quaternion sign bookkeeping: nothing in this folder canonicalises the sign (q and -q are one rotation)
quaternion_sign = {
  'convention': 'wxyz, scalar first, Hamilton product; q maps body vectors into the parent frame',
  'reference_frames_with_w_negative': int((REF_PEN_PALM[:, 3] < 0).sum()),
  'reference_frames': int(L),
  'reference_min_w': float(REF_PEN_PALM[:, 3].min()),
  'golden_trace_ticks_with_w_negative_pen_pose_palm': int((trace['pen_pose_palm'][:, 3] < 0).sum()),
  'note': 'raw sign as computed (MuJoCo xquat / clip quaternions); rollouts/ stores w >= 0. Compare rotations or '
          'shaft axes, never quaternion components.',
}
print('  tracking:', play_tracking)
print('  clamp share per joint:', {j: (round(v['at_lower'], 3), round(v['at_upper'], 3), round(v['residual_clip_hit'], 3))
                                   for j, v in clamp_activity['per_joint'].items()})
print('  reference vs clamp:', reference_vs_clamp)
print('  quaternion sign:', quaternion_sign)

# ----------------------------------------------------------------------------------------------
# geometry: palm frame, pen, reference start
# ----------------------------------------------------------------------------------------------
env.reset(seed=args.seed)
xpos, xquat = t2n(env.sim.data.xpos[0]), t2n(env.sim.data.xquat[0])
R_wp = qmat(xquat[PALM])
landmarks = {}
for b in ['right_finger1_link1'] + [f'right_finger{i}_link1' for i in range(2, 6)]:
  bid = m.body(f'robot/{b}').id
  landmarks[f'{b} origin (MCP/knuckle body)'] = qapply(qconj(xquat[PALM]), xpos[bid] - xpos[PALM]).round(5).tolist()
site_xpos = t2n(env.sim.data.site_xpos[0])
for i in range(1, 6):
  sid = m.site(f'robot/right_finger{i}_tip').id
  landmarks[f'right_finger{i}_tip site at reference frame 0'] = qapply(qconj(xquat[PALM]), site_xpos[sid] - xpos[PALM]).round(5).tolist()
gsize = t2n(env.sim.model.geom_size[0]) if env.sim.model.geom_size.ndim == 3 else t2n(env.sim.model.geom_size)
gpos = t2n(env.sim.model.geom_pos[0]) if env.sim.model.geom_pos.ndim == 3 else t2n(env.sim.model.geom_pos)
g_shaft, g_bot, g_top = (m.geom(f'object/{g}').id for g in ('cube', 'A_bottom', 'A_top'))
pen_geom = {
  'shaft_radius_m': float(gsize[g_shaft, 0]), 'shaft_half_length_m': float(gsize[g_shaft, 1]),
  'A_top_box_center_in_pen_frame_m': gpos[g_top].round(6).tolist(),
  'A_bottom_box_center_in_pen_frame_m': gpos[g_bot].round(6).tolist(),
  'head_box_half_sizes_m_in_geom_frame': gsize[g_top].round(6).tolist(),
  'total_length_m': float(2 * (abs(gpos[g_top, 0]) + gsize[g_top, 2])),
  'body_mass_kg': float(t2n(env.sim.model.body_mass).reshape(-1, m.nbody)[0, PEN]),
  'body_ipos_m': t2n(env.sim.model.body_ipos).reshape(-1, m.nbody, 3)[0, PEN].round(6).tolist(),
}
ref_ap = axis_points(REF_PEN_PALM)


def _wrist_joint():
  """The upstream right_wrist hinge (dropped in training) as declared inside the right_palm body."""
  import xml.etree.ElementTree as ET
  from wuji_mjlab.assets.robots.orcahand_v1.orcahand_v1_cfg import ORCAHAND_V1_XML
  palm = next(b for b in ET.parse(ORCAHAND_V1_XML).getroot().iter('body') if b.get('name') == 'right_palm')
  j = next(e for e in palm if e.tag == 'joint')
  return {'name': j.get('name'), 'pos_m': [float(v) for v in j.get('pos').split()],
          'axis': [float(v) for v in j.get('axis').split()], 'range_rad': [float(v) for v in j.get('range').split()],
          'ref_rad': float(j.get('ref', 0.0)), 'mjcf': rel_ws(ORCAHAND_V1_XML)}


G_PALM = R_wp.T @ np.array([0, 0, -1.0])          # unit gravity direction in the palm frame
geometry = {
  'palm_world_pose_wxyz': np.concatenate((xpos[PALM], xquat[PALM])).tolist(),
  'R_world_from_palm_row_major': R_wp.round(5).tolist(),
  'R_world_from_palm_note': 'R_world_from_palm = R(palm quat), written row-major (a list of the 3 ROWS). v_world = R '
                            'v_palm, so the palm axes in world are the COLUMNS of this matrix; they are spelled out '
                            'in palm_axes_in_world.',
  'palm_axes_in_world': {
    'description': 'unit palm (right_palm_link) +X, +Y, +Z axes in world coordinates (world +Z up) = the COLUMNS of '
                   'R_world_from_palm',
    'palm_x_axis_in_world': R_wp[:, 0].round(5).tolist(), 'palm_y_axis_in_world': R_wp[:, 1].round(5).tolist(),
    'palm_z_axis_in_world': R_wp[:, 2].round(5).tolist()},
  'gravity_unit_vector_in_palm_frame': G_PALM.round(5).tolist(),
  'palm_plus_y_angle_from_vertical_up_deg': float(np.degrees(np.arccos(-G_PALM[1]))),
  'palm_plus_z_angle_below_horizontal_deg': float(np.degrees(np.arcsin(G_PALM[2]))),
  'palm_landmarks_in_palm_frame_m': landmarks,
  'wrist_tag_site_in_palm': {'pos_m': list(ORCAHAND_V1_WRIST_TAG_POS), 'quat_wxyz': list(ORCAHAND_V1_WRIST_TAG_ROT)},
  'upstream_wrist_joint_in_palm_frame': _wrist_joint(),
  'pen_geometry_play': pen_geom,
  'reference_pen_pose_palm_frame0_wxyz': REF_PEN_PALM[0].round(6).tolist(),
  'reference_pen_shaft_dir_palm_frame0': qapply(REF_PEN_PALM[0, 3:], [1.0, 0, 0]).round(5).tolist(),
  'reference_pen_center_palm_range_m': [REF_PEN_PALM[:, :3].min(0).round(4).tolist(), REF_PEN_PALM[:, :3].max(0).round(4).tolist()],
  'reference_axis_point_abs_max_m': float(np.abs(ref_ap).max()),
  'reference_axis_point_tanh_compression_at_max': float(bounded(np.abs(ref_ap).max()) / np.abs(ref_ap).max()),
  'reference_qpos_frame0_rad': clip['reference_qpos'][0].round(6).tolist(),
}
print('  geometry:', json.dumps(geometry)[:400], '...')

# ----------------------------------------------------------------------------------------------
# 4. servo step response (play config, nominal servo)
# ----------------------------------------------------------------------------------------------
print('[4] servo step response')
J = JOINTS.index('right_finger2_joint1')  # index MCP flexion
env.reset(seed=args.seed)
servo_log.clear()
proc_log.clear()
zero = torch.zeros(1, 16)
step_act = zero.clone()
step_act[0, J] = 1.0  # raw +1 -> residual +0.5 rad -> EMA 0.25, 0.375, ...
for k in range(30):
  venv.step(step_act if k >= 5 else zero)
goal = np.array([g[J] for g, _ in servo_log])
outp = np.array([o[J] for _, o in servo_log])
# drop the extra reset write: every control tick contributes 4 servo calls (one per physics substep)
calls_per_tick = len(servo_log) / 30
g0 = int(np.flatnonzero(np.abs(goal - goal[0]) > 1e-6)[0])
o0 = int(np.flatnonzero(np.abs(outp - outp[g0 - 1]) > 1e-6)[np.flatnonzero(np.abs(outp - outp[g0 - 1]) > 1e-6) > g0][0])
vel = np.diff(outp) / 0.005
servo_step = {
  'joint': JOINTS[J], 'servo_calls_per_control_tick': calls_per_tick,
  'first_substep_with_new_goal': g0, 'first_substep_output_moves': o0,
  'pure_delay_substeps': o0 - g0, 'pure_delay_ms': (o0 - g0) * 5.0,
  'peak_planned_speed_rad_s': float(np.abs(vel).max()),
  'expected_vmax_rad_s': float(1900.0 * abs(t2n(servo.slope[0])[J])),
  'expected_amax_rad_s2': float(5000.0 * abs(t2n(servo.slope[0])[J])),
  'goal_quantum_rad': float(abs(t2n(servo.slope[0])[J])),
}
print('  servo:', servo_step)
env.close()
del env, venv

# ----------------------------------------------------------------------------------------------
# 3. training-config measurements: camera age (bias/jitter zeroed) and joint observation noise
# ----------------------------------------------------------------------------------------------
print('[3] training config: camera age and joint noise')


def edit_train(cfg):
  cam = cfg.observations['policy'].terms['object_pose'].params
  for key in ('bias_position_m', 'bias_orientation_rad', 'noise_position_m', 'noise_orientation_rad'):
    cam[key] = (0.0, 0.0)
  cfg.terminations.pop('object_position_error', None)
  cfg.terminations.pop('object_orientation_error', None)
  mc = cfg.commands['motion']
  mc.trajectory_sampling_mode = 'uniform'
  mc.first_frame_hold_prob = 0.0


tenv, tcfg, tagent = make_env(play=False, num_envs=args.train_envs, edit=edit_train)
tvenv, tpolicy = load_policy(tenv, tagent)
tm = tenv.sim.mj_model
tservo = measured_servo(tenv.scene['robot'])
tq = np.array([tm.joint(f'robot/{j}').qposadr[0] for j in JOINTS])
tv = np.array([tm.joint(f'robot/{j}').dofadr[0] for j in JOINTS])
TPALM, TPEN = tm.body('robot/right_palm_link').id, tm.body('object/cube').id
tenv.reset(seed=args.seed)
tobs = tvenv.get_observations()
N = tenv.num_envs
hist = [[] for _ in range(N)]
t_ages, t_amb = [], 0
jp_err, jv_err = [], []
anchor = np.broadcast_to(t2n(tservo.anchor), (N, 16))
cscale, coff = t2n(tservo.calibration_scale), t2n(tservo.calibration_offset)
for n_t in range(args.train_ticks):
  o = t2n(tobs['policy'])
  xpos, xquat = t2n(tenv.sim.data.xpos), t2n(tenv.sim.data.xquat)
  qpos, qvel = t2n(tenv.sim.data.qpos), t2n(tenv.sim.data.qvel)
  for e in range(N):
    tb = bounded(axis_points(pose_in_frame(xpos[e, TPALM], xquat[e, TPALM], xpos[e, TPEN], xquat[e, TPEN])))
    hist[e].append(tb)
    nominal = anchor[e] + (qpos[e, tq] - anchor[e] - coff[e]) / cscale[e]
    jp_err.append(o[e, 73:89] - nominal)
    jv_err.append(o[e, 89:105] / 0.25 - qvel[e, tv] / cscale[e])
    if n_t < 5:
      continue
    cands = [k for k in range(0, min(len(hist[e]) - 1, 60) + 1)
             if np.abs(o[e, 105:111] - hist[e][-1 - k]).max() < 2e-6]
    if not cands:
      continue
    if len(cands) > 1 and np.abs(hist[e][-1 - cands[0]] - hist[e][-1 - cands[1]]).max() < 2e-6:
      t_amb += 1
      continue
    t_ages.append(cands[0])
  with torch.no_grad():
    act = tpolicy(tobs)
  tobs, _, tdones, _ = tvenv.step(act)
  for e in np.flatnonzero(t2n(tdones) > 0):
    hist[int(e)] = []
t_ages = np.asarray(t_ages)
jp_err, jv_err = np.asarray(jp_err), np.asarray(jv_err)
train_cam = {
  'note': 'training config with camera bias and per-tick jitter set to zero so the frame age can be read '
          'exactly; latency, 15 Hz sample-and-hold and dropout as trained',
  'envs': int(N), 'ticks': int(args.train_ticks), 'unambiguous_samples': int(len(t_ages)), 'ambiguous_samples': int(t_amb),
  'age_ticks_histogram': {int(a): int((t_ages == a).sum()) for a in np.unique(t_ages)},
  'age_ms_mean': float(t_ages.mean() * 20.0), 'age_ms_p50': float(np.percentile(t_ages, 50) * 20.0),
  'age_ms_p95': float(np.percentile(t_ages, 95) * 20.0), 'age_ms_p99': float(np.percentile(t_ages, 99) * 20.0),
  'age_ms_max': float(t_ages.max() * 20.0),
  'share_of_samples_older_than_4_ticks': float((t_ages > 4).mean()),
}
train_joint_noise = {
  'joint_pos_obs_minus_nominal_calibrated_rad': {'min': float(jp_err.min()), 'max': float(jp_err.max()),
                                                 'std': float(jp_err.std())},
  'joint_vel_obs_div_0.25_minus_true_rad_s': {'min': float(jv_err.min()), 'max': float(jv_err.max()),
                                              'std': float(jv_err.std())},
  'calibration_scale_range_seen': [float(cscale.min()), float(cscale.max())],
  'calibration_offset_range_seen_rad': [float(coff.min()), float(coff.max())],
}
print('  train camera:', train_cam)
print('  train joint noise:', train_joint_noise)
tenv.close()
del tenv, tvenv

# ----------------------------------------------------------------------------------------------
# joint table, normalizer, versions
# ----------------------------------------------------------------------------------------------
profile = load_profile()
by = {j['training_joint']: j for j in profile['joints']}
orig = get_orcahand_v1_spec()
orig_range = {j.name: [float(v) for v in j.range] for j in orig.joints}
ORCA_IDS = {'right_finger1_joint1': 'thumb_mcp', 'right_finger1_joint2': 'thumb_abd', 'right_finger1_joint3': 'thumb_pip',
            'right_finger1_joint4': 'thumb_dip'}
for i, f in enumerate(('index', 'middle', 'ring', 'pinky'), start=2):
  ORCA_IDS.update({f'right_finger{i}_joint1': f'{f}_mcp', f'right_finger{i}_joint2': f'{f}_abd',
                   f'right_finger{i}_joint3': f'{f}_pip'})
joint_table = []
for i, j in enumerate(JOINTS):
  p = by[j]
  assert p['joint'] == 'right_' + ORCA_IDS[j], (p['joint'], ORCA_IDS[j])
  joint_table.append({
    'index': i, 'training_joint': j, 'lab_joint': ORCA_IDS[j], 'joint_mapping_json_name': p['joint'],
    'orca_core_id': ORCA_IDS[j], 'servo_id': p['servo_id'],
    'lab_rad_per_tick': p['rad_per_tick'], 'lab_offset_rad': p['offset_rad'], 'lab_usable_ticks': p['usable_ticks'],
    'model_joint_range_rad_mjcf_original': orig_range[j], 'model_joint_range_rad_used': p['hard_range_rad'],
    'target_clamp_range_rad': p['command_range_rad'],
    'calibration_dr_scale_pct': 100 * p['scale_randomization'], 'calibration_dr_offset_rad': p['offset_randomization_rad'],
    'calibration_dr_anchor_rad': p['anchor_rad'],
    'reference_qpos_frame0_rad': float(clip['reference_qpos'][0, i]),
    'reference_qpos_min_max_rad': [float(clip['reference_qpos'][:, i].min()), float(clip['reference_qpos'][:, i].max())],
    'policy_target_min_max_rad_play_rollout': [float(trace['target'][:, i].min()), float(trace['target'][:, i].max())],
  })
ck = torch.load(CKPT, map_location='cpu', weights_only=False)
nm = ck['actor_state_dict']['obs_normalizer._mean'][0].numpy()
ns = ck['actor_state_dict']['obs_normalizer._std'][0].numpy()
normalizer = {'formula': '(obs - mean) / (std + 0.01)  [rsl_rl EmpiricalNormalization, eps=1e-2], inside the actor',
              'per_term_std_median': {}, 'object_pose_mean': nm[105:111].round(5).tolist(),
              'object_pose_std': ns[105:111].round(5).tolist(), 'joint_pos_std': ns[73:89].round(4).tolist(),
              'joint_vel_std': ns[89:105].round(4).tolist()}
for name, (a, b) in SLICES.items():
  normalizer['per_term_std_median'][name] = float(np.median(ns[a:b]))
# sensitivity: how many normalized units a reading error moves the actor input
normalizer['joint_pos_norm_units_per_deg'] = dict(zip(JOINTS, (np.radians(1.0) / (ns[73:89] + 0.01)).round(4).tolist()))
normalizer['joint_pos_std_deg'] = dict(zip(JOINTS, np.degrees(ns[73:89]).round(3).tolist()))
normalizer['object_pose_norm_units_per_mm'] = (0.001 / (ns[105:111] + 0.01)).round(4).tolist()

# ----------------------------------------------------------------------------------------------
# outputs
# ----------------------------------------------------------------------------------------------
GOLDEN_NOTES = {
  'tick': 'control tick n, 0 = first observation after reset; 50 Hz',
  'time_step': 'motion time_steps = n - 49; < 0 on ticks 0..48 (HOLD), 0 on tick 49 (frame 0, = the deploy\'s first '
               'POLICY tick), frame k on tick 49 + k',
  'frame': 'reference frame shown in obs[n] = clamp(n - 49, 0, 630)',
  'hold_ticks': '49 = ticks with time_steps < 0 (ticks 0..48)',
  'frame0_ticks': '50 = ticks that observe frame 0 (ticks 0..49)',
  'obs/raw/ema/target': 'policy input (127) / raw output / EMA residual / clamped joint target of tick n',
  'qpos/qvel/pen_pose_palm': 'true state at the observation of tick n (policy joint order; palm frame, wxyz)',
  'pen_pose_palm_observed': 'the (older) true pose the camera model shows in obs[n]; cam_age_ticks = its age',
  'eval_pos_err_cm/eval_axis_err_deg': 'pen error right after tick n\'s 20 ms of physics vs frame[n] (rollouts eval_*)',
  'quaternions': 'wxyz, scalar first, Hamilton, raw sign (not canonicalised): compare rotations or shaft axes, '
                 'never quaternion components',
}
np.savez_compressed(
  OUT / 'golden_trace_play.npz', **trace,
  joint_names=np.array(JOINTS), obs_term_names=np.array(list(SLICES)),
  obs_term_slices=np.array(list(SLICES.values())), control_dt=np.float64(0.02), hold_ticks=np.int64(49),
  frame0_ticks=np.int64(50), task=np.array(TASK), checkpoint_sha256=np.array(CKPT_SHA),
  checkpoint=np.array(f'{RUN}/{CKPT.name}'), notes=np.array(json.dumps(GOLDEN_NOTES)))

# the reference command is checkpoint independent: rebuild it, compare with the existing file, keep its bytes
REF_FILE = OUT / 'reference_command_v3n8_clip_002.npz'
ref_arrays = dict(
  command=REF_CMD.astype(np.float32), reference_qpos=clip['reference_qpos'].astype(np.float32),
  object_pose_local=REF_PEN_PALM.astype(np.float32), link_pos_local=REF_LINKS_PALM.astype(np.float32),
  fps=np.float64(50.0), joint_names=np.array(JOINTS), link_names=np.array(LINKS),
  source_clip_sha256=np.array(sha256(CLIP_NPZ)))
ref_status = 'written (new)'
if REF_FILE.exists():
  old = np.load(REF_FILE)
  same = set(old.files) == set(ref_arrays) and all(
    old[k].dtype == np.asarray(v).dtype and old[k].shape == np.asarray(v).shape and np.array_equal(old[k], v)
    for k, v in ref_arrays.items())
  ref_status = 'unchanged (identical arrays; file kept byte for byte)' if same else 'CHANGED (rewritten)'
if not ref_status.startswith('unchanged'):
  np.savez_compressed(REF_FILE, **ref_arrays)
print('  reference_command_v3n8_clip_002.npz:', ref_status, sha256(REF_FILE))

runtime = {
  'generated': datetime.datetime.now().isoformat(timespec='seconds'),
  'generated_by': 'docs/tools/dump_io.py',
  'task': TASK,
  # 'run' names the training run the checkpoint came from (the released copy sits in policy/, not in a run folder)
  'checkpoint': {'file': CKPT.name, 'run': RUN if CKPT_SHA == CKPT_SHA256 else CKPT.parent.name, 'sha256': CKPT_SHA,
                 'iteration': int(ck['iter'])},
  'reference_command_npz': {'status': ref_status, 'sha256': sha256(REF_FILE)},
  'versions': {'python': sys.version.split()[0], **{n: _pkg_version(n) for n in (
    'torch', 'mujoco', 'mujoco-warp', 'warp-lang', 'mjlab', 'rsl-rl-lib')}},
  'clip_npz': {'path': rel_ws(CLIP_NPZ), 'sha256': sha256(CLIP_NPZ), 'frames': L},
  'observation_manager_train': train_obs,
  'observation_manager_play': play_obs,
  'action_cfg_train': {k: ser(v) for k, v in asdict(train_action_cfg).items()},
  'action_cfg_play': {k: ser(v) for k, v in asdict(play_cfg.actions['joint_pos']).items()},
  'action_class': fname(action_term), 'action_class_defined_at': src_loc(action_term),
  'servo_class': fname(servo), 'servo_class_defined_at': src_loc(servo),
  'servo_profile': profile['servo'], 'camera_profile': profile['camera'],
  'servo_runtime_play': {'delay_substeps_nominal': int(servo.nominal_delay), 'delay_substeps_min': int(servo.delay_min),
                         'delay_substeps_max': int(servo.delay_max), 'randomize': bool(servo.cfg.randomize)},
  'command_cfg_train': {k: ser(getattr(train_motion_cfg, k)) for k in (
    'axis_point_radius_m', 'object_position_tanh_scale_m', 'trajectory_sampling_mode', 'first_frame_hold_prob',
    'first_frame_hold_s', 'adaptive_sampling_bin_seconds', 'fixed_wrist_pose_w')},
  'command_cfg_play': {k: ser(getattr(play_cfg.commands['motion'], k)) for k in (
    'trajectory_sampling_mode', 'first_frame_hold_prob', 'first_frame_hold_s')},
  'events_train': train_events, 'reset_to_reference_state_params_train': train_reset_params,
  'pen_dimensions_train': train_pen_dims,
  'pen_dimensions_play': ser(play_cfg.events['pen_dimensions'].params),
  'sim': {'physics_dt_s': float(play_cfg.sim.mujoco.timestep), 'decimation': int(play_cfg.decimation),
          'control_dt_s': float(play_cfg.sim.mujoco.timestep * play_cfg.decimation),
          'integrator': play_cfg.sim.mujoco.integrator, 'episode_length_s': float(play_cfg.episode_length_s)},
  'joint_table': joint_table,
  'link_names_in_motion_command': LINKS,
  'normalizer': normalizer,
  'verification_play_rollout': {
    'ticks': TICKS, 'max_abs_diff': maxdiff, 'cpu_mujoco_crosscheck': cpu_check,
    'frame_rule_checked': 'obs at tick n (n=0 after reset) shows frame clamp(n-49, 0, 630); time_steps = n-49',
    'policy_deterministic': True, 'reset_state': reset_state, 'tracking_summary': play_tracking},
  'clamp_activity_play': clamp_activity,
  'reference_vs_clamp': reference_vs_clamp,
  'quaternion_sign': quaternion_sign,
  'camera_age_play': play_cam,
  'camera_age_train': train_cam,
  'joint_obs_noise_train': train_joint_noise,
  'servo_step_response_play': servo_step,
  'geometry': geometry,
}
(OUT / 'tools' / 'dump_io_runtime.json').write_text(json.dumps(runtime, indent=1) + '\n')
print('wrote', OUT / 'tools' / 'dump_io_runtime.json', OUT / 'golden_trace_play.npz',
      OUT / 'reference_command_v3n8_clip_002.npz')
